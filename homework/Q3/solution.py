"""基于天气状态转移和日内辐照度校准的次日光伏预测。"""

from math import erf
from statistics import NormalDist

import numpy as np


STEPS = 96
STATES = 3
HOURS = np.arange(STEPS) / 4
SHAPE = 1.18  # 开发期预报曲线拟合的日照形状参数
TRIG = np.column_stack((np.sin(HOURS * np.pi / 12), np.cos(HOURS * np.pi / 12)))


def _days(frame, name):
    return frame[name].to_numpy(dtype=float).reshape(-1, STEPS)


def _sky(ghi):
    """由预报中非零辐照度的边界估计日长和参考辐照度。"""
    def edge(values):
        rows = np.arange(len(values))
        i = (values > 0).argmax(axis=1)
        following = values[rows, np.minimum(i + 1, STEPS - 1)]
        ratio = (values[rows, i] / following.clip(min=0.1)) ** (1 / SHAPE)
        return i - (ratio / (1 - ratio).clip(min=0.01)).clip(0, 1)

    start = edge(ghi)
    end = STEPS - 1 - edge(ghi[:, ::-1])
    width = (end - start).clip(min=1)
    phase = (np.arange(STEPS) - start[:, None]) / width[:, None]
    # 日长每增加一小时，参考峰值约增加 10%。
    peak = 800 * (1 + 0.10 * (width / 4 - 12))
    profile = np.sin(np.pi * phase).clip(min=0) ** SHAPE
    return np.where(ghi > 0, profile * peak[:, None], 0.0)


def _temperature_cycle(ghi, temp, sky):
    """剔除与辐照度同步的波动，估计温度的公共日周期。"""
    weight = np.minimum(sky[:, 1:], sky[:, :-1])
    dg = np.diff(ghi / sky.clip(min=1)) * weight
    dt = np.diff(temp) * weight
    basis = weight[..., None] * np.diff(TRIG, axis=0)
    design = np.concatenate((dt[..., None], basis), axis=2)
    scale = (design * dg[..., None]).sum(axis=1) / (dg ** 2).sum(axis=1, keepdims=True).clip(min=1e-8)
    residual = (design - dg[..., None] * scale[:, None, :]).reshape(-1, 3)
    coef = np.linalg.lstsq(residual[:, 1:], residual[:, 0], rcond=None)[0]
    return TRIG @ coef


def _signal(ghi, temp, sky, cycle):
    """把温度扰动与相对辐照度换算到同一尺度。"""
    deviation = temp - cycle
    deviation = deviation - deviation.mean(axis=1, keepdims=True)
    dt = np.diff(deviation)
    dg = np.diff(ghi / sky.clip(min=1))
    weight = sky[:, 1:] * sky[:, :-1]
    slope = (weight * dt * dg).sum(axis=1) / (weight * dt ** 2).sum(axis=1).clip(min=1e-8)
    slope = slope.clip(0.2, 0.4)
    offset = (ghi / slope[:, None] - sky * deviation).sum(axis=1) / sky.sum(axis=1).clip(min=1)
    return deviation + offset[:, None]


def _thermal_features(temp, signal, sky):
    # 用参考峰值刻画季节，剔除与云量同步的温度扰动。
    return np.column_stack((np.ones(len(sky)), sky.max(axis=1) / 1000,
                            (temp - signal).mean(axis=1)))


def _weather(signal, limits, thermal, season):
    # 用 logit 减弱强光和弱光时辐照度变化幅度受限的影响。
    low, high = limits
    level = ((signal - low) / (high - low)).clip(0.002, 0.998)
    z = np.log(level / (1 - level))
    anomaly = thermal[:, 2] - thermal[:, :2] @ season
    features = np.column_stack((level.mean(axis=1), np.diff(z).std(axis=1), anomaly))
    return features, z


def _observations(ghi, temp, sky):
    ratio = ghi.sum(axis=1) / sky.sum(axis=1).clip(min=1)
    temp_change = np.diff(temp, n=2).std(axis=1)
    ghi_change = np.diff(ghi, n=2).std(axis=1) / sky.max(axis=1).clip(min=1)
    changes = np.column_stack((temp_change, ghi_change))
    return np.column_stack((ratio, np.log(changes.clip(min=1e-6))))


def _cluster(observed):
    """聚类得到三类天气代理状态，初始中心取高照、强波动、低照日。"""
    z = (observed - observed.mean(axis=0)) / observed.std(axis=0).clip(min=1e-6)
    seeds = (z[:, 0], z[:, 1], -z[:, 0])
    centers = np.stack([z[col >= np.quantile(col, 0.8)].mean(axis=0) for col in seeds])
    for _ in range(30):
        labels = ((z[:, None, :] - centers) ** 2).sum(axis=2).argmin(axis=1)
        updated = np.stack([z[labels == k].mean(axis=0) for k in range(STATES)])
        if np.allclose(centers, updated):
            break
        centers = updated
    return labels


def _transitions(sites, labels):
    counts = {}
    for site in np.unique(sites):
        seq = labels[sites == site]
        counts[site] = np.zeros((STATES, STATES))
        np.add.at(counts[site], (seq[:-1], seq[1:]), 1)

    # 站内转移次数较少时，向三站共同的转移概率收缩。
    pooled = sum(counts.values()) + 1
    pooled /= pooled.sum(axis=1, keepdims=True)
    common = np.bincount(labels, minlength=STATES) / len(labels)
    chains = {}
    for site, count in counts.items():
        freq = np.bincount(labels[sites == site], minlength=STATES)
        prior = (freq + 25 * common) / (freq.sum() + 25)
        trans = (count + 25 * pooled) / (count.sum(axis=1, keepdims=True) + 25)
        chains[site] = prior, trans
    return chains


def _gaussians(features, labels):
    groups = [features[labels == k] for k in range(STATES)]
    return (np.stack([g.mean(axis=0) for g in groups]),
            np.stack([g.std(axis=0) for g in groups]).clip(min=1e-6))


def _weather_stats(weather, labels):
    # 样本较少的天气类型容易低估波动，方差向各类均值收缩。
    mu, sd = _gaussians(weather, labels)
    var = sd ** 2
    return mu, np.sqrt(0.75 * var + 0.25 * var.mean(axis=0))


def _log_likelihood(features, stats, weight=1.0):
    mu, sd = stats
    diff = (features[:, None, :] - mu) / sd
    return ((-0.5 * diff ** 2 - np.log(sd)) * weight).sum(axis=2)


def _update(prior, log_likelihood):
    weight = prior * np.exp(log_likelihood - log_likelihood.max())
    return weight / weight.sum()


def _daily_level(z):
    # AR(1) 相关下的广义最小二乘均值，首尾两点的相邻观测较少。
    rho = 0.9
    extra = rho / (1 - rho)
    return (z.sum(axis=1, keepdims=True) + extra * (z[:, :1] + z[:, -1:])) / (STEPS + 2 * extra)


def _fit_light(sky, ghi, z, labels):
    """在各类天气下分别校准每日水平和日内偏差。"""
    daily = _daily_level(z)
    design = np.stack(np.broadcast_arrays(np.ones_like(z), daily, z - daily), axis=2)
    coefficients, scales = [], []
    for k in range(STATES):
        keep = labels == k
        x = design[keep].reshape(-1, 3)
        target = (ghi[keep] / sky[keep].clip(min=1)).ravel()
        # 忽略日出、日落附近分母过小的点，每个训练日权重相同。
        daylight = sky[keep] > 60
        base = (daylight / daylight.sum(axis=1, keepdims=True).clip(min=1)).ravel()
        weight = base

        # 迭代加权最小二乘，减小少数大误差对回归系数的影响。
        for _ in range(9):
            gram = x.T @ (weight[:, None] * x) + np.diag([0.0, 0.5, 0.5])
            coef = np.linalg.solve(gram, x.T @ (weight * target))
            residual = target - x @ coef
            weight = base / np.hypot(residual, 0.05)
            weight *= base.sum() / weight.sum()
        coefficients.append(coef)
        scales.append(np.sqrt(np.average(residual ** 2, weights=base) + 0.02 ** 2))
    return np.stack(coefficients), np.array(scales)


def _fit_power(sites, ghi, temp, power):
    # 各站使用独立的转换效率，共享温度和高辐照度修正项。
    g = ghi / 1000
    factors = np.stack(((temp - 15) / 20, g - 0.5), axis=2)

    # 先消去每天的整体效率，再从日内变化估计温度和辐照度的影响。
    norm = (g ** 2).sum(axis=1, keepdims=True).clip(min=1e-8)
    gain = (g * power).sum(axis=1, keepdims=True) / norm
    center = ((g ** 2)[..., None] * factors).sum(axis=1) / norm
    design = (g * gain)[..., None] * (factors - center[:, None, :])
    residual = power - gain * g
    coef = np.linalg.lstsq(design.reshape(-1, 2), residual.ravel(), rcond=None)[0]

    adjusted = g * (1 + factors @ coef)
    models = {}
    for site in np.unique(sites):
        keep = sites == site
        x = adjusted[keep].ravel()
        base = (x @ power[keep].ravel()) / max(x @ x, 1e-8)
        models[site] = base * np.r_[1.0, coef]
    return models


def fit(train):
    """仅用评测程序传入的完整训练日拟合模型。"""
    train = train.sort_values(["site", "time"])
    sites = train["site"].to_numpy()[::STEPS]
    pred_g, pred_t = _days(train, "nwp_ghi"), _days(train, "nwp_temp")
    obs_g, obs_t = _days(train, "lmd_ghi"), _days(train, "lmd_temp")
    fraction = _days(train, "power_mw") / _days(train, "capacity_mw")

    sky = _sky(pred_g)
    cycle = _temperature_cycle(pred_g, pred_t, sky)
    signal = _signal(pred_g, pred_t, sky, cycle)
    limits = np.quantile(signal, [0.0005, 0.9995])
    limits += np.array([-0.005, 0.005]) * (limits[1] - limits[0])
    thermal = _thermal_features(pred_t, signal, sky)
    season = np.linalg.lstsq(thermal[:, :2], thermal[:, 2], rcond=None)[0]
    weather, z = _weather(signal, limits, thermal, season)
    observed = _observations(obs_g, obs_t, sky)
    labels = _cluster(observed)
    temp_design = np.column_stack((thermal[:, 1:], np.eye(STATES)[labels]))
    temperature = np.linalg.lstsq(temp_design, obs_t.mean(axis=1), rcond=None)[0]
    return {
        "cycle": cycle,
        "limits": limits,
        "chains": _transitions(sites, labels),
        "observed": _gaussians(observed, labels),
        "weather": _weather_stats(weather, labels),
        "season": season,
        "temperature": temperature,
        "light": _fit_light(sky, obs_g, z, labels),
        "power": _fit_power(sites, obs_g, obs_t, fraction),
    }


def _prior(models, history, site):
    prior, transition = models["chains"][site]
    if len(history):
        sky = _sky(_days(history, "nwp_ghi"))
        obs = _observations(_days(history, "lmd_ghi"), _days(history, "lmd_temp"), sky)
        for row in _log_likelihood(obs, models["observed"]):
            prior = _update(prior, row) @ transition
    return prior


def _median(prob, centers, scale):
    """对绝对误差取混合分布的逐点中位数。"""
    low, high = centers.min(axis=1), centers.max(axis=1)
    k = prob.argmax()
    if prob[k] > 0.5:
        # 其余状态的累计概率至多为 1 - prob[k]，据此缩窄搜索区间。
        radius = scale[k] * NormalDist().inv_cdf(0.5 / prob[k])
        low = np.maximum(low, centers[:, k] - radius)
        high = np.minimum(high, centers[:, k] + radius)

    error_function = np.vectorize(erf, otypes=[float])
    denom = np.sqrt(2) * scale
    for _ in range(24):
        if not np.any(high - low > 1e-6):
            break
        mid = (low + high) / 2
        cdf = error_function((mid[:, None] - centers) / denom) @ prob
        low, high = np.where(cdf < 0, mid, low), np.where(cdf < 0, high, mid)
    return (low + high) / 2


def predict(models, history, forecast):
    """按预报顺序一次返回 96 个功率值，单位为 MW。"""
    site = forecast["site"].iloc[0]
    prior = _prior(models, history, site)
    ghi, temp = _days(forecast, "nwp_ghi"), _days(forecast, "nwp_temp")
    sky = _sky(ghi)
    signal = _signal(ghi, temp, sky, models["cycle"])
    thermal = _thermal_features(temp, signal, sky)
    weather, z = _weather(signal, models["limits"], thermal, models["season"])
    # 温度异常仅作为辅助证据，降低与光照特征重复计入的影响。
    evidence = _log_likelihood(weather, models["weather"], np.array([1.0, 1.0, 0.5]))
    prob = _update(prior, evidence[0])

    coef, scale = models["light"]
    daily = _daily_level(z)[0, 0]
    centers = coef[:, 0] + daily * coef[:, 1] + (z[0, :, None] - daily) * coef[:, 2]
    g = sky[0] / 1000
    day = g > 0
    g[day] *= _median(prob, centers[day], scale).clip(0, 1.3)

    # 只校准预报的日均温度，保留日内起伏。
    daily_temp = np.r_[thermal[0, 1:], prob] @ models["temperature"]
    corrected = temp[0] - temp.mean() + daily_temp
    base, temp_coef, curvature = models["power"][site]
    fraction = g * (base + temp_coef * (corrected - 15) / 20 + curvature * (g - 0.5))
    return fraction.clip(0, 1) * forecast["capacity_mw"].to_numpy()
