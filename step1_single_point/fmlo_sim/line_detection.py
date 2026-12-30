"""1 点観測の復調スペクトルから、雑音の大きさを見積もり、輝線モデルを作る(正解は使わない)

雑音の見積もり方(removal.noise_estimator):
  mad    : 全チャンネルの中央値絶対偏差(これまでの方法。iterative.estimate_noise_sigma と同じ)
           広い線や、除去でできた広い凹みも雑音に数えてしまう
  diff   : 隣り合うチャンネルの差の MAD ÷ √2。ゆるやかな形は差を取ると消える
  masked : 輝線らしい範囲を除いた残りの MAD。範囲はデータだけから決める(下の blind_line_mask)

輝線の検出(removal.detect_smooth_ch):幅 w チャンネルの箱型で平滑化したスペクトルが、
  cutoff × σ / √w を超えるチャンネルを輝線とする。複数の w を与えると、どれか 1 つで超えればよい。
  positive_only = true なら正の値だけを輝線とする(放射輝線だけを仮定。吸収線は扱えない)。明るく広い線では、
  除去でできた負の凹みも閾値を超える。これをモデルに入れると、凹みが固定されて反復が正しい答えに向かわない。
  peak_fraction > 0 なら、閾値を「上の値」と「ピーク × peak_fraction」の大きいほうにする。反復ごとに 0.7 倍に
  していく(point_model_fn)と、明るい部分から先にモデルに入り、偽の盛り上がりは小さくなってから判定される
  (電波干渉計の CLEAN と同じ考え方)。
  モデルの値には、検出した中で最も狭い w の平滑化スペクトルを使う(w = 1 なら元の値)。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter1d

NOISE_ESTIMATORS = ("mad", "diff", "masked")
MAD_TO_SIGMA = 1.4826
PEAK_FRACTION_DECAY = 0.7     # 反復ごとに閾値の下限をこの倍にする。0.5 では偽の盛り上がりが消える前に下がりすぎた


def _mad_sigma(x) -> float:
    return float(MAD_TO_SIGMA * np.median(np.abs(x - np.median(x))))


def blind_line_mask(s, n_block=32, smooth_ch=16, n_sigma=3.0, max_iter=20, max_fraction=0.8):
    """輝線らしい範囲(正・負の両方)を、データだけから決める。Returns mask (n,)

    1. n_block 個に区切り、各区間の MAD の中央値を最初の雑音とする(区間内では広い線もほぼ平ら)
    2. smooth_ch で平滑化したスペクトルが、残りの中央値から n_sigma × 雑音 / √smooth_ch 以上離れたら除く
    3. 残りの MAD で雑音を測り直し、範囲が変わらなくなるまでくり返す
    除く割合が max_fraction を超えるときは、ずれの小さい順に残りを確保する。
    """
    blocks = np.array_split(s, n_block)
    sigma = float(np.median([_mad_sigma(b) for b in blocks]))
    sm = uniform_filter1d(s, smooth_ch, mode="nearest")
    level = float(np.median(s))
    mask = np.zeros(s.size, dtype=bool)
    for _ in range(max_iter):
        dev = np.abs(sm - level)
        new = binary_dilation(dev > n_sigma * sigma / np.sqrt(smooth_ch), iterations=smooth_ch // 2)
        if new.mean() > max_fraction:
            new = dev > np.quantile(dev, 1.0 - max_fraction)
        if np.array_equal(new, mask):
            break
        mask = new
        level = float(np.median(s[~mask]))
        sigma = _mad_sigma(s[~mask])
    return mask


def estimate_sigma0(spectrum, hits, n_time, method="mad") -> float:
    """全時刻で観測したチャンネルの雑音の標準偏差 [K]"""
    s = np.asarray(spectrum)[(hits == n_time) & np.isfinite(spectrum)]
    if s.size < 64:
        raise ValueError(f"雑音を見積もるチャンネルが足りません({s.size} 個)")
    if method == "mad":
        return _mad_sigma(s)
    if method == "diff":
        return _mad_sigma(np.diff(s)) / np.sqrt(2.0)
    if method == "masked":
        return _mad_sigma(s[~blind_line_mask(s)])
    raise ValueError(f"noise_estimator は {NOISE_ESTIMATORS} のいずれかです: {method}")


def line_model(spectrum, hits, n_time, cutoff_sigma, method="mad", widths=(1,), positive_only=False,
               peak_fraction=0.0):
    """輝線モデル (n_wide,)(検出しなかったチャンネルは 0)と、雑音の見積もり [K]"""
    sigma0 = estimate_sigma0(spectrum, hits, n_time, method)
    if not sigma0 > 0:
        raise ValueError("雑音の見積もりが 0 です(雑音のないデータには使えません)")
    ok = (hits > 0) & np.isfinite(spectrum)
    weight = np.where(ok, hits / n_time, 0.0)                 # 観測回数の重み(端の雑音を小さくしない)
    filled = np.where(ok, spectrum, 0.0) * weight
    model = np.zeros(np.shape(spectrum))
    for w in sorted((int(w) for w in widths), reverse=True):  # 広い順に入れ、狭い幅の値で上書きする
        den = uniform_filter1d(weight, w, mode="constant") * w
        num = uniform_filter1d(filled, w, mode="constant") * w
        good = ok & (den > 1e-9)
        sm = np.divide(num, den, out=np.zeros_like(num), where=good)
        sig = np.divide(sigma0, np.sqrt(np.maximum(den, 1e-9)))
        size = sm if positive_only else np.abs(sm)
        core = good & (weight >= 0.5)                         # 端の少ない観測回数の雑音をピークと数えない
        floor = peak_fraction * max(float(size[core].max()), 0.0) if core.any() else 0.0
        hit = good & (size > np.maximum(cutoff_sigma * sig, floor))
        model[hit] = sm[hit]
    return model, sigma0
