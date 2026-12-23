"""軌跡だけで計算できる評価(段階 2-C の走査パターンの絞り込み、雑音のシミュレーションなし)

各ビームのサンプルを、地図と同じガウシアンカーネルで画素に配る(重み w)。
1 サンプルの雑音が σ のとき、画素の雑音は σ sqrt(Σw²) / Σw なので、
    実効的なサンプル数 N_eff = (Σw)² / Σw²、実効積分時間 t_eff = N_eff Δt
が「その画素をどれだけ観測したか」の尺度になる。これを使って

  均一さ       : 評価領域での t_eff のばらつき(変動係数・最小 / 平均・平均の半分未満の画素の割合)
  感度         : 評価領域での画素の雑音(σ 単位)の RMS
  ビームの均等さ: 画素ごとに、ビーム別の Σw がどれだけそろっているか(変動係数)
  走査方向     : 画素ごとの、走査方向(0〜180° を n 分割)別の Σw の正規化エントロピー(0 = 一方向、1 = 全方向均等)
  変調の均等さ : 画素ごとの、LO の変調の段(シフト量)別の Σw ÷ 全体での段の割合 の変動係数
                 (FMLO 特有。0 が理想 = どの画素も全体と同じ配分で各段を観測している)
  訪問の回数   : 画素ごとに、別々の時間区切り(visit_block_s)に何回観測したか
  効率         : 評価領域に入ったビームサンプルの割合 × 記録時間 / 経過時間(折り返しで記録しない時間を除く)
  運動         : 配列中心の速度・加速度、上限の 1.1 倍を超える時間の割合、
                 遅い(scan_speed × slow_speed_frac 未満)時間の割合

を出す。細かいグリッド(fine_pixel_arcsec、カーネル FWHM = ビーム)の t_eff の変動係数で、ビーム尺度の筋も見る。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import modulation as modulation_mod
from . import sky_motion
from . import trajectory as traj_mod
from .config import spawn_rngs
from .units import fwhm_to_sigma


OVER_LIMIT_MARGIN = 1.1   # 速度・加速度が上限の何倍を超えたら「超過」と数えるか


@dataclass
class CoverageGrid:
    ra_arcsec: np.ndarray
    dec_arcsec: np.ndarray
    pixel_arcsec: float

    @property
    def shape(self):
        return (self.ra_arcsec.size, self.dec_arcsec.size)

    def offsets_from(self, center):
        rr, dd = np.meshgrid(self.ra_arcsec - center[0], self.dec_arcsec - center[1], indexing="ij")
        return rr, dd


def make_grid(half_extent, pixel, center=(0.0, 0.0)) -> CoverageGrid:
    n_half = int(np.ceil(half_extent / pixel - 1e-9))
    axis = np.arange(-n_half, n_half + 1) * pixel
    return CoverageGrid(axis + center[0], axis + center[1], pixel)


def region_masks(grid: CoverageGrid, size, center=(0.0, 0.0)) -> dict:
    """評価領域:中心の正方形(一辺 size)と円(直径 size)"""
    rr, dd = grid.offsets_from(center)
    half = size / 2.0 + 1e-9
    return {"square": (np.abs(rr) <= half) & (np.abs(dd) <= half), "disk": np.hypot(rr, dd) <= half}


def accumulate(grid: CoverageGrid, ra, dec, kernel_fwhm, support_fwhm, labels=None, visit_labels=None,
               visit_min_weight=0.5):
    """サンプルの重みを画素に配る

    ra, dec : (n,) サンプルの位置
    labels  : {名前: (ラベル (n,) の整数, ラベル数)}。名前ごとに (n_ra, n_dec, ラベル数) の Σw を返す
    visit_labels : (n,) の時間区切りの番号。w >= visit_min_weight の (画素, 区切り) の組の数を画素ごとに数える
    Returns dict: 'w' (Σw)、'w2' (Σw²)、各ラベル名、'visits'(visit_labels を与えたとき)
    """
    ra, dec = np.asarray(ra, float).ravel(), np.asarray(dec, float).ravel()
    labels = labels or {}
    n_ra, n_dec = grid.shape
    n_pix = n_ra * n_dec
    pix = grid.pixel_arcsec
    sigma = fwhm_to_sigma(kernel_fwhm)
    r_max = support_fwhm * kernel_fwhm
    ci = np.rint((ra - grid.ra_arcsec[0]) / pix).astype(int)
    cj = np.rint((dec - grid.dec_arcsec[0]) / pix).astype(int)
    reach = int(np.ceil(r_max / pix)) + 1
    w_sum = np.zeros(n_pix)
    w2_sum = np.zeros(n_pix)
    lab_sum = {k: np.zeros(n_pix * n) for k, (_, n) in labels.items()}
    visit_keys = []
    n_blocks = int(visit_labels.max()) + 1 if visit_labels is not None else 0
    for di in range(-reach, reach + 1):
        ii = ci + di
        ok_i = (ii >= 0) & (ii < n_ra)
        dx = grid.ra_arcsec[np.clip(ii, 0, n_ra - 1)] - ra
        for dj in range(-reach, reach + 1):
            jj = cj + dj
            ok = ok_i & (jj >= 0) & (jj < n_dec)
            dy = grid.dec_arcsec[np.clip(jj, 0, n_dec - 1)] - dec
            r2 = dx * dx + dy * dy
            ok &= r2 <= r_max ** 2
            if not ok.any():
                continue
            p = ii[ok] * n_dec + jj[ok]
            w = np.exp(-0.5 * r2[ok] / sigma ** 2)
            w_sum += np.bincount(p, weights=w, minlength=n_pix)
            w2_sum += np.bincount(p, weights=w * w, minlength=n_pix)
            for k, (lab, n) in labels.items():
                lab_sum[k] += np.bincount(p * n + lab[ok], weights=w, minlength=n_pix * n)
            if visit_labels is not None:
                strong = w >= visit_min_weight
                visit_keys.append(np.unique(p[strong].astype(np.int64) * n_blocks + visit_labels[ok][strong]))
    out = {"w": w_sum.reshape(n_ra, n_dec), "w2": w2_sum.reshape(n_ra, n_dec)}
    for k, (_, n) in labels.items():
        out[k] = lab_sum[k].reshape(n_ra, n_dec, n)
    if visit_labels is not None:
        keys = np.unique(np.concatenate(visit_keys)) if visit_keys else np.zeros(0, dtype=np.int64)
        out["visits"] = np.bincount(keys // n_blocks, minlength=n_pix).reshape(n_ra, n_dec).astype(float)
    return out


def effective_time(acc, dt):
    """実効積分時間 t_eff = (Σw)² / Σw² × Δt [s](観測していない画素は 0)"""
    w, w2 = acc["w"], acc["w2"]
    return np.divide(w * w, w2, out=np.zeros_like(w), where=w2 > 0) * dt


def label_cv(sums):
    """画素ごとの、ラベル別 Σw の変動係数(標準偏差 / 平均)。(n_ra, n_dec)"""
    mean = sums.mean(axis=2)
    return np.divide(sums.std(axis=2), mean, out=np.full(mean.shape, np.nan), where=mean > 0)


def label_entropy(sums):
    """画素ごとの、ラベル別 Σw の正規化エントロピー(0 = 1 つのラベルだけ、1 = 全ラベル均等)"""
    tot = sums.sum(axis=2, keepdims=True)
    p = np.divide(sums, tot, out=np.zeros_like(sums), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=2)
    h = h / np.log(sums.shape[2])
    h[tot[..., 0] <= 0] = np.nan
    return h


def _stats_in(values, mask):
    v = values[mask]
    v = v[np.isfinite(v)]
    return v


def evaluate(cfg, traj=None) -> dict:
    """cfg(trajectory・multibeam・scan・mapping・coverage・modulation)の軌跡を評価する

    Returns dict:
      metrics : 数値の評価値(下の 'region' ごと)
      maps    : 図用の配列(t_eff(地図・細かいグリッド)、ビームの変動係数、方向のエントロピー、変調の変動係数)
      traj, ra, dec, theta : 軌跡とビームの位置
    """
    traj = traj if traj is not None else traj_mod.make_trajectory(cfg)
    mb, cov, mp, sc = cfg.multibeam, cfg.coverage, cfg.mapping, cfg.scan
    dt = traj.dt_s
    tracks = sky_motion.beam_tracks(traj, cfg)
    ra, dec, theta = tracks.ra, tracks.dec, tracks.theta_deg      # 本当の位置
    n_beams, n_time = ra.shape
    center = (sc.center_ra_arcsec, sc.center_dec_arcsec)

    # ラベル:ビーム、走査方向、変調の段、訪問の時間区切り
    vx, vy = traj_mod.velocity(ra, dec, traj.time_s, dt)
    # 走査方向(向きは区別しない:0° と 180° は同じ)。ビンは 0° を中心にする(0° と 180° − ε が同じビン)
    ang = np.mod(np.arctan2(vy, vx), np.pi)
    nb_dir = cov.n_direction_bins
    dir_lab = np.mod(np.floor(ang / np.pi * nb_dir + 0.5).astype(int), nb_dir)
    moving = np.hypot(vx, vy) > 0
    beam_lab = np.repeat(np.arange(n_beams)[:, None], n_time, axis=1)
    idx = traj.sample_index
    shifts = modulation_mod.shifts_from_config(cfg.modulation, int(idx.max()) + 1,
                                               spawn_rngs(cfg.seed, 0)["modulation"])[idx]
    levels, fm_lab = np.unique(shifts, return_inverse=True)
    fm_lab = np.broadcast_to(fm_lab, (n_beams, n_time))
    visit = np.broadcast_to((traj.time_s // cov.visit_block_s).astype(int), (n_beams, n_time))

    half = sc.map_size_arcsec / 2.0 + np.abs(mb.offsets).max() + 2 * mp.kernel_fwhm_arcsec
    grid = make_grid(half, mp.grid_pixel_arcsec, center)
    labels = {"beam": (beam_lab.ravel(), n_beams), "fm": (np.asarray(fm_lab).ravel(), levels.size)}
    acc = accumulate(grid, ra, dec, mp.kernel_fwhm_arcsec, mp.kernel_support_fwhm, labels,
                     visit_labels=np.asarray(visit).ravel())
    # 走査方向は動いているサンプルだけで数える
    acc_dir = accumulate(grid, ra[moving], dec[moving], mp.kernel_fwhm_arcsec, mp.kernel_support_fwhm,
                         {"dir": (dir_lab[moving], nb_dir)})
    fine = make_grid(cov.region_size_arcsec / 2.0 + cfg.telescope.beam_fwhm_arcsec, cov.fine_pixel_arcsec,
                     center)
    acc_fine = accumulate(fine, ra, dec, cfg.telescope.beam_fwhm_arcsec, 1.5)

    teff = effective_time(acc, dt)
    teff_fine = effective_time(acc_fine, dt)
    noise_rel = np.divide(np.sqrt(acc["w2"]), acc["w"], out=np.full(teff.shape, np.nan), where=acc["w"] > 0)
    beam_cv = label_cv(acc["beam"]) if n_beams > 1 else np.zeros(teff.shape)
    dir_h = label_entropy(acc_dir["dir"])
    # 変調の段は全体でも均等ではない(stepped の往復では中の段が端の段の 2 倍)ので、全体の配分との比で測る
    level_frac = np.bincount(np.asarray(fm_lab).ravel(), minlength=levels.size) / fm_lab.size
    fm_cv = label_cv(acc["fm"] / level_frac[None, None, :])
    masks = region_masks(grid, cov.region_size_arcsec, center)
    masks_fine = region_masks(fine, cov.region_size_arcsec, center)

    # 評価領域に入ったビームサンプルの割合(中心からの距離で判定)
    rel_ra, rel_dec = ra - center[0], dec - center[1]
    half_r = cov.region_size_arcsec / 2.0
    in_sq = (np.abs(rel_ra) <= half_r) & (np.abs(rel_dec) <= half_r)
    in_disk = np.hypot(rel_ra, rel_dec) <= half_r
    kin = traj_mod.kinematics(traj)
    tr = cfg.trajectory
    duty = traj.recorded_s / traj.elapsed_s

    metrics = {
        "pattern": traj.name, "n_beams": int(n_beams), "rotation_mode": mb.rotation.mode,
        "elapsed_s": float(traj.elapsed_s), "recorded_s": float(traj.recorded_s), "duty": float(duty),
        "rotation_span_deg": float(theta.max() - theta.min()),
        "speed_mean": float(kin["speed"].mean()), "speed_max": float(kin["speed"].max()),
        "accel_p99": float(np.percentile(kin["accel"], 99)) if kin["accel"].size else 0.0,
        "accel_max": float(kin["accel"].max()) if kin["accel"].size else 0.0,
        # 上限ちょうどに張りつく軌跡(らせんの中心など)を数値の誤差で数えないよう、10 % の余裕を持たせる
        "frac_over_speed": float(np.mean(kin["speed"] > OVER_LIMIT_MARGIN * tr.max_speed_arcsec_s)),
        "frac_over_accel": float(np.mean(kin["accel"] > OVER_LIMIT_MARGIN * tr.max_accel_arcsec_s2))
        if kin["accel"].size else 0.0,
        "frac_slow": float(np.mean(kin["speed"] < cov.slow_speed_frac * sc.scan_speed_arcsec_s)),
        "regions": {},
    }
    for name, m in masks.items():
        t = _stats_in(teff, m)
        tf = _stats_in(teff_fine, masks_fine[name])
        n = _stats_in(noise_rel, m)
        in_reg = in_sq if name == "square" else in_disk
        metrics["regions"][name] = {
            "frac_samples_in_region": float(in_reg.mean()),
            "efficiency": float(in_reg.mean() * duty),
            "teff_mean_s": float(t.mean()),
            "teff_cv": float(t.std() / t.mean()) if t.mean() > 0 else float("nan"),
            "teff_min_over_mean": float(t.min() / t.mean()) if t.mean() > 0 else 0.0,
            "frac_below_half_mean": float(np.mean(t < 0.5 * t.mean())),
            "teff_fine_cv": float(tf.std() / tf.mean()) if tf.size and tf.mean() > 0 else float("nan"),
            "noise_rms_rel": float(np.sqrt(np.mean(n ** 2))) if n.size else float("nan"),
            "beam_cv_mean": float(np.nanmean(beam_cv[m])),
            "direction_entropy_mean": float(np.nanmean(dir_h[m])),
            "fm_cv_mean": float(np.nanmean(fm_cv[m])),
            "visits_mean": float(np.mean(acc["visits"][m])),
        }
    maps = {"grid": grid, "fine": fine, "teff": teff, "teff_fine": teff_fine, "beam_cv": beam_cv,
            "direction_entropy": dir_h, "fm_cv": fm_cv, "visits": acc["visits"], "masks": masks}
    return {"metrics": metrics, "maps": maps, "traj": traj, "ra": ra, "dec": dec, "theta": theta}
