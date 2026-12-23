"""段階 2-C:マルチビーム受信機(基準はビーム配置を空に固定)の FMLO 観測を最後まで回して、スキャンパターンの精度を比べる

  正解キューブ(ガウシアン、ビーム畳み込み)→ 配列中心の軌跡 + 回転 → 全ビームの FMLO 観測
  (変調・大気は全ビーム共通、熱雑音・装置雑音は独立)→ 反復 PCA(ビームごと / 全ビームまとめて)
  → 全ビーム・全パスをグリッディング → 評価(直径 coverage.region_size_arcsec の円の内側)

条件は config の sweep.simulation(conditions = [パターン, 配列, 回転] の組、sigmas、removal_modes)の
全組み合わせ。パターン・配列・回転の中身は sweep.patterns / arrays / rotations の上書き。

使い方:
    python run_step2c_multibeam.py                                       # outputs/step2c_multibeam/
    python run_step2c_multibeam.py --set spectrometer.n_channels=512     # 手元で軽く(本番は Kaggle で 2048 ch)
    python run_step2c_multibeam.py --sigmas 20 --removal-modes per_beam joint
    python run_step2c_multibeam.py --conditions spiral,2x2_50,fixed_0
    python run_step2c_multibeam.py --n-components 1 2 3 4 5 --removal-modes per_beam joint   # 除く成分の数 K を振る

出力:条件ごとのフォルダ(metrics.json、maps.npz、図)と、まとめ(multibeam_metrics.csv、mb_summary.png)。
K を 2 つ以上指定したときは、除去方法ごとの最良どうしの比較(best_k.csv)と K に対する図(mb_ksweep.png)も出す
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from fmlo_sim import coverage, evaluation, mapping, multibeam, pipeline, sky_motion
from fmlo_sim import cube as cube_mod
from fmlo_sim import trajectory as traj_mod
from fmlo_sim.config import config_from_dict, multibeam_n_beams, parse_set_args, read_yaml
from fmlo_sim.provenance import collect_provenance
from run_fig6 import _get_git_info
from run_step2_scan import full_coverage_freq

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config" / "step2c_multibeam.yaml"


def disk_mask(map_grid, cfg):
    c = (cfg.scan.center_ra_arcsec, cfg.scan.center_dec_arcsec)
    rr, dd = np.meshgrid(map_grid.ra_arcsec - c[0], map_grid.dec_arcsec - c[1], indexing="ij")
    return np.hypot(rr, dd) <= cfg.coverage.region_size_arcsec / 2.0


def position_metrics(mom, mom_ref, spatial, map_grid):
    """基準に対する積分強度マップの形のずれ

    peak_ratio   : 最大値の比。flux_ratio : 和の比
    shift_arcsec : 位置のずれ [ΔRA, ΔDec]。mom ≈ a × 基準(x − ずれ) の当てはめ(評価領域の全画素)。
                   天体がほとんど復元されていない(a < 0.1)ときは None
    shape_error  : 基準のピークの 1 割以上の画素での |復元 − 基準| の和 / 基準の和(0 なら完全に一致。
                   雑音があると 0 にはならない)
    """
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    sel = spatial & np.isfinite(mom) & np.isfinite(mom_ref)
    pix = map_grid.pixel_arcsec
    ref0 = np.nan_to_num(mom_ref)
    ij = np.array(np.nonzero(sel), dtype=float)
    peak = mom_ref[sel].max()
    if not peak > 0:
        return {"peak_ratio": None, "flux_ratio": None, "shift_arcsec": None, "shape_error": None}

    def residual(p):
        moved = map_coordinates(ref0, ij - np.array(p[1:])[:, None] / pix, order=3, mode="nearest")
        return (p[0] * moved - mom[sel]) / peak

    fit = least_squares(residual, [1.0, 0.0, 0.0], x_scale=[1.0, pix, pix]).x
    bright = sel & (mom_ref >= 0.1 * peak)
    a, b = mom[bright], mom_ref[bright]
    return {"peak_ratio": float(mom[sel].max() / peak), "flux_ratio": float(mom[sel].sum() / mom_ref[sel].sum()),
            "shift_arcsec": [float(fit[1]), float(fit[2])] if fit[0] >= 0.1 else None,
            "shape_error": float(np.abs(a - b).sum() / b.sum())}


def run_one(cfg, outdir=None, make_plots=True, log=print):
    """1 条件を最後まで回して評価値(と図用の配列)を返す"""
    t0 = time.time()
    src = cfg.source
    sky = pipeline.make_internal_sky_cube(cfg)
    traj = traj_mod.make_trajectory(cfg)
    tracks = sky_motion.beam_tracks(traj, cfg)
    map_grid = multibeam.make_map_grid(cfg, *tracks.all_ra_dec())
    assumed = (tracks.ra_assumed, tracks.dec_assumed) if tracks.has_position_error else ()

    total = reference = position_only = None
    shifts_all, iter_info, grid = [], {}, None
    for p in np.unique(traj.pass_index):
        obs = multibeam.observe_pass(sky, cfg, traj, tracks.ra, tracks.dec, int(p), *assumed)
        grid = obs.grid
        red = multibeam.reduce_pass(obs, cfg, map_grid, release_signal=True)
        total = red.gridded if total is None else total + red.gridded
        reference = red.reference if reference is None else reference + red.reference
        if assumed:
            position_only = red.position_only if position_only is None else position_only + red.position_only
        shifts_all.append(obs.shifts_ch)
        it = red.iterative
        if it is not None:
            iter_info[obs.name] = {"n_iter": it.n_iter, "converged": it.converged, "model_norm": it.model_norm}
        log(f"    {obs.name}: {obs.n_beams} ビーム × {obs.shifts_ch.size} サンプル × {grid.n_channels} ch、"
            f"反復 {it.n_iter if it else 0} 回")
        del obs, red

    restored, ref = total.data, reference.data
    n_wide = grid.n_wide
    rr, dd = map_grid.pixel_centers()
    truth = cube_mod.sample_spectra(sky.data, sky.ra_arcsec, sky.dec_arcsec, rr, dd).reshape(*map_grid.shape, n_wide)
    in_line, line_free = evaluation.line_masks(grid.freq_ghz, src.center_freq_ghz, src.line_fwhm_kms,
                                               cfg.evaluation.line_free_n_fwhm)
    freq_valid = full_coverage_freq(shifts_all, grid.start0, grid.n_channels, n_wide)
    spatial = disk_mask(map_grid, cfg) & np.isfinite(restored).any(axis=2)
    m = evaluation.evaluate_scan_cube(restored, ref, truth, spatial, freq_valid, in_line, line_free,
                                      map_grid.ra_arcsec, map_grid.dec_arcsec, grid.channel_width_ghz,
                                      src.center_freq_ghz, map_grid.pixel_arcsec, src.center_ra_arcsec,
                                      src.center_dec_arcsec)
    line = in_line & freq_valid
    mom = evaluation.moment0_map(restored, line, grid.channel_width_ghz, src.center_freq_ghz)
    mom_ref = evaluation.moment0_map(ref, line, grid.channel_width_ghz, src.center_freq_ghz)
    m["regions"] = evaluation.region_stats(mom, mom_ref, spatial)
    # 自転と位置の誤差。position_only は雑音も除去もなしで、解析で使う位置の誤差だけの影響を見る
    m["sky_motion"] = sky_motion.summary(traj, tracks, cfg)
    mom_pos = mom_ref if position_only is None else evaluation.moment0_map(
        position_only.data, line, grid.channel_width_ghz, src.center_freq_ghz)
    m["position_only"] = position_metrics(mom_pos, mom_ref, spatial, map_grid)
    m["restored_shape"] = position_metrics(mom, mom_ref, spatial, map_grid)
    # 画素ごとの雑音(輝線のない周波数での restored − reference の RMS)とその空間的なむら
    free = freq_valid & line_free
    import warnings

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # データのない画素(全周波数 NaN)
        noise_map = np.sqrt(np.nanmean((restored[:, :, free] - ref[:, :, free]) ** 2, axis=2))
    nm = noise_map[spatial & np.isfinite(noise_map)]
    m["noise_map_n_pixels"] = int(nm.size)
    if nm.size and not nm.any():             # 雑音なしの計算
        m["noise_map_mean_k"], m["noise_map_cv"], m["noise_map_p95_over_median"] = 0.0, None, None
    elif nm.size:
        m["noise_map_mean_k"] = float(nm.mean())
        m["noise_map_cv"] = float(nm.std() / nm.mean())
        m["noise_map_p95_over_median"] = float(np.percentile(nm, 95) / np.median(nm))
    else:
        # 評価領域に有限の雑音の画素がない(原因の調査用に記録だけして止めない)
        log(f"    注意: 雑音マップの有効画素が 0(輝線のない周波数 {int(free.sum())} ch、"
            f"評価領域 {int(spatial.sum())} 画素、restored の有限な割合 {float(np.isfinite(restored).mean()):.3f})")
        m["noise_map_mean_k"] = m["noise_map_cv"] = m["noise_map_p95_over_median"] = None
    # 走査方向の筋:積分強度の残差を 2 次元 FFT し、k_RA ≈ 0 / k_Dec ≈ 0 の軸上のパワーの割合
    res = np.where(spatial, np.nan_to_num(mom - mom_ref), 0.0)
    pw = np.abs(np.fft.fft2(res)) ** 2
    pw[0, 0] = 0.0
    m["residual_axis_power_frac"] = float((pw[0, :].sum() + pw[:, 0].sum()) / pw.sum()) if pw.sum() > 0 else 0.0
    cov = coverage.evaluate(cfg, traj)["metrics"]
    m["coverage_disk"] = cov["regions"]["disk"]
    m["duty"] = cov["duty"]
    m["iterative_pca"] = iter_info
    m["elapsed_s"] = float(traj.elapsed_s)
    m["runtime_s"] = float(time.time() - t0)
    maps = {"ra_arcsec": map_grid.ra_arcsec, "dec_arcsec": map_grid.dec_arcsec, "mom0_restored": mom,
            "mom0_reference": mom_ref, "mom0_position_only": mom_pos, "noise_map_k": noise_map, "spatial": spatial}
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump({"config": cfg.to_dict(), "metrics": m}, f, indent=2, ensure_ascii=False, default=float)
        np.savez_compressed(outdir / "maps.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in maps.items()})
        if make_plots:
            plot_run(outdir / "mb_maps.png", maps, cfg, m)
    return m, maps


def plot_run(path, maps, cfg, m):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    ra, dec = maps["ra_arcsec"], maps["dec_arcsec"]
    ext = [ra[-1] + 5, ra[0] - 5, dec[0] - 5, dec[-1] + 5]
    ref, res = maps["mom0_reference"], maps["mom0_restored"]
    vmax = np.nanmax(ref)
    panels = [("Reference (noise-free, same gridding)", ref, "viridis", (0, vmax), "K km/s"),
              ("Restored (FMLO multibeam)", res, "viridis", (0, vmax), "K km/s"),
              ("Restored − reference", res - ref, "RdBu_r", (-0.1 * vmax, 0.1 * vmax), "K km/s"),
              ("Noise per pixel (line-free RMS)", maps["noise_map_k"], "magma",
               (0, 2 * np.nanmedian(maps["noise_map_k"][maps["spatial"]])), "K")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), constrained_layout=True)
    for ax, (title, data, cmap, (lo, hi), unit) in zip(axes, panels):
        im = ax.imshow(np.asarray(data, float).T[:, ::-1], origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi)
        ax.add_patch(Circle((cfg.scan.center_ra_arcsec, cfg.scan.center_dec_arcsec),
                            cfg.coverage.region_size_arcsec / 2, fill=False, ec="white", ls="--", lw=0.8))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Relative RA (arcsec)")
        ax.set_ylabel("Relative Dec (arcsec)")
        fig.colorbar(im, ax=ax, shrink=0.8, label=unit)
    fig.suptitle(f"{cfg.trajectory.pattern}, {cfg.multibeam.n_beams} beams, rotation {cfg.multibeam.rotation.mode}, "
                 f"σ = {cfg.source.sigma_arcsec:g}\", removal {cfg.multibeam.removal_mode} — flux "
                 f"{m['flux_recovery_vs_reference']:.3f}, peak {m['mom0_peak_ratio']:.3f}, noise "
                 f"{m['noise_map_mean_k'] or float('nan'):.3f} K (CV {m['noise_map_cv'] or float('nan'):.3f})",
                 fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


SUMMARY_KEYS = [
    ("flux_recovery_vs_reference", "Total flux recovery"),
    ("mom0_peak_ratio", "Integrated-intensity peak ratio"),
    ("noise_map_mean_k", "Mean noise per pixel [K]"),
    ("noise_map_cv", "Noise non-uniformity (CV across pixels)"),
    ("off_mean_residual_kkms", "Off-source mean residual [K km/s]"),
    ("residual_axis_power_frac", "Residual power on k-axes (stripes)"),
]


def best_k_rows(rows):
    """条件・天体の大きさ・除去方法ごとに、最良の K を選ぶ

    選ぶ基準は積分強度マップの残差 RMS(復元 − 基準、評価領域の内側)。天体の欠けと残った雑音の両方を含むので、
    K が大きすぎても小さすぎても大きくなる。正解を知っているシミュレーションでだけ使える基準である。
    at_edge = True は最良が振った範囲の端にあること(範囲の外にもっと良い K があるかもしれない)。
    """
    out = []
    for key in dict.fromkeys((r["condition"], r["sigma"], r["removal_mode"]) for r in rows):
        group = sorted((r for r in rows if (r["condition"], r["sigma"], r["removal_mode"]) == key),
                       key=lambda r: r["n_components"])
        b = min(group, key=lambda r: r["mom0_residual_rms_kkms"])
        ks = [r["n_components"] for r in group]
        out.append({"condition": key[0], "sigma": key[1], "removal_mode": key[2], "best_k": b["n_components"],
                    "best_k_total": b["n_components_total"], "at_edge": b["n_components"] in (ks[0], ks[-1]),
                    "k_min": ks[0], "k_max": ks[-1],
                    **{k: b[k] for k in ("mom0_residual_rms_kkms", "flux_recovery_vs_reference", "mom0_peak_ratio",
                                         "faint_flux_ratio", "noise_map_mean_k")}})
    return out


def plot_ksweep(path, rows):
    """K に対するフラックス・残差・雑音。列が天体の大きさ、線が条件 × 除去方法"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    sigmas = sorted({r["sigma"] for r in rows})
    series = list(dict.fromkeys((r["condition"], r["removal_mode"]) for r in rows))
    if len(series) > len(colors):
        print(f"    注意: 線が {len(series)} 本あるので、図は最初の {len(colors)} 本だけ描く(全部は CSV にある)")
        series = series[:len(colors)]
    panels = [("flux_recovery_vs_reference", "Total flux recovery"),
              ("mom0_residual_rms_kkms", "Residual RMS [K km/s]"),
              ("noise_map_mean_k", "Noise per pixel [K]")]
    fig, axes = plt.subplots(len(panels), len(sigmas), figsize=(3.4 * len(sigmas) + 1.0, 8.4), sharex=True,
                             sharey="row", squeeze=False, constrained_layout=True)
    for i, (key, label) in enumerate(panels):
        for j, s in enumerate(sigmas):
            ax = axes[i, j]
            for (cond, mode), color, marker in zip(series, colors, markers):
                pts = sorted((r["n_components"], r[key]) for r in rows
                             if (r["condition"], r["removal_mode"], r["sigma"]) == (cond, mode, s) and r[key] is not None)
                if pts:
                    ax.plot(*zip(*pts), color=color, marker=marker, ms=6, lw=2, mec="white", mew=0.8,
                            label=f"{cond} | {mode}")
            if key == "flux_recovery_vs_reference":
                ax.axhline(1.0, color="#c2c2c2", lw=1, zorder=0)
                ax.set_title(f"σ = {s:g}\"", fontsize=11, color="#191919")
            elif key == "mom0_residual_rms_kkms":
                ax.set_yscale("log")
            if i == len(panels) - 1:
                ax.set_xlabel("Removed components K", color="#666666")
                ax.set_xticks(sorted({r["n_components"] for r in rows}))
            if j == 0:
                ax.set_ylabel(label, color="#666666")
            ax.grid(color="#e7e7e7", lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors="#666666")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#c2c2c2")
    handles = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=max(1, int(fig.get_figwidth() // 4.5)),
               frameon=False, fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = list(dict.fromkeys(r["condition"] for r in rows))
    groups = list(dict.fromkeys((r["sigma"], r["removal_mode"], r["n_components"]) for r in rows))
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), constrained_layout=True)
    width = 0.8 / max(1, len(groups))
    for ax, (key, title) in zip(axes.ravel(), SUMMARY_KEYS):
        for gi, (s, mode, k) in enumerate(groups):
            vals = [next((float(r[key]) for r in rows if r["condition"] == c and r["sigma"] == s
                          and r["removal_mode"] == mode and r["n_components"] == k and r.get(key) is not None),
                         np.nan) for c in conds]
            ax.bar(np.arange(len(conds)) + (gi - (len(groups) - 1) / 2) * width, vals, width,
                   label=f"σ = {s:g}\", {mode}, K = {k}")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        if key in ("flux_recovery_vs_reference", "mom0_peak_ratio"):
            ax.axhline(1.0, color="0.4", lw=0.8)
        ax.axhline(0.0, color="0.6", lw=0.6)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Multibeam FMLO: scan patterns at equal observing time", fontsize=11)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--outdir", default=str(HERE / "outputs" / "step2c_multibeam"))
    ap.add_argument("--conditions", nargs="*", help="パターン,配列,回転(例 spiral,2x2_50,fixed_0)")
    ap.add_argument("--sigmas", nargs="*", type=float)
    ap.add_argument("--removal-modes", nargs="*")
    ap.add_argument("--n-components", nargs="*", type=int,
                    help="除く成分の数 K(removal.n_components)。複数指定すると全部を回す")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="全条件に共通の上書き。複数指定可")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = read_yaml(args.config)
    sweep = data.pop("sweep")
    sim = sweep["simulation"]
    conds = [c.split(",") for c in args.conditions] if args.conditions else sim["conditions"]
    sigmas = args.sigmas or sim["sigmas"]
    modes = args.removal_modes or sim["removal_modes"]
    common = parse_set_args(args.set)
    if args.n_components and "removal.n_components" in common:
        ap.error("K は --n-components と --set removal.n_components のどちらか一方で指定してください")
    ks = args.n_components or [None]         # None:設定ファイル(または --set)の値
    rows = []
    def n_beams(arr):
        return multibeam_n_beams(data, {**sweep["arrays"][arr], **common})

    # 1 ビームでは joint は per_beam と同じ計算なので、per_beam もあれば飛ばす
    jobs = [(c, s, mode, k) for c in conds for s in sigmas for mode in modes for k in ks
            if not (mode == "joint" and "per_beam" in modes and n_beams(c[1]) == 1)]
    print(f"{len(jobs)} 条件を実行します")
    for (pat, arr, rot), s, mode, k in jobs:
        over = {**sweep["patterns"][pat], **sweep["arrays"][arr],
                **(sweep["rotations"][rot] if rot in sweep["rotations"] else {}),
                "source.sigma_arcsec": float(s), "multibeam.removal_mode": mode, **common}
        if k is not None:
            over["removal.n_components"] = k
        cfg = config_from_dict(data, over)
        name = f"{pat}__{arr}__{rot}__s{s:g}__{mode}" + ("" if k is None else f"__K{k}")
        print(f"  {name}")
        m, _ = run_one(cfg, outdir / name, make_plots=not args.no_plots, log=print)
        reg = m["regions"]
        row = {"condition": f"{pat} | {arr} | {rot}", "sigma": float(s), "removal_mode": mode,
               "n_components": cfg.removal.n_components,
               # 1 パスで時系列から除く成分の総数(ビームごとの除去は K × ビーム数)
               "n_components_total": cfg.removal.n_components * (cfg.multibeam.n_beams if mode == "per_beam" else 1),
               **{k: m[k] for k in ("flux_recovery_vs_reference", "mom0_peak_ratio", "voxel_peak_ratio",
                                    "cube_line_free_rms_k", "noise_map_mean_k", "noise_map_cv",
                                    "noise_map_p95_over_median", "mom0_residual_rms_kkms",
                                    "residual_axis_power_frac", "peak_position_error_arcsec", "duty",
                                    "elapsed_s", "runtime_s")},
               "off_mean_residual_kkms": reg["off"]["mean_residual_kkms"],
               "bright_flux_ratio": reg["bright"]["flux_ratio"], "extended_flux_ratio": reg["extended"]["flux_ratio"],
               "faint_flux_ratio": reg["faint"]["flux_ratio"],
               "coverage_teff_mean_s": m["coverage_disk"]["teff_mean_s"],
               "coverage_teff_cv": m["coverage_disk"]["teff_cv"]}
        rows.append(row)
        def fmt(v, spec):
            # 天体が地図を埋めると「外側」の領域が無く None になる(σ 250" など)
            return "-" if v is None else format(v, spec)

        print(f"    フラックス {fmt(row['flux_recovery_vs_reference'], '.3f')}  ピーク {fmt(row['mom0_peak_ratio'], '.3f')}  "
              f"雑音 {fmt(row['noise_map_mean_k'], '.4f')} K(むら {fmt(row['noise_map_cv'], '.3f')})  "
              f"外側の残差 {fmt(row['off_mean_residual_kkms'], '+.3f')} K km/s  ({row['runtime_s']:.0f} s)")
        with open(outdir / "multibeam_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(outdir / "multibeam_summary.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "sweep": sweep, "set": common,
                   "provenance": collect_provenance(_get_git_info(), sys.argv, args.config)},
                  f, indent=2, ensure_ascii=False, default=float)
    if not args.no_plots and rows and len(ks) == 1:   # K を振ったときは棒が多すぎるので mb_ksweep.png を見る
        plot_summary(outdir / "mb_summary.png", rows)
    if len(ks) > 1 and rows:
        best = best_k_rows(rows)
        with open(outdir / "best_k.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(best[0]))
            w.writeheader()
            w.writerows(best)
        print("最良の K(積分強度の残差 RMS が最小):")
        for b in best:
            print(f"  {b['condition']}  σ {b['sigma']:g}\"  {b['removal_mode']}: K = {b['best_k']}"
                  f"{'(振った範囲の端)' if b['at_edge'] else ''}  残差 {b['mom0_residual_rms_kkms']:.2f} K km/s  "
                  f"フラックス {b['flux_recovery_vs_reference']:.3f}")
        if not args.no_plots:
            plot_ksweep(outdir / "mb_ksweep.png", rows)
    print(f"出力先: {outdir}")


if __name__ == "__main__":
    main()
