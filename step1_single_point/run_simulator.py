"""一連のシミュレーター:ガウシアンの正解キューブ → FMLO 観測 → 雑音の添加 → 3D キューブの再構成

  1. 正解キューブ(RA × Dec × 周波数のガウシアン。ビームで畳み込む)
  2. 1 ビーム OTF で x-scan・y-scan しながら LO を変調(FMLO)して時系列を作る
  3. 熱雑音・大気(1/f^α)・装置の 1/f 雑音を足す(大気は Gateau の出力に差し替えられる)
  4. 反復 PCA で相関雑音を除き、復調してグリッディング → basket weave で 3D キューブを再構成
  5. 各段階の図(PNG)と、ブラウザで操作できる HTML(チャンネルのスライダー、3D の等値面)

使い方:
    python run_simulator.py                                   # outputs/simulator/
    python run_simulator.py --set source.peak_k=1.0 --outdir outputs/simulator_peak1
    python run_simulator.py --set noise.atmosphere.model=external \\
        --set noise.atmosphere.external_path=data/gateau_atm.npz   # Gateau の大気

メモリを抑えるため、パスごとに観測 → 除去 → グリッディングを済ませ、大きな時系列は図に使う窓だけ残す。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fmlo_sim import cube as cube_mod
from fmlo_sim import evaluation, mapping, modulation, noise, pipeline, plotting, scan, viz_simulator
from fmlo_sim.config import load_config, parse_set_args
from fmlo_sim.provenance import collect_provenance
from fmlo_sim.units import freq_to_velocity
from run_fig6 import _get_git_info

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config" / "simulator.yaml"
WINDOW_HALF_S = 4.0          # 図に残す時系列の窓(天体中心を通る時刻の前後 [s])


def snapshot_window(obs, half_s, dt_s):
    """天体中心に最も近い時刻の前後 half_s 秒の添字"""
    p = obs.scan_pass
    c = int(np.argmin(np.hypot(p.ra_arcsec, p.dec_arcsec)))
    h = int(round(half_s / dt_s))
    return slice(max(0, c - h), min(p.n_time, c + h + 1))


def run(cfg, outdir, make_plots=True, cli_argv=None, config_path=None):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    src, m, dt = cfg.source, cfg.mapping, cfg.modulation.dt_s
    if cfg.scan.mode == "single_point":
        raise SystemExit("3D キューブを再構成するには scan.mode を x_scan / y_scan / basket_weave にしてください")

    # 1. 正解キューブ
    sky = pipeline.make_internal_sky_cube(cfg)
    passes = scan.make_passes(cfg)
    map_grid = mapping.make_map_grid(cfg)
    print(f"正解キューブ {sky.data.shape}、パス {[p.name for p in passes]}、出力グリッド {map_grid.shape}")

    sigma_t = noise.radiometer_sigma_k(cfg.noise.thermal.tsys_k, cfg.spectrometer.channel_width_mhz * 1e6, dt) \
        if cfg.noise.thermal.enabled else 0.0
    gridded, refs, iter_info, psd, snaps, shifts_all = {}, {}, {}, {}, {}, []
    noise_maps, observed_maps = {}, {}   # 3D 表示用:雑音だけ / 雑音を足した観測(PCA 前)を同じ方法でグリッディング
    grid = None
    for i, p in enumerate(passes):
        # 2-3. FMLO 観測 + 雑音
        o = scan.observe_pass(sky, cfg, p, i)
        grid = o.grid
        start0, n_wide, n_ch = grid.start0, grid.n_wide, grid.n_channels
        wmat = mapping.gridding_matrix(map_grid, p.ra_arcsec, p.dec_arcsec, m.kernel_fwhm_arcsec,
                                       m.kernel_support_fwhm)
        shifts_all.append(o.shifts_ch)
        geom = mapping.PassGeometry(p.name, p.ra_arcsec, p.dec_arcsec, o.shifts_ch, wmat)
        # 4. 反復 PCA → グリッディング
        red = mapping.reduce_passes(p.name, [o.observed], [geom], map_grid, start0, n_wide, cfg.removal)
        gridded[p.name] = red.gridded
        refs[p.name] = mapping.grid_tod(o.signal_tod, o.shifts_ch, start0, n_wide, wmat, map_grid.shape)
        observed_maps[p.name] = mapping.grid_tod(o.observed, o.shifts_ch, start0, n_wide, wmat, map_grid.shape)
        noise_maps[p.name] = mapping.grid_tod(o.observed - o.signal_tod, o.shifts_ch, start0, n_wide, wmat,
                                              map_grid.shape)
        it = red.iterative
        iter_info[p.name] = {"n_iter": it.n_iter, "converged": it.converged, "rel_change": it.rel_change,
                             "model_norm": it.model_norm, "tol": cfg.removal.tol}
        _, line_free = evaluation.line_masks(grid.freq_ghz, src.center_freq_ghz, src.line_fwhm_kms,
                                             cfg.evaluation.line_free_n_fwhm)
        ch_free = evaluation.line_free_channels(line_free, o.shifts_ch, start0, n_ch)
        tods = {f"noise: {k}": v for k, v in o.noise.components.items()}
        tods.update({"observed": o.observed, "after iterative PCA": red.cleaned[0]})
        psd[p.name] = evaluation.psd_comparison(tods, dt, ch_free, sigma_t)
        w = snapshot_window(o, WINDOW_HALF_S, dt)
        demod, _ = modulation.demodulate_tod(o.signal_tod[w], o.shifts_ch[w], start0, n_wide)
        snaps[p.name] = {
            "name": p.name, "time_s": p.time_s[w], "ra": p.ra_arcsec[w], "dec": p.dec_arcsec[w],
            "shifts_ch": o.shifts_ch[w], "signal": o.signal_tod[w], "signal_demod": demod,
            "noise": {k: v[w] for k, v in o.noise.components.items()}, "observed": o.observed[w],
            "removed": red.removed[0][w], "model": red.model_tod[0][w], "cleaned": red.cleaned[0][w],
            "common": {"thermal": o.noise.components.get("thermal", np.zeros_like(o.observed)).mean(axis=1),
                       **{k: v.mean(axis=1) for k, v in o.noise.components.items() if k != "thermal"},
                       "after iterative PCA": red.cleaned[0].mean(axis=1)},
        }
        print(f"  {p.name}: {p.n_time} サンプル × {n_ch} ch、反復 {it.n_iter} 回(収束 {it.converged})")
        del o, red, demod

    # basket weave(重み付き平均またはフーリエ)
    names = [p.name for p in passes]
    if len(names) == 2:
        if m.basket_weave_method == "weighted_mean":
            restored = mapping.combine_weighted_mean([gridded[n] for n in names]).data
            reference = mapping.combine_weighted_mean([refs[n] for n in names]).data
            observed_cube = mapping.combine_weighted_mean([observed_maps[n] for n in names]).data
            noise_cube = mapping.combine_weighted_mean([noise_maps[n] for n in names]).data
        else:
            restored = mapping.combine_fourier(gridded[names[0]].data, gridded[names[1]].data)
            reference = mapping.combine_fourier(refs[names[0]].data, refs[names[1]].data)
            observed_cube = mapping.combine_fourier(observed_maps[names[0]].data, observed_maps[names[1]].data)
            noise_cube = mapping.combine_fourier(noise_maps[names[0]].data, noise_maps[names[1]].data)
    else:
        restored, reference = gridded[names[0]].data, refs[names[0]].data
        observed_cube, noise_cube = observed_maps[names[0]].data, noise_maps[names[0]].data
    del observed_maps, noise_maps

    # 評価
    start0, n_wide, n_ch = grid.start0, grid.n_wide, grid.n_channels
    rr, dd = map_grid.pixel_centers()
    truth = cube_mod.sample_spectra(sky.data, sky.ra_arcsec, sky.dec_arcsec, rr, dd).reshape(*map_grid.shape, n_wide)
    in_line, line_free = evaluation.line_masks(grid.freq_ghz, src.center_freq_ghz, src.line_fwhm_kms,
                                               cfg.evaluation.line_free_n_fwhm)
    from run_step2_scan import full_coverage_freq, scanned_pixels   # 同じ定義を使う
    freq_valid = full_coverage_freq(shifts_all, start0, n_ch, n_wide)   # 全サンプルで観測された周波数
    spatial = scanned_pixels(map_grid, passes)
    metrics = evaluation.evaluate_scan_cube(
        restored, reference, truth, spatial, freq_valid, in_line, line_free, map_grid.ra_arcsec,
        map_grid.dec_arcsec, grid.channel_width_ghz, src.center_freq_ghz, map_grid.pixel_arcsec,
        src.center_ra_arcsec, src.center_dec_arcsec)
    summary = {
        "config": cfg.to_dict(),
        "frequency_grid": {"n_wide": int(n_wide), "start0": int(start0), "n_channels": int(n_ch),
                           "channel_width_mhz": cfg.spectrometer.channel_width_mhz,
                           "shift_levels_ch": sorted({int(s) for s in snaps[names[0]]["shifts_ch"]})},
        "sampling": scan.sampling_summary(cfg, passes),
        "thermal_sigma_per_sample_k": float(sigma_t),
        "iterative_pca": iter_info,
        "metrics_basket_weave" if len(names) == 2 else "metrics": metrics,
        "psd_excess": {n: c["excess"] for n, c in psd.items()},
        "provenance": collect_provenance(_get_git_info(), cli_argv, config_path),
    }
    with open(outdir / "metrics_simulator.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    np.savez_compressed(outdir / "cubes_simulator.npz", ra_arcsec=map_grid.ra_arcsec,
                        dec_arcsec=map_grid.dec_arcsec, freq_ghz=grid.freq_ghz,
                        truth_on_grid=truth.astype(np.float32), reference=reference.astype(np.float32),
                        restored=restored.astype(np.float32), noise_only=noise_cube.astype(np.float32),
                        observed_before_pca=observed_cube.astype(np.float32))

    if make_plots:
        make_figures(cfg, outdir, sky, passes, map_grid, grid, truth, reference, restored, freq_valid,
                     in_line, snaps, iter_info, psd, noise_cube, observed_cube)
    return summary


def make_figures(cfg, outdir, sky, passes, map_grid, grid, truth, reference, restored, freq_valid, in_line,
                 snaps, iter_info, psd, noise_cube=None, observed_cube=None):
    src = cfg.source
    vel = freq_to_velocity(grid.freq_ghz, src.center_freq_ghz)
    dv = abs(vel[1] - vel[0])
    fw = src.line_fwhm_kms
    chan_vels = [-fw, -fw / 2, 0.0, fw / 2, fw]
    ra, dec = map_grid.ra_arcsec, map_grid.dec_arcsec
    first = snaps[passes[0].name]

    viz_simulator.plot_truth_cube(outdir / "sim01_truth_cube.png", sky.data, sky.ra_arcsec, sky.dec_arcsec, vel,
                                  in_line, dv, passes, chan_vels)
    n_ch = grid.n_channels
    # 輝線中心(広いグリッドの mid)のまわりを、変調後の輝線の全位置が入る幅で拡大する
    span = cfg.modulation.max_abs_shift_ch + 3 * int(np.ceil(fw / dv))
    mid = int(np.argmin(np.abs(vel)))
    snap_plot = dict(first, ch_range=(max(0, mid - grid.start0 - span), min(n_ch, mid - grid.start0 + span)),
                     wide_range=(max(0, mid - span), min(grid.n_wide, mid + span)))
    viz_simulator.plot_fmlo_observation(outdir / "sim02_fmlo_observation.png", snap_plot,
                                        cfg.spectrometer.channel_width_mhz)
    viz_simulator.plot_noise(outdir / "sim03_noise.png", first, first["common"], cfg.modulation.dt_s)
    for name, c in psd.items():
        plotting.plot_psd_vs_thermal(outdir / f"sim04_psd_{name}.png", c, title_prefix=f"{name}: ")
    viz_simulator.plot_iterative_pca(outdir / "sim05_iterative_pca.png", first, iter_info)

    cubes = {"Ground truth (on map grid)": truth, "Reconstructed": restored}
    viz_simulator.plot_cube_comparison(outdir / "sim06_cube_comparison.png", cubes, ra, dec, vel,
                                       in_line & freq_valid, dv, chan_vels, ("Reconstructed", "Ground truth (on map grid)"))
    cubes_ref = {"Reference (noise-free, same gridding)": reference, "Reconstructed": restored}
    viz_simulator.plot_cube_comparison(outdir / "sim06b_cube_vs_reference.png", cubes_ref, ra, dec, vel,
                                       in_line & freq_valid, dv, chan_vels,
                                       ("Reconstructed", "Reference (noise-free, same gridding)"))
    # 天体中心(source.center_*)から RA 方向に 0 / +1σ / +2σ の位置
    cx, cy = src.center_ra_arcsec, src.center_dec_arcsec
    i0, j0 = int(np.argmin(np.abs(ra - cx))), int(np.argmin(np.abs(dec - cy)))
    i1 = int(np.argmin(np.abs(ra - (cx + src.sigma_arcsec))))
    i2 = int(np.argmin(np.abs(ra - (cx + 2 * src.sigma_arcsec))))
    spectra = {}
    for label, (i, j) in {f"center (RA {ra[i0]:.0f}\", Dec {dec[j0]:.0f}\")": (i0, j0),
                          f"RA {ra[i1]:+.0f}\" (1σ)": (i1, j0), f"RA {ra[i2]:+.0f}\" (2σ)": (i2, j0)}.items():
        spectra[label] = {"Ground truth (on map grid)": truth[i, j],
                          "Reference (noise-free, same gridding)": reference[i, j], "Reconstructed": restored[i, j]}
    viz_simulator.plot_spectra(outdir / "sim07_spectra.png", vel, freq_valid, spectra, (-4 * fw, 4 * fw))

    # 対話 HTML:輝線 ±2.5 FWHM のチャンネル
    sel = np.flatnonzero((np.abs(vel) <= 2.5 * fw) & freq_valid)
    sel = sel[np.argsort(vel[sel])]
    viewer = {"Ground truth (on map grid)": truth, "Reconstructed": restored,
              "Residual (reconstructed − truth)": restored - truth}
    viz_simulator.write_channel_viewer(outdir / "sim_channel_viewer.html", viewer, ra, dec, vel, sel,
                                       "FMLO simulator: channel maps (drag the slider / press Play)")
    # 3D:① 正解 ② 雑音だけ ③ 正解 + 雑音(PCA 前)④ 反復 PCA 後。②③ は大気のオフセット(約 50 K)があると
    # 箱全体が等値面より上になるので、表示用に雑音キューブの中央値を ②③ の両方から同じだけ引く
    cubes3d = {"1. Ground truth": truth}
    if noise_cube is not None and observed_cube is not None:
        off = float(np.nanmedian(noise_cube[:, :, sel]))
        cubes3d[f"2. Noise only ({off:+.1f} K offset removed)"] = noise_cube - off
        cubes3d[f"3. Truth + noise, before PCA ({off:+.1f} K offset removed)"] = observed_cube - off
    cubes3d["4. After iterative PCA (reconstructed)"] = restored
    viz_simulator.write_cube_3d(outdir / "sim_cube3d.html", cubes3d, ra, dec, vel, sel[::2],
                                title="FMLO simulator: 3D cube (isosurfaces at 10/30/60 % of the truth peak, "
                                      "same levels in every panel)", ncols=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="設定ファイル(既定: config/simulator.yaml)")
    parser.add_argument("--outdir", default=str(HERE / "outputs" / "simulator"))
    parser.add_argument("--set", action="append", metavar="KEY=VALUE", help="設定の上書き。複数指定可")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, parse_set_args(args.set))
    s = run(cfg, args.outdir, make_plots=not args.no_plots, cli_argv=sys.argv, config_path=str(args.config))
    mm = s.get("metrics_basket_weave", s.get("metrics"))
    print(f"RMSE(基準との差) {mm['cube_rmse_vs_reference_k']:.4f} K、輝線なし領域の RMS {mm['cube_line_free_rms_k']:.4f} K")
    print(f"フラックス回復率 {mm['flux_recovery_vs_reference']:.3f}(基準比)/ {mm['flux_recovery_vs_truth']:.3f}(正解比)、"
          f"積分強度ピーク比 {mm['mom0_peak_ratio']:.3f}、ピーク位置誤差 {mm['peak_position_error_arcsec']:.1f}\"")
    print(f"出力先: {args.outdir}")


if __name__ == "__main__":
    main()
