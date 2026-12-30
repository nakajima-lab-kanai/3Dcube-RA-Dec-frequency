"""マルチビーム + FMLO + OTF の一連のシミュレーター

  天体(ガウシアン)→ 走査(自転・4 ビーム)→ FMLO 観測 + 雑音 → 反復 PCA → 3D キューブ → 評価と図
  同じ天体・受信機・雑音で従来の OTF(OFF 点あり)も観測し、できた地図と雑音を比べる

使い方:
    python run_multibeam_simulator.py --raster A                 # 行を RA に平行にする
    python run_multibeam_simulator.py --raster B                 # 行は Az-El に平行。2 × 2 に分けて重ねる
    python run_multibeam_simulator.py --raster both              # 両方を回して、表で比べる
    python run_multibeam_simulator.py --quick                    # 小さな地図で動作確認(2 分ほど。復元率は参考にしない)
    python run_multibeam_simulator.py --resume                   # 途中で切れた計算を続きから。終わった分は計算しない
    python run_multibeam_simulator.py --set source.sigma_arcsec=100 --set removal.n_components=5

設定は config/fmlo_simulator.yaml の 1 つだけ。出力は outdir/A、outdir/B、outdir/OTF(従来 OTF)と、まとめの summary.csv。
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fmlo_sim import conventional_otf, sky_motion
from fmlo_sim import simulator as sim_mod
from fmlo_sim import trajectory as traj_mod
from fmlo_sim.config import config_from_dict, parse_set_args, read_yaml
from fmlo_sim.provenance import collect_provenance
from fmlo_sim.units import freq_to_velocity

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config" / "fmlo_simulator.yaml"
LABEL = {"A": "A: rows parallel to RA", "B": "B: Az-El rows, overlapping tiles", "OTF": "Conventional OTF with OFF points"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def build_config(data, over):
    """設定を作る。開始時刻がなければ、観測のまん中で南中するようにする"""
    sm = {**(data.get("sky_motion") or {}), **{k[11:]: v for k, v in over.items() if k.startswith("sky_motion.")}}
    if sm.get("start_hour_angle_h") is None and sm.get("start_utc") is None:
        cfg = config_from_dict(data, {**over, "sky_motion.start_hour_angle_h": 0.0})
        half = traj_mod.make_trajectory(cfg).elapsed_s / 2
        over = {**over, "sky_motion.start_hour_angle_h": -half * sky_motion.SIDEREAL_DEG_S / 15.0}
    return config_from_dict(data, over)


def track_gaps(sim, n_query=60000):
    """地図の各点から最も近いビームの軌跡までの距離の 2 倍(= 線の間隔)。データのない場所を調べる"""
    tr, cont = sim.traj, traj_mod.contiguous_pairs(sim.traj.time_s, sim.traj.dt_s)
    pts = []
    for x, y in zip(sim.tracks.ra, sim.tracks.dec):
        p = np.column_stack([x, y])
        pts += [p, ((p[1:] + p[:-1]) / 2)[cont]]
    tree = cKDTree(np.concatenate(pts).astype(np.float32), balanced_tree=False, compact_nodes=False)
    half, hp = sim.cfg.scan.map_size_arcsec / 2, sim.cfg.telescope.beam_fwhm_arcsec
    q = np.random.default_rng(0).uniform(-half, half, (n_query, 2))
    gap = 2 * tree.query(q)[0]
    inner = np.hypot(*q.T) < 0.95 * half
    return {"max_gap_arcsec": float(gap[inner].max()), "covered_frac": float(np.mean(gap <= hp))}


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=10.5, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def plot_tracks(path, sim, name, gaps):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    tr, bt, geo = sim.traj, sim.tracks, sim.tracks.geometry
    cut = np.flatnonzero(~traj_mod.contiguous_pairs(tr.time_s, tr.dt_s)) + 1
    x, y = sky_motion.sky_to_azel_offset(bt.ra, bt.dec, geo.parallactic_deg)
    half, hp = sim.cfg.scan.map_size_arcsec / 2, sim.cfg.telescope.beam_fwhm_arcsec
    fig, axs = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)

    def draw(ax, u, v, sel=slice(None), **kw):
        for b in range(sim.n_beams):
            c = COLORS[b % len(COLORS)]
            ax.plot(np.insert(u[b], cut, np.nan), np.insert(v[b], cut, np.nan), color=c, label=f"beam {b + 1}", **kw)

    draw(axs[0], x / 60, y / 60, lw=0.25, rasterized=True)
    draw(axs[1], bt.ra / 60, bt.dec / 60, lw=0.25, rasterized=True)
    axs[1].add_patch(Rectangle((-half / 60, -half / 60), half / 30, half / 30, fill=False, ec=INK, ls="--", lw=1))
    c0, w = (0.8 * half, 0.8 * half), 60.0
    draw(axs[2], bt.ra, bt.dec, lw=1.4)
    k = int(np.argmin(np.hypot(bt.ra.mean(0) - c0[0], bt.dec.mean(0) - c0[1])))
    for b in range(sim.n_beams):
        axs[2].add_patch(Circle((bt.ra[b, k], bt.dec[b, k]), hp / 2, fc=COLORS[b % 4], ec=INK, lw=0.8, alpha=0.35, zorder=5))
    axs[2].set(xlim=(c0[0] + w, c0[0] - w), ylim=(c0[1] - w, c0[1] + w))
    axs[1].invert_xaxis()
    for ax in axs:
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.6)
    _style(axs[0], "Beam tracks in Az-El (relative to the map center)", r"$\Delta$Az cos El (arcmin)", r"$\Delta$El (arcmin)")
    _style(axs[1], "Same tracks in RA-Dec (dashed: map area)", r"$\Delta$RA (arcmin)", r"$\Delta$Dec (arcmin)")
    _style(axs[2], "Near the map corner (circles: beam size)", r"$\Delta$RA (arcsec)", r"$\Delta$Dec (arcsec)")
    axs[2].legend(fontsize=8, loc="upper right")
    sm = sim.cfg.sky_motion
    fig.suptitle(f"{LABEL.get(name, name)}    {tr.elapsed_s / 3600:.1f} h, assumed Dec {sm.source_dec_deg:+g} deg, "
                 f"El {geo.el_deg.min():.0f}-{geo.el_deg.max():.0f} deg, field rotation {np.ptp(geo.field_deg):.0f} deg; "
                 f"largest gap {gaps['max_gap_arcsec']:.1f}\", map area covered {100 * gaps['covered_frac']:.1f}%", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_observation(path, sim, res):
    """天体の中心に近い 1 区切りの時系列(ビーム 1):天体・観測・除去後と、反復の収束"""
    import matplotlib.pyplot as plt
    s = res.snapshot
    t = np.arange(s["time_s"].size) * sim.traj.dt_s
    n_ch = sim.grid.n_channels
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    med = np.median(s["observed"])
    pk = sim.cfg.source.peak_k
    for ax, (d, title, lo, hi) in zip(axs, (
            (s["signal"], "Sky signal seen through the FMLO", 0, pk),
            (s["observed"] - med, f"Observed: signal + noise ({med:.0f} K offset hidden)", -4 * pk, 4 * pk),
            (s["cleaned"], "After iterative PCA", -pk, pk))):
        im = ax.imshow(d, aspect="auto", origin="lower", extent=[0, n_ch, 0, t.size * sim.traj.dt_s], vmin=lo, vmax=hi,
                       cmap="viridis" if lo == 0 else "RdBu_r", interpolation="nearest")
        fig.colorbar(im, ax=ax, label="K")
        _style(ax, title, "Spectrometer channel", "Time (s, recorded)")
    rel = [(h["iteration"], h["rel_change"]) for h in res.iterations if h["rel_change"] is not None]
    if rel:
        axs[3].plot(*zip(*rel), color=COLORS[0], marker="o", lw=2)
        axs[3].set_yscale("log")
    axs[3].axhline(sim.cfg.removal.tol, color=MUTED, ls=":", lw=1.2)
    axs[3].grid(color=GRID, lw=0.6)
    _style(axs[3], "Change of the line model (dotted: stop)", "Iteration", "Relative change")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_results(path, sim, res, m, maps, name):
    import matplotlib.pyplot as plt
    mg, src = res.map_grid, sim.cfg.source
    p = mg.pixel_arcsec / 2
    ra, dec = mg.ra_arcsec, mg.dec_arcsec
    ext = [(ra[-1] + p) / 60, (ra[0] - p) / 60, (dec[0] - p) / 60, (dec[-1] + p) / 60]
    ref, rest = maps["mom0_reference"], maps["mom0_restored"]
    vmax = np.nanmax(maps["mom0_truth"])
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 9.6), constrained_layout=True)
    nmed = np.nanmedian(maps["noise_k"])
    for ax, (d, title, cmap, lo, hi, unit) in zip(axs.flat, (
            (maps["mom0_truth"], "Ground truth", "viridis", 0, vmax, "K km/s"),
            (rest, "Conventional OTF (ON - OFF)" if name == "OTF" else "Reconstructed (FMLO + iterative PCA)", "viridis", 0, vmax, "K km/s"),
            (rest - ref, "Reconstructed - reference", "RdBu_r", -0.1 * vmax, 0.1 * vmax, "K km/s"),
            (maps["noise_k"], "Noise per channel (T_rms)", "magma", 0, 2 * nmed, "K"))):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#9a9a9a")
        im = ax.imshow(np.asarray(d).T[:, ::-1], origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi)
        fig.colorbar(im, ax=ax, label=unit, shrink=0.85)
        _style(ax, title, r"$\Delta$RA (arcmin)", r"$\Delta$Dec (arcmin)")
    ax = axs[1, 1]
    vel = freq_to_velocity(res.freq_ghz, src.center_freq_ghz)
    i, j = np.argmin(np.abs(ra - src.center_ra_arcsec)), np.argmin(np.abs(dec - src.center_dec_arcsec))
    full = sim.full_coverage()
    ax.plot(vel[full], res.restored[i, j, full], color=COLORS[0], lw=1, label="Reconstructed")
    ax.plot(vel[full], res.reference[i, j, full], color=INK, lw=1.4, ls="--", label="Reference (noise-free)")
    ax.set_xlim(-4 * src.line_fwhm_kms, 4 * src.line_fwhm_kms)
    ax.legend(fontsize=8.5)
    ax.grid(color=GRID, lw=0.6)
    _style(ax, "Spectrum at the source center", "Velocity (km/s)", "T (K)")
    ax = axs[1, 2]
    b = maps["bright"]
    ax.plot(ref[b], rest[b], ".", ms=2, color=COLORS[0], alpha=0.35, rasterized=True)
    x = np.array([0, np.nanmax(ref)])
    ax.fill_between(x, 0.95 * x, 1.05 * x, color="#c9c8c2", alpha=0.6, lw=0, label="within 5%")
    ax.plot(x, x, color=INK, lw=1, ls="--", label="1:1")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(fontsize=8.5)
    _style(ax, f"Pixel by pixel: slope {m['scatter_slope']:.3f}", "Reference (K km/s)", "Reconstructed (K km/s)")
    rem = m["noise_removed_vs_thermal"]
    fig.suptitle(f"{LABEL.get(name, name)}    {m['observing_time_h']:.1f} h, {sim.n_beams} beams, Gaussian sigma {src.sigma_arcsec:g}\", "
                 f"peak {src.peak_k:g} K, {src.line_fwhm_kms:g} km/s{'' if name == 'OTF' else f', K = {sim.cfg.removal.n_components}'}\n"
                 f"line recovery {100 * m['line_recovery']:.1f}%, T_rms {1e3 * m['t_rms_k']:.0f} mK"
                 + ("" if rem is None else f" ({abs(100 * rem):.1f}% {'below' if rem >= 0 else 'above'} the on-source thermal noise)")
                 + f", pixels without data {100 * m['no_data_pixel_frac']:.1f}% (gray)", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(path, name, fmlo, otf, m, m_otf, cmp, bright):
    """FMLO と従来 OTF の比較(積分強度の地図・差・画素ごとの散布図・T_rms の分布・T_rms の比の内訳)"""
    import matplotlib.pyplot as plt
    ra, dec = fmlo["ra_arcsec"], fmlo["dec_arcsec"]
    p = (ra[1] - ra[0]) / 2
    ext = [(ra[-1] + p) / 60, (ra[0] - p) / 60, (dec[0] - p) / 60, (dec[-1] + p) / 60]
    f, o = fmlo["mom0_restored"], otf["mom0_restored"]
    vmax = float(np.nanmax(fmlo["mom0_truth"]))
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 9.6), constrained_layout=True)
    for ax, (d, title, cmap, lo, hi) in zip(axs[0], (
            (o, "Conventional OTF (ON - OFF)", "viridis", 0, vmax), (f, "FMLO + iterative PCA", "viridis", 0, vmax),
            (f - o, "FMLO - conventional OTF", "RdBu_r", -0.1 * vmax, 0.1 * vmax))):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#9a9a9a")
        im = ax.imshow(d.T[:, ::-1], origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi)
        fig.colorbar(im, ax=ax, label="K km/s", shrink=0.85)
        _style(ax, title, r"$\Delta$RA (arcmin)", r"$\Delta$Dec (arcmin)")
    ax = axs[1, 0]
    ax.plot(o[bright], f[bright], ".", ms=2, color=COLORS[0], alpha=0.35, rasterized=True)
    x = np.array([0, vmax])
    ax.fill_between(x, 0.95 * x, 1.05 * x, color="#c9c8c2", alpha=0.6, lw=0, label="within 5%")
    ax.plot(x, x, color=INK, lw=1, ls="--", label="1:1")
    ax.legend(fontsize=8.5)
    _style(ax, f"Slope {cmp['slope_vs_otf']:.3f}, offset {100 * cmp['offset_vs_otf_frac_of_peak']:+.1f}% of peak, line flux ratio {cmp['line_flux_vs_otf']:.3f}", "Conventional OTF (K km/s)", "FMLO (K km/s)")
    ax = axs[1, 1]
    nf, no = (1e3 * d["noise_k"][np.isfinite(d["noise_k"])] for d in (fmlo, otf))
    bins = np.linspace(0, 2 * max(np.median(nf), np.median(no)), 70)
    for d, lab, c in ((no, "Conventional OTF", COLORS[1]), (nf, "FMLO", COLORS[0])):
        ax.hist(d, bins, histtype="step", lw=2, color=c, label=f"{lab} (median {np.median(d):.0f} mK)")
    ax.set_ylim(0, 1.25 * ax.get_ylim()[1])
    ax.legend(fontsize=8.5, loc="upper right")
    _style(ax, "Noise of each pixel, as observed", "T_rms per channel (mK)", "Pixels")
    ax = axs[1, 2]
    if cmp["t_rms_ratio"] is not None:
        bars = [("(A) more on-source time", cmp["ratio_a_on_source_time"]), ("(B) same on-source time", cmp["ratio_b_same_on_source_time"]),
                ("A x B: same total time", cmp["ratio_same_total_time"])][::-1]
        ax.barh([b[0] for b in bars], [b[1] for b in bars], height=0.5, color=[COLORS[0], MUTED, MUTED])
        for i, (_, v) in enumerate(bars):
            ax.text(v / 2, i, f"{v:.2f}", va="center", ha="center", color="white", fontweight="bold")
        ax.axvline(1, color=INK, lw=1, ls="--")
        ax.set_xlim(0, max(1.25, 1.2 * max(v for _, v in bars)))
    _style(ax, "T_rms ratio, FMLO / OTF (below 1: lower noise)")
    for ax in axs[1]:
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"{LABEL.get(name, name)}  vs  conventional OTF    observing time {m['observing_time_h']:.2f} h vs {m_otf['observing_time_h']:.2f} h, "
                 f"on source {m['on_source_time_h']:.2f} h vs {m_otf['on_source_time_h']:.2f} h\n"
                 f"line recovery {100 * m['line_recovery']:.1f}% vs {100 * m_otf['line_recovery']:.1f}%, "
                 f"T_rms / on-source thermal noise {m['alpha']:.3f} vs {m_otf['alpha']:.3f}", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_html(outdir, sim, res):
    """ブラウザで動かせる 3D 表示。ファイルを軽くするため、画素とチャンネルを間引く"""
    from fmlo_sim import viz_simulator
    src, mg = sim.cfg.source, res.map_grid
    vel = freq_to_velocity(res.freq_ghz, src.center_freq_ghz)
    ch = np.flatnonzero((np.abs(vel) <= 1.5 * src.line_fwhm_kms) & sim.full_coverage())
    ch = ch[np.argsort(vel[ch])]
    amp, prof = sim.truth_map(), sim.profile

    def pick(n_side, n_chan):
        s = max(1, int(np.ceil(mg.ra_arcsec.size / n_side)))
        c = ch[::max(1, int(np.ceil(ch.size / n_chan)))]
        o = (mg.ra_arcsec.size // 2) % s                    # 中心の画素を残す
        return s, o, c, amp[o::s, o::s, None] * prof[None, None, c], res.restored[o::s, o::s][:, :, c]

    s, o, c, truth, rest = pick(121, 25)
    ra, dec = mg.ra_arcsec[o::s], mg.dec_arcsec[o::s]
    viz_simulator.write_channel_viewer(outdir / "channel_viewer.html", {
        "Ground truth": truth, "Reconstructed": rest, "Residual (reconstructed − truth)": rest - truth},
        ra, dec, vel[c], np.arange(c.size), "FMLO multibeam simulator: channel maps")
    s, o, c, truth, rest = pick(41, 25)
    viz_simulator.write_cube_3d(outdir / "cube_3d.html", {"Ground truth": truth, "Reconstructed": rest},
                                mg.ra_arcsec[o::s], mg.dec_arcsec[o::s], vel[c], np.arange(c.size),
                                title="FMLO multibeam simulator: 3D cube (isosurfaces at 10/30/60 % of the truth peak)")


def run_one(cfg, name, outdir, workers, make_plots=True, make_html=True, resume=False):
    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    done, ckpt = outdir / "done.json", outdir / "checkpoint.npz"
    if resume and done.exists() and json.loads(done.read_text(encoding="utf-8"))["fingerprint"] == sim_mod.fingerprint(cfg):
        print("  同じ条件の計算が終わっているので、その結果を使います", flush=True)
        return json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    done.unlink(missing_ok=True)
    sim = conventional_otf.OtfSimulator(cfg, workers=workers) if name == "OTF" \
        else sim_mod.Simulator(cfg, workers=workers, checkpoint=ckpt if resume else None)
    gaps = track_gaps(sim)
    if make_plots:                                            # 軌跡の図は、時間のかかる計算の前に出しておく
        plot_tracks(outdir / "fig1_tracks.png", sim, name, gaps)
    res = sim.run()
    m, maps = sim_mod.evaluate(sim, res)
    geo = sim.tracks.geometry
    m = {"raster": name, **gaps, **m}
    m["alpha"] = None if m["noise_removed_vs_thermal"] is None else 1.0 - m["noise_removed_vs_thermal"]
    if name == "OTF":
        m.update(n_nights=sim.n_nights, n_off_points=int(sim.off_start.size))
    if geo is not None:
        m["elevation_deg"] = [float(geo.el_deg.min()), float(geo.el_deg.max())]
        m["field_rotation_deg"] = float(np.ptp(geo.field_deg))
    before = sum(h["seconds"] for h in sim.resumed_history)      # 再開したときは、前回までの反復の時間も足す
    m["resumed_after_iteration"] = len(sim.resumed_history)
    m["runtime_min"] = round((time.time() - t0 + before) / 60, 1)
    (outdir / "metrics.json").write_text(json.dumps(
        {"metrics": m, "iterations": res.iterations, "config": cfg.to_dict()}, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8")
    line = maps["in_line"]
    np.savez_compressed(outdir / "cube.npz", ra_arcsec=res.map_grid.ra_arcsec, dec_arcsec=res.map_grid.dec_arcsec,
                        freq_ghz=res.freq_ghz[line], restored_k=res.restored[:, :, line], reference_k=res.reference[:, :, line],
                        truth_k=(sim.truth_map()[:, :, None] * sim.profile[line]).astype(np.float32),
                        **{k: np.asarray(v, dtype=np.float32) for k, v in maps.items() if np.ndim(v) == 2 and k != "bright"})
    if make_plots:
        if name != "OTF":
            plot_observation(outdir / "fig2_observation.png", sim, res)
        plot_results(outdir / "fig3_results.png", sim, res, m, maps, name)
    if make_html:
        write_html(outdir, sim, res)
    done.write_text(json.dumps({"fingerprint": sim_mod.fingerprint(cfg)}), encoding="utf-8")
    if resume:
        ckpt.unlink(missing_ok=True)                          # 結果がそろったので、途中経過は要らない
    return m


def compare_with_otf(name, outdir, m, m_otf, make_plots):
    """保存した地図どうしを比べる(計算が終わっていれば、地図を作り直さずに比べられる)"""
    keys = ["ra_arcsec", "dec_arcsec", "mom0_restored", "mom0_reference", "mom0_truth", "noise_k"]
    maps = []
    for n in (name, "OTF"):
        with np.load(outdir / n / "cube.npz") as d:
            maps.append({k: d[k] for k in keys})
    cmp, extra = conventional_otf.compare(*maps, m, m_otf)
    (outdir / name / "comparison_with_otf.json").write_text(json.dumps(cmp, ensure_ascii=False, indent=1), encoding="utf-8")
    if make_plots:
        plot_comparison(outdir / name / "fig4_vs_conventional_otf.png", name, *maps, m, m_otf, cmp, extra["bright"])
    return {**m, **cmp}


SUMMARY = [("observing_time_h", "観測時間 [h]", 2), ("on_source_time_h", "天体を見た時間 [h]", 2),
           ("max_gap_arcsec", "最大の隙間 [arcsec]", 1), ("covered_frac", "埋まる面積の割合", 3),
           ("line_recovery", "輝線の復元率", 3), ("scatter_slope", "散布図の傾き", 3), ("within_5_percent", "傾きのずれが 5 % 以内", None),
           ("t_rms_k", "T_rms [K]", 4), ("noise_removed_vs_thermal", "雑音の除去率(熱雑音だけの理論値に対して)", 3),
           ("alpha", "T_rms ÷ 天体を見た時間の熱雑音(α)", 3),
           ("slope_vs_otf", "従来 OTF に対する散布図の傾き", 3), ("slope_vs_otf_within_5_percent", "  傾きのずれが 5 % 以内", None),
           ("offset_vs_otf_frac_of_peak", "  切片(ピークに対する割合)", 3), ("line_flux_vs_otf", "  輝線の量の比(FMLO ÷ 従来 OTF)", 3),
           ("t_rms_ratio", "T_rms の比(FMLO ÷ 従来 OTF、観測したまま)", 3),
           ("ratio_a_on_source_time", "  (A) 天体を見る時間の増加による比", 3),
           ("ratio_b_same_on_source_time", "  (B) 天体を見る時間をそろえた比(OFF の引き算の雑音の回避)", 3),
           ("ratio_same_total_time", "  A × B:総観測時間をそろえた比", 3),
           ("no_data_pixel_frac", "データのない画素の割合", 4), ("n_iter", "反復の回数", 0), ("converged", "収束したか", None),
           ("runtime_min", "計算時間 [分]", 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--outdir", type=Path, default=HERE / "outputs" / "fmlo_simulator")
    ap.add_argument("--raster", choices=["A", "B", "both"], default="both", help="行の向き(設定の raster_modes)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="設定の上書き。複数指定可")
    ap.add_argument("--quick", action="store_true", help="小さな地図で動作確認")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="並列に使うスレッドの数")
    ap.add_argument("--resume", action="store_true", help="反復ごとに途中経過を保存し、続きから再開する")
    ap.add_argument("--no-otf", action="store_true", help="従来 OTF との比較をしない")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    data = read_yaml(a.config)
    modes, quick = data.pop("raster_modes"), data.pop("quick")
    common = {**(quick if a.quick else {}), **parse_set_args(a.set)}
    names = ["A", "B"] if a.raster == "both" else [a.raster]
    cfgs = {n: build_config(data, {**modes[n], **common}) for n in names}      # 先に全部の設定を確かめる
    a.outdir.mkdir(parents=True, exist_ok=True)
    rows, m_otf = [], None
    if not a.no_otf:                                          # 反復がなくて短いので、先に計算する
        print("[OTF] 比べる相手:従来の OTF(LO を固定し、OFF 点を引く。行は RA に平行)", flush=True)
        cfg = build_config(data, {**modes["A"], **common})    # 行の向きによらない 1 つの観測を、A・B の両方と比べる
        m_otf = run_one(cfg, "OTF", a.outdir / "OTF", a.workers, not a.no_plots, False, a.resume)
    for n, cfg in cfgs.items():
        print(f"[{n}] 行の向き {'RA に平行' if cfg.trajectory.frame == 'radec' else 'Az-El に平行'}、"
              f"区画 {cfg.trajectory.tiles_per_side} × {cfg.trajectory.tiles_per_side}", flush=True)
        m = run_one(cfg, n, a.outdir / n, a.workers, not a.no_plots, not a.no_html, a.resume)
        rows.append(m if m_otf is None else compare_with_otf(n, a.outdir, m, m_otf, not a.no_plots))
        cols = rows + ([m_otf] if m_otf else [])
        with open(a.outdir / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["項目"] + ["従来 OTF" if r["raster"] == "OTF" else r["raster"] for r in cols])
            for key, label, nd in SUMMARY:
                v = [None if r["raster"] == "OTF" and key in ("noise_removed_vs_thermal", "n_iter", "converged") else r.get(key) for r in cols]
                if any(x is not None for x in v):
                    w.writerow([label] + ["-" if x is None else x if nd is None else round(x, nd) for x in v])
    print((a.outdir / "summary.csv").read_text(encoding="utf-8-sig"))
    (a.outdir / "provenance.json").write_text(json.dumps(
        collect_provenance(None, sys.argv, str(a.config)), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"出力先: {a.outdir}")


if __name__ == "__main__":
    main()
