"""段階 2-C:1 度四方の Az-El ラスターを、Az-El と RA-Dec の両方で 4 ビーム分描く

  python run_step2c_azel_raster.py --targets orion_kl --row-spacing 13.6
雑音や天体は計算しない(軌跡だけ)。出力:
  fig_azel_raster_<天体>_step<行間隔>.png と、同じ名前の .json(条件と、線の間隔の確認)
線の間隔:望遠鏡をずらす幅ではなく、4 ビーム分を合わせた隣の線との間隔。RA-Dec では自転で行が少しずつ傾くので、
領域内の各点から最も近い線までの距離の 2 倍で測る(平行な線なら、線の間隔の最大値に等しい)。
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from fmlo_sim import sky_motion as sm_mod, trajectory as traj_mod  # noqa: E402
from fmlo_sim.config import config_from_dict, read_yaml  # noqa: E402

ROOT = Path(__file__).resolve().parent
EDGE = 100.0        # 線の間隔は、領域の端からこの幅 [arcsec] だけ内側の円で測る(端の切れ目を数えないため)
JST = timezone(timedelta(hours=9))
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def transit_utc(date_jst, ra_deg, lon_deg):
    """指定した日(日本時間)に南中する時刻"""
    t0 = datetime.fromisoformat(date_jst).replace(tzinfo=JST).astimezone(timezone.utc)
    h = (sm_mod.gmst_deg(t0) + lon_deg - ra_deg) % 360.0
    return t0 + timedelta(seconds=(360.0 - h) % 360.0 / sm_mod.SIDEREAL_DEG_S)


def build(study, base, tg, row_spacing, frame="azel"):
    common = {**study["common"], "trajectory.frame": frame}
    if row_spacing is not None:
        common["trajectory.row_spacing_arcsec"] = row_spacing
    over = {**common, "sky_motion.source_ra_deg": tg["ra_deg"], "sky_motion.source_dec_deg": tg["dec_deg"],
            "sky_motion.start_hour_angle_h": 0.0}
    cfg = config_from_dict(base, over)
    sc, tr = cfg.scan, cfg.trajectory
    elapsed = traj_mod.raster(["x"], sc.map_size_arcsec, sc.scan_speed_arcsec_s, cfg.modulation.dt_s, 1.0,
                              tr.turnaround_s, row_spacing=tr.row_spacing_arcsec).elapsed_s
    start = transit_utc(tg["date_jst"], tg["ra_deg"], cfg.sky_motion.site_lon_deg) - timedelta(seconds=elapsed / 2)
    over["sky_motion.start_hour_angle_h"] = None
    over["sky_motion.start_utc"] = start.replace(microsecond=0).isoformat()
    cfg = config_from_dict(base, over)
    traj = traj_mod.make_trajectory(cfg)
    return cfg, traj, sm_mod.beam_tracks(traj, cfg)


def exact_position_error(cfg, traj, tracks):
    """球面で厳密に計算したビームの RA-Dec と、シミュレーターの位置の差の最大 [arcsec]"""
    sm, geo, i = cfg.sky_motion, tracks.geometry, np.arange(0, traj.n_time, 97)
    az0, el0, off = geo.az_deg[i], geo.el_deg[i], cfg.multibeam.offsets
    x, y = sm_mod.sky_to_azel_offset(traj.ra_arcsec, traj.dec_arcsec, geo.parallactic_deg)
    az_b, el_b = sm_mod.tangent_to_sphere(x[i], y[i], az0, el0)              # 望遠鏡が向く方向
    err = []
    for b in range(cfg.multibeam.n_beams):
        az, el = sm_mod.tangent_to_sphere(-off[b, 0], off[b, 1], az_b, el_b)  # その方向から見たビーム
        a, e, p = np.deg2rad(az), np.deg2rad(el), np.deg2rad(sm.site_lat_deg)
        dec = np.arcsin(np.sin(e) * np.sin(p) + np.cos(e) * np.cos(p) * np.cos(a))
        ha = np.arctan2(-np.cos(e) * np.sin(a), np.sin(e) * np.cos(p) - np.cos(e) * np.sin(p) * np.cos(a))
        dra = (geo.hour_angle_deg[i] - np.rad2deg(ha) + 180.0) % 360.0 - 180.0
        xr, yr = sm_mod.sphere_to_tangent(dra, np.rad2deg(dec), 0.0, sm.source_dec_deg)
        err.append(np.hypot(xr - tracks.ra[b, i], yr - tracks.dec[b, i]))
    return float(np.max(err))


def line_gaps(x, y, traj, radius, hpbw, n_query=60000, sub=4):
    """領域(半径 radius の円)の各点から最も近い線までの距離の 2 倍の分布"""
    cont = traj_mod.contiguous_pairs(traj.time_s, traj.dt_s)
    f = np.arange(sub)[:, None] / sub
    pts = []
    for xb, yb in zip(x, y):                 # サンプルの間を直線で埋める(線の間隔だけを見るため)
        x0, y0, dx, dy = xb[:-1][cont], yb[:-1][cont], np.diff(xb)[cont], np.diff(yb)[cont]
        pts.append(np.column_stack([(x0 + f * dx).ravel(), (y0 + f * dy).ravel()]).astype(np.float32))
    tree = cKDTree(np.concatenate(pts), balanced_tree=False, compact_nodes=False)
    rng = np.random.default_rng(0)
    r, th = radius * np.sqrt(rng.random(n_query)), 2 * np.pi * rng.random(n_query)
    q = np.column_stack([r * np.cos(th), r * np.sin(th)])
    gap = 2 * tree.query(q)[0]
    k = int(np.argmax(gap))
    half = 1800.0
    sq = rng.uniform(-half, half, (n_query // 2, 2))
    return {"median": float(np.median(gap)), "p99": float(np.percentile(gap, 99)), "max": float(gap.max()),
            "frac_gap_over_half_hpbw": float(np.mean(gap > hpbw / 2)), "frac_gap_over_hpbw": float(np.mean(gap > hpbw)),
            "square_covered_frac": float(np.mean(tree.query(sq)[0] <= hpbw / 2))}, q[k]


def break_rows(a, traj):
    """行の間に NaN を入れて、折り返しの線を描かないようにする"""
    cut = np.flatnonzero(~traj_mod.contiguous_pairs(traj.time_s, traj.dt_s)) + 1
    return np.insert(np.asarray(a, float), cut, np.nan, axis=-1)


def figure(path, tg, cfg, traj, tracks, info):
    geo, sm, hp = tracks.geometry, cfg.sky_motion, cfg.telescope.beam_fwhm_arcsec
    x, y = sm_mod.sky_to_azel_offset(tracks.ra, tracks.dec, geo.parallactic_deg)
    az, el = sm_mod.tangent_to_sphere(x, y, geo.az_deg, geo.el_deg)
    names = info["beam_names"]
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 12.4))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.835, bottom=0.05, wspace=0.24, hspace=0.24)
    full = [(axs[0, 0], az, el), (axs[0, 1], x / 60, y / 60), (axs[0, 2], tracks.ra / 60, tracks.dec / 60)]
    for ax, u, v in full:
        for b in range(4):
            ax.plot(break_rows(u[b], traj), break_rows(v[b], traj), color=COLORS[b], lw=0.25, alpha=0.8, rasterized=True)
    axs[0, 0].set(title="(a) Az-El, absolute (4 beams overlap at this scale)", xlabel="Az (deg)", ylabel="El (deg)")
    axs[0, 1].set(title="(b) Az-El, relative to the tracked center", xlabel="$\\Delta$Az cos El (arcmin)",
                  ylabel="$\\Delta$El (arcmin)")
    axs[0, 2].set(title="(c) RA-Dec, same tracks", xlabel="$\\Delta$RA cos Dec (arcmin)", ylabel="$\\Delta$Dec (arcmin)")
    for ax in axs[0, 1:]:
        ax.add_patch(Rectangle((-30, -30), 60, 60, fill=False, ec=INK, lw=1.0, ls="--"))
        ax.set(xlim=(-44, 44), ylim=(-44, 44))
    axs[0, 2].add_patch(Circle((0, 0), 30 - EDGE / 60, fill=False, ec=INK, lw=1.0, ls=":"))

    w = 60.0
    wx, wy = info["worst_point"]
    zooms = [(axs[1, 0], x, y, (0, 0), "(d) Az-El, center (120\" wide)"),
             (axs[1, 1], tracks.ra, tracks.dec, (0, 0), "(e) RA-Dec, center (120\" wide)"),
             (axs[1, 2], tracks.ra, tracks.dec, (wx, wy), "(f) RA-Dec, widest gap (120\" wide)")]
    for ax, u, v, c, title in zooms:
        near = (np.abs(u - c[0]) < 2 * w) & (np.abs(v - c[1]) < 2 * w)
        for b in range(4):
            uu, vv = np.where(near[b], u[b], np.nan), np.where(near[b], v[b], np.nan)
            ax.plot(break_rows(uu, traj), break_rows(vv, traj), color=COLORS[b], lw=1.4, marker="o", ms=2.6,
                    label=names[b])
        # 中心に最も近い時刻の 4 ビームの大きさ
        k = int(np.argmin(np.hypot(u.mean(0) - c[0], v.mean(0) - c[1])))
        for b in range(4):
            ax.add_patch(Circle((u[b, k], v[b, k]), hp / 2, fc=COLORS[b], ec=INK, lw=0.8, alpha=0.35, zorder=5))
        ax.set(xlim=(c[0] - w, c[0] + w), ylim=(c[1] - w, c[1] + w), title=title)
    axs[1, 0].set(xlabel="$\\Delta$Az cos El (arcsec)", ylabel="$\\Delta$El (arcsec)")
    for ax in axs[1, 1:]:
        ax.set(xlabel="$\\Delta$RA cos Dec (arcsec)", ylabel="$\\Delta$Dec (arcsec)")
    axs[0, 0].legend(*axs[1, 0].get_legend_handles_labels(), title="Beam (circle in d-f = HPBW)", fontsize=8.5,
                     title_fontsize=8.5, loc="lower center")
    for ax in (axs[0, 2], axs[1, 1], axs[1, 2]):
        ax.invert_xaxis()                     # 東(RA が増える向き)を左に
    for ax in axs.flat:
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.title.set_fontsize(10.5)
    for ax in axs.flat[1:]:
        ax.set_aspect("equal")
    fig.text(0.06, 0.975, f"1 deg x 1 deg Az-El raster, 4 beams: {tg['label']}", fontsize=15, weight="bold", va="top")
    fig.text(0.06, 0.945, info["text"], fontsize=9.6, va="top", linespacing=1.5, color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "config" / "step2c_grasp_4beam.yaml")
    p.add_argument("--targets", nargs="+", default=None)
    p.add_argument("--row-spacing", type=float, default=None, help="望遠鏡をずらす幅 [arcsec](省略時は設定の値)")
    p.add_argument("--frame", choices=["azel", "radec"], default="azel",
                   help="行の向き。radec は比較用(受信機は回さず、行を RA に平行にする)。図は描かない")
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "step2c_azel_raster")
    a = p.parse_args()
    study = read_yaml(a.config)
    base = read_yaml(a.config.resolve().parent / study["base"])
    base.pop("sweep", None)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.targets or study["targets"]:
        tg = study["targets"][name]
        cfg, traj, tracks = build(study, base, tg, a.row_spacing, a.frame)
        geo, sm, sc, tr = tracks.geometry, cfg.sky_motion, cfg.scan, cfg.trajectory
        hp, off, step = cfg.telescope.beam_fwhm_arcsec, cfg.multibeam.offsets, tr.row_spacing_arcsec
        phase = np.sort(off[:, 1] % step)
        gap_azel = float(np.diff(np.r_[phase, phase[0] + step]).max())
        gaps, worst = line_gaps(tracks.ra, tracks.dec, traj, sc.map_size_arcsec / 2 - EDGE, hp)
        n_rows = int(np.sum(~traj_mod.contiguous_pairs(traj.time_s, traj.dt_s))) + 1
        start = sm_mod.parse_utc(sm.start_utc)
        end = start + timedelta(seconds=traj.elapsed_s)
        f = study["provenance"]["frequency_ghz"]
        fmt = "%Y-%m-%d %H:%M:%S"
        cond = {
            "target": tg["label"], "raster_frame": a.frame, "ra_deg_j2000": tg["ra_deg"], "dec_deg_j2000": tg["dec_deg"],
            "start_jst": start.astimezone(JST).strftime(fmt), "end_jst": end.astimezone(JST).strftime(fmt),
            "start_utc": start.strftime(fmt), "elapsed_h": traj.elapsed_s / 3600, "recorded_h": traj.recorded_s / 3600,
            "scan_speed_arcsec_s": sc.scan_speed_arcsec_s, "sample_arcsec": sc.scan_speed_arcsec_s * traj.dt_s,
            "row_step_arcsec": step, "n_rows": n_rows, "turnaround_s": tr.turnaround_s, "hpbw_arcsec": hp,
            "offsets_azel_arcsec": (off * [-1, 1]).tolist(), "grasp_frequency_ghz": f,
            "el_range_deg": [float(geo.el_deg.min()), float(geo.el_deg.max())],
            "field_rotation_deg": float(np.ptp(geo.field_deg)), "max_line_gap_azel_arcsec": gap_azel,
            "line_gap_radec_arcsec": gaps, "position_check_max_arcsec": exact_position_error(cfg, traj, tracks)}
        print(json.dumps(cond, ensure_ascii=False))
        stem = f"{a.frame}_raster_{name}_step{step:g}"
        (a.out / f"{stem}.json").write_text(json.dumps(cond, ensure_ascii=False, indent=1), encoding="utf-8")
        if a.no_figure or a.frame != "azel":
            continue
        ra_h = tg["ra_deg"] / 15
        text = (
            f"Date/time: {cond['start_jst']} to {cond['end_jst']} JST (start {cond['start_utc']} UTC), centered on transit; "
            f"assumed date     Center: RA {ra_h:.4f} h ({tg['ra_deg']:.4f} deg), Dec {tg['dec_deg']:+.4f} deg (J2000, no precession)\n"
            f"Scan: along Az, speed {sc.scan_speed_arcsec_s:g}\"/s, sampling {cond['sample_arcsec']:g}\" (0.1 s), "
            f"telescope row step {step:g}\" x {n_rows} rows, turnaround {tr.turnaround_s:g} s, elapsed {cond['elapsed_h']:.2f} h     "
            f"El {geo.el_deg.min():.1f}-{geo.el_deg.max():.1f} deg, field rotation {cond['field_rotation_deg']:.1f} deg\n"
            f"Beams: GRASP layout, HPBW {hp:g}\", adjacent spacing 23.16\", GRASP frequency "
            f"{'NOT CONFIRMED' if f is None else f'{f:g} GHz'}, +$\\Delta$Az assumed toward increasing Az, receiver not rotated\n"
            f"Gap between neighbouring beam tracks: max {gap_azel:.1f}\" in Az-El;  RA-Dec (dotted circle): median {gaps['median']:.1f}\", "
            f"99% {gaps['p99']:.1f}\", max {gaps['max']:.1f}\";  gap > HPBW in {100 * gaps['frac_gap_over_hpbw']:.1f}% of the area\n"
            f"Covered fraction of the 1 deg x 1 deg RA-Dec square (dashed): {100 * gaps['square_covered_frac']:.0f}%")
        figure(a.out / f"fig_{stem}.png", tg, cfg, traj, tracks,
               {"beam_names": study["provenance"]["beam_names"], "worst_point": worst, "text": text})


if __name__ == "__main__":
    main()
