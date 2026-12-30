"""段階 2-C:地球の自転で動く天体を、マルチビーム + FMLO + OTF で正しく復元できるかを調べる

  position : 雑音も雑音除去もなしで、位置の誤差だけの影響を見る(全条件。軽い)
  full     : 大気・熱雑音・装置雑音と反復 PCA も入れて最後まで回す(config の full.cases)

使い方:
    python run_step2c_sky_motion.py                              # outputs/step2c_sky_motion/ に両方
    python run_step2c_sky_motion.py --study position
    python run_step2c_sky_motion.py --study full --targets dec_p47 --sigmas 5
    python run_step2c_sky_motion.py --set sky_motion.start_utc=2026-12-22T13:00:00+09:00 \\
        --set sky_motion.start_hour_angle_h=null                 # 時刻で指定

出力:position_metrics.csv / full_metrics.csv、fig_geometry.png(天体と視野の動き)、
     fig_position_error.png(位置の誤差の影響)、fig_full.png(最後まで回した結果)、条件ごとのフォルダ(full だけ)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from fmlo_sim import cube as cube_mod
from fmlo_sim import evaluation, mapping, multibeam, pipeline, sky_motion
from fmlo_sim import trajectory as traj_mod
from fmlo_sim.config import config_from_dict, parse_set_args, read_yaml
from fmlo_sim.provenance import collect_provenance
from run_fig6 import _get_git_info
from run_step2c_multibeam import disk_mask, position_metrics, run_one

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config" / "step2c_sky_motion.yaml"


def load_study(path):
    """study の YAML と、base の設定(sweep を除く)を読む"""
    study = read_yaml(path)
    base = read_yaml(Path(path).resolve().parent / study["base"])
    base.pop("sweep", None)
    return study, base


def case_overrides(study, target, case):
    """受信機の回し方(receivers)か位置の誤差(errors。受信機は望遠鏡に固定)の上書き"""
    over = {**study["common"], **study["targets"][target]}
    if case in study["receivers"]:
        return {**over, **study["receivers"][case]}
    return {**over, **study["receivers"]["telescope_fixed"], **study["errors"][case]}


def sky_moment0(cfg):
    """正解キューブ(ビーム畳み込み後)の積分強度の画像 (n_ra, n_dec) と、その座標軸"""
    sky, src = pipeline.make_internal_sky_cube(cfg), cfg.source
    line, _ = evaluation.line_masks(sky.freq_ghz, src.center_freq_ghz, src.line_fwhm_kms,
                                    cfg.evaluation.line_free_n_fwhm)
    dnu = float(abs(sky.freq_ghz[1] - sky.freq_ghz[0]))
    return evaluation.moment0_map(sky.data, line, dnu, src.center_freq_ghz), sky.ra_arcsec, sky.dec_arcsec


def run_position_only(cfg, sky_image):
    """位置の誤差だけの影響(雑音も除去もなし)。run_one を雑音なし・主成分 0 で回したのと同じ値になる

    雑音がなければ、輝線の全チャンネルを毎時刻観測できているかぎり、復調とグリッディングは積分強度の
    2 次元の画像をグリッディングするのと同じなので、画像 1 枚だけで計算する(1 条件 1 秒ほど)。
    """
    traj = traj_mod.make_trajectory(cfg)
    k = sky_motion.beam_tracks(traj, cfg)
    grid = multibeam.make_map_grid(cfg, *k.all_ra_dec())
    image, ra_ax, dec_ax = sky_image
    multibeam.check_inside_sky(argparse.Namespace(ra_arcsec=ra_ax, dec_arcsec=dec_ax), k.ra, k.dec)
    signal = cube_mod.sample_spectra(image[..., None], ra_ax, dec_ax, k.ra.ravel(), k.dec.ravel())[:, 0]
    mp = cfg.mapping

    def gridded(ra, dec):
        w = mapping.gridding_matrix(grid, ra.ravel(), dec.ravel(), mp.kernel_fwhm_arcsec, mp.kernel_support_fwhm)
        den = np.asarray(w.sum(axis=1)).ravel()
        return np.divide(w @ signal, den, out=np.full(den.size, np.nan), where=den > 0).reshape(grid.shape)

    ref = gridded(k.ra, k.dec)
    mom = gridded(k.ra_assumed, k.dec_assumed) if k.has_position_error else ref
    return {"sky_motion": sky_motion.summary(traj, k, cfg),
            "position_only": position_metrics(mom, ref, disk_mask(grid, cfg), grid)}


def shift_size(d):
    return None if d is None or d["shift_arcsec"] is None else float(np.hypot(*d["shift_arcsec"]))


def make_row(target, case, sigma, m):
    s, p, r = m["sky_motion"], m["position_only"], m.get("restored_shape")
    row = {"target": target, "case": case, "sigma": float(sigma),
            "el_start_deg": s["el_deg"][0], "el_end_deg": s["el_deg"][1],
            "field_rotation_deg": s["field_rotation_deg"],
            "receiver_rotation_deg": s["receiver_rotation_deg"],
            "position_error_rms_arcsec": s["position_error_rms_arcsec"],
            "position_error_max_arcsec": s["position_error_max_arcsec"],
            "position_only_peak_ratio": p["peak_ratio"], "position_only_flux_ratio": p["flux_ratio"],
            "position_only_shift_arcsec": shift_size(p), "position_only_shape_error": p["shape_error"],
            "az_rate_max_arcsec_s": s["az_rate_max_arcsec_s"], "el_rate_max_arcsec_s": s["el_rate_max_arcsec_s"]}
    if r is not None:
        row.update({
            "flux_recovery": m["flux_recovery_vs_reference"], "mom0_peak_ratio": m["mom0_peak_ratio"],
            "restored_shift_arcsec": shift_size(r), "restored_shape_error": r["shape_error"],
            "noise_map_mean_k": m["noise_map_mean_k"], "runtime_s": m["runtime_s"]})
    return row


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_geometry(path, study, base, common, targets):
    """仰角・視野の回転と、望遠鏡に固定した受信機の 4 ビームの向きの変化"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2 + len(targets), figsize=(4.6 * (2 + len(targets)), 4.2), constrained_layout=True)
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
    for i, tg in enumerate(targets):
        cfg = config_from_dict(base, {**case_overrides(study, tg, "telescope_fixed"), **common})
        traj = traj_mod.make_trajectory(cfg)
        tr = sky_motion.beam_tracks(traj, cfg)
        t, g = traj.time_s / 60, tr.geometry
        axes[0].plot(t, g.el_deg, color=colors[i], lw=2, label=tg)
        axes[1].plot(t, g.field_deg - g.field_deg[0], color=colors[i], lw=2, label=tg)
        ax = axes[2 + i]
        off = cfg.multibeam.offsets
        for k, (j, lab) in enumerate([(0, "start"), (t.size // 2, "middle"), (t.size - 1, "end")]):
            x, y = traj_mod.place_beams(np.zeros(1), np.zeros(1), off, tr.theta_deg[[j]])
            ax.scatter(x[:, 0], y[:, 0], s=70, color=["#86b6ef", "#2a78d6", "#0d366b"][k], label=lab, zorder=3)
        x, y = traj_mod.place_beams(np.zeros(t.size), np.zeros(t.size), off, tr.theta_deg)
        ax.plot(x.T, y.T, color="0.75", lw=1, zorder=1)
        ax.set(title=f"{tg}: beam offsets on the sky\n(receiver fixed to the telescope)", aspect="equal",
               xlabel="Relative RA (arcsec)", ylabel="Relative Dec (arcsec)", xlim=(50, -50), ylim=(-50, 50))
        ax.legend(fontsize=8, loc="center")
    axes[0].set(title="Elevation during the scan", xlabel="Time (min)", ylabel="Elevation (deg)")
    axes[1].set(title="Field rotation since the start", xlabel="Time (min)", ylabel="Angle, RA to Dec (deg)")
    for ax in axes:
        ax.grid(color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_bars(path, rows, panels, title):
    """条件(縦)× 天体の位置(色)の横棒。panels = [(キー, 見出し, 基準線)]。σ ごとに 1 段"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = list(dict.fromkeys(r["case"] for r in rows))
    targets = list(dict.fromkeys(r["target"] for r in rows))
    sigmas = list(dict.fromkeys(r["sigma"] for r in rows))
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
    h = 0.76 / len(targets)
    fig, axes = plt.subplots(len(sigmas), len(panels), squeeze=False, constrained_layout=True,
                             figsize=(4.6 * len(panels), (0.4 * len(cases) + 1.4) * len(sigmas)))
    for i, s in enumerate(sigmas):
        for j, (key, name, ref) in enumerate(panels):
            ax = axes[i, j]
            for k, tg in enumerate(targets):
                v = [next((r[key] for r in rows if (r["case"], r["target"], r["sigma"]) == (c, tg, s)), None)
                     for c in cases]
                v = [np.nan if x is None else x for x in v]
                y = np.arange(len(cases)) + (k - (len(targets) - 1) / 2) * h
                ax.barh(y, v, h * 0.92, color=colors[k], label=tg)
                for yy, x in zip(y, v):
                    if np.isfinite(x):
                        ax.annotate(f"{x:.2f}", (x, yy), xytext=(3, 0), textcoords="offset points", va="center",
                                    fontsize=7, color="0.25")
            if ref is not None:
                ax.axvline(ref, color="0.4", lw=0.8, ls="--")
            ax.set_yticks(range(len(cases)), cases if j == 0 else [""] * len(cases), fontsize=8)
            ax.invert_yaxis()
            ax.margins(x=0.15)
            ax.set_title(f"{name}  (σ = {s:g}\")", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--outdir", default=str(HERE / "outputs" / "step2c_sky_motion"))
    ap.add_argument("--study", choices=["position", "full", "both"], default="both")
    ap.add_argument("--targets", nargs="*")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--sigmas", nargs="*", type=float)
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="全条件に共通の上書き。複数指定可")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    study, base = load_study(args.config)
    common = parse_set_args(args.set)
    targets = args.targets or list(study["targets"])
    if not args.no_plots:
        plot_geometry(outdir / "fig_geometry.png", study, base, common, targets)
    for kind in (["position", "full"] if args.study == "both" else [args.study]):
        full = kind == "full"
        block = study["full" if full else "position_only"]
        cases = args.cases or (block["cases"] if full else [*study["receivers"], *study["errors"]])
        rows = []
        for sigma in args.sigmas or block["sigmas"]:
            image = None
            for tg in targets:
                for case in cases:
                    over = {**case_overrides(study, tg, case), "source.sigma_arcsec": float(sigma),
                            **common}
                    cfg = config_from_dict(base, over)
                    name = f"{tg}__{case}__s{sigma:g}"
                    if full:
                        m, _ = run_one(cfg, outdir / name, make_plots=not args.no_plots, log=lambda *a: None)
                    else:
                        image = image or sky_moment0(cfg)      # 天体の画像は σ だけで決まる
                        m = run_position_only(cfg, image)
                    row = make_row(tg, case, sigma, m)
                    rows.append(row)
                    key = "mom0_peak_ratio" if full else "position_only_peak_ratio"
                    shift = row["restored_shift_arcsec" if full else "position_only_shift_arcsec"]
                    print(f"  [{kind}] {name}: 位置の誤差 rms {row['position_error_rms_arcsec']:.2f}\"  "
                          f"ピーク {row[key]:.3f}  ずれ {'-' if shift is None else format(shift, '.2f')}\"  "
                          + (f"フラックス {row['flux_recovery']:.3f}  ({row['runtime_s']:.0f} s)" if full else ""),
                          flush=True)
                    write_csv(outdir / f"{kind}_metrics.csv", rows)
        with open(outdir / f"{kind}_summary.json", "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "study": study, "set": common,
                       "provenance": collect_provenance(_get_git_info(), sys.argv, args.config)},
                      f, indent=2, ensure_ascii=False, default=float)
        if not args.no_plots:
            if full:
                plot_bars(outdir / "fig_full.png", rows,
                          [("flux_recovery", "Flux recovery", 1.0), ("mom0_peak_ratio", "Peak ratio", 1.0),
                           ("restored_shift_arcsec", "Source position shift (arcsec)", None)],
                          "Full FMLO multibeam simulation with Earth rotation (noise + iterative PCA)")
            else:
                plot_bars(outdir / "fig_position_error.png", rows,
                          [("position_error_rms_arcsec", "Beam position error, rms (arcsec)", None),
                           ("position_only_peak_ratio", "Peak ratio", 1.0),
                           ("position_only_shift_arcsec", "Source position shift (arcsec)", None)],
                          "Effect of position errors only (no noise, no removal)")
    print(f"出力先: {outdir}")


if __name__ == "__main__":
    main()
