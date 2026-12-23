"""段階 2-C:回転するマルチビーム受信機のスキャンパターンを、軌跡だけで比べる(雑音のシミュレーションなし)

config の sweep に書いた パターン × ビーム配列 × 回転 の全組み合わせについて、
fmlo_sim.coverage.evaluate の評価値(均一さ・感度・ビームの均等さ・走査方向・変調の均等さ・効率・運動)を
出す。観測時間は trajectory.total_time_s にそろえる。

  - 1 ビームの配列は回転の影響を受けないので、回転は最初の 1 通りだけ評価する
  - per_pass の回転は、パスが 1 つのパターン(basket weave 以外)では fixed と同じなので省く

使い方:
    python run_step2c_coverage.py                                  # outputs/step2c_coverage/
    python run_step2c_coverage.py --patterns basket_weave lissajous
    python run_step2c_coverage.py --set trajectory.total_time_s=1222

出力:coverage_metrics.csv / coverage_summary.json、図 c01〜c04
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from fmlo_sim import coverage, viz_coverage
from fmlo_sim.config import config_from_dict, multibeam_n_beams, parse_set_args, read_yaml
from fmlo_sim.provenance import collect_provenance
from run_fig6 import _get_git_info

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config" / "step2c_multibeam.yaml"
REGIONS = ("disk", "square")


def conditions(sweep, patterns=None, data=None):
    """(パターン名, 配列名, 回転名, 上書きの辞書) の列。data(YAML の辞書)はビーム数を求めるのに使う"""
    pats = sweep["patterns"]
    for p in patterns or list(pats):
        if p not in pats:
            raise SystemExit(f"sweep.patterns に {p} がありません: {list(pats)}")
    out = []
    for p in patterns or list(pats):
        for a, a_over in sweep["arrays"].items():
            n_beams = multibeam_n_beams(data or {}, a_over)
            for k, (rname, r_over) in enumerate(sweep["rotations"].items()):
                if n_beams == 1 and k > 0:
                    continue
                if r_over.get("multibeam.rotation.mode") == "per_pass" \
                        and pats[p].get("trajectory.pattern") != "basket_weave":
                    continue
                out.append((p, a, rname if n_beams > 1 else "-", {**pats[p], **a_over, **r_over}))
    return out


def flat_row(label, m):
    row = {"label": label, **{k: v for k, v in m.items() if k != "regions"}}
    for reg, vals in m["regions"].items():
        row.update({f"{reg}.{k}": v for k, v in vals.items()})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--outdir", default=str(HERE / "outputs" / "step2c_coverage"))
    ap.add_argument("--patterns", nargs="*", help="評価するパターン(sweep.patterns の名前)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="全条件に共通の上書き。複数指定可")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = read_yaml(args.config)
    sweep = data.pop("sweep")
    common = parse_set_args(args.set)
    conds = conditions(sweep, args.patterns, data)
    print(f"{len(conds)} 条件を評価します(観測時間 {data['trajectory']['total_time_s']} s)")

    results, rows = {}, []
    for p, a, rname, over in conds:
        t0 = time.time()
        cfg = config_from_dict(data, {**over, **common})
        r = coverage.evaluate(cfg)
        label = f"{p} | {a} | {rname}"
        r["metrics"]["label"] = label
        results[(p, a, rname)] = r
        rows.append(r["metrics"])
        d = r["metrics"]["regions"]["disk"]
        print(f"  {label:<36} 効率 {d['efficiency']:.3f}  t_eff 平均 {d['teff_mean_s']:6.2f} s  "
              f"変動係数 {d['teff_cv']:.3f}(ビーム尺度 {d['teff_fine_cv']:.3f})  ビーム {d['beam_cv_mean']:.3f}  "
              f"方向 {d['direction_entropy_mean']:.2f}  変調 {d['fm_cv_mean']:.3f}  "
              f"加速度超過 {r['metrics']['frac_over_accel']:.3f}  ({time.time() - t0:.1f} s)")

    flat = [flat_row(m["label"], m) for m in rows]
    keys = list(dict.fromkeys(k for row in flat for k in row))
    with open(outdir / "coverage_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    summary = {"config": config_from_dict(data, common).to_dict(), "sweep": sweep, "results": rows,
               "provenance": collect_provenance(_get_git_info(), sys.argv, args.config)}
    with open(outdir / "coverage_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    if not args.no_plots:
        region = data["coverage"]["region_size_arcsec"]
        pats = list(dict.fromkeys(c[0] for c in conds))
        multi = [a for a in sweep["arrays"] if multibeam_n_beams(data, sweep["arrays"][a]) > 1]
        cols = [("single", "-")] + [(a, rn) for a in multi for rn in sweep["rotations"]]
        cols = [c for c in cols if any((p, *c) in results for p in pats)]
        by_cell = {(p, f"{a} | {rn}"): results[(p, a, rn)] for p in pats for a, rn in cols if (p, a, rn) in results}
        col_names = [f"{a} | {rn}" for a, rn in cols]
        show_rot = next((rn for rn in sweep["rotations"] if rn == "fixed_0"), "-")   # 基準(空に固定)
        traj_cells = {p: results.get((p, multi[0], show_rot)) or results.get((p, "single", "-")) for p in pats} \
            if multi else {p: results[(p, "single", "-")] for p in pats}
        viz_coverage.plot_trajectories(outdir / "c01_trajectories.png", traj_cells)
        viz_coverage.plot_map_grid(outdir / "c02_teff_maps.png", by_cell, pats, col_names, "teff", region,
                                   "Effective integration time per pixel (map grid, kernel FWHM "
                                   f"{data['mapping']['kernel_fwhm_arcsec']}\"), relative to the mean in the "
                                   f"{region:.0f}\" disk (dashed); dotted = square region")
        viz_coverage.plot_map_grid(outdir / "c03_teff_fine_center.png", by_cell, pats, col_names, "teff_fine",
                                   region, "Beam-scale effective integration time (pixel "
                                   f"{data['coverage']['fine_pixel_arcsec']}\", kernel = beam), central "
                                   "±60\": stripes from beam tracks", vmax=2.0, zoom=60.0)
        for reg in REGIONS:
            viz_coverage.plot_metric_table(outdir / f"c04_metrics_{reg}.png", rows, reg)
    print(f"出力先: {outdir}")


if __name__ == "__main__":
    main()
