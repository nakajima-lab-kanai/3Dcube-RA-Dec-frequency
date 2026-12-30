"""雑音の見積もりの比較(計画書 §17)を、小さな計算に分けて並列に流し、最後に表と図を作る(Kaggle 用)

使い方(step1_single_point で):
    python tools/run_noise_study.py --outdir <出力先>            # 乱数 10 通り、最大 4 本ずつ並列
    python tools/run_noise_study.py --outdir <出力先> --quick    # 動作確認だけ(1 分ほど)

計算ごとに 1 プロセス・BLAS は 1 スレッド。できている CSV は飛ばすので、途中で止まっても同じ出力先で続きから流せる。
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPROVED = "diff_pos_clean_multi"
LONG = "--tol 0.01 --max-iter 40"


def make_jobs(seeds):
    """(出力ファイル名, スクリプト, 引数) の一覧。途中で止まっても乱数ごとにそろうように、乱数の順に並べる"""
    study, weak, jobs = "noise_estimator_study.py", "weak_line_study.py", []
    for s in seeds:
        for tag, args in (
            # A:改良前と、見積もり方だけを変えたもの  B:検出も改良したもの
            ("A1500", "--widths 1500 --methods mad diff masked"),
            ("B1500", f"--widths 1500 --fwhm 300 500 --methods mad_pos_clean_multi {IMPROVED} masked_pos_clean_multi {LONG}"),
            ("B1500n", f"--widths 1500 --fwhm 50 --methods {IMPROVED} {LONG}"),
            ("A1000", "--widths 1000 --methods mad"),
            ("B1000", f"--widths 1000 --methods {IMPROVED} {LONG}"),
            # G:周波数で変わる利得あり  K4:利得なしで K だけを 4 にしたもの(利得の影響と K の影響を分ける)
            ("G1500", f"--widths 1500 --k 4 --gain lo rf --methods {IMPROVED} {LONG}"),
            ("G1500k3", f"--widths 1500 --k 3 --gain lo --methods {IMPROVED} {LONG}"),
            ("K4", f"--widths 1500 --k 4 --fwhm 500 --peaks 3 --methods {IMPROVED} {LONG}"),
        ):
            jobs.append((f"runs_{tag}_{s}.csv", study, f"{args} --seed0 {s} --tag _{tag}_{s}"))
    # 偽の検出(乱数 30 通り)と、弱い線の減少率(乱数 10 通り)
    for w in (1000, 1500):
        jobs.append((f"false_w{w}.csv", weak, f"false --widths {w} --k 1 3 5 --seeds 30 --tag _w{w}"))
    for w in (120, 250, 500, 1000, 1500):
        jobs.append((f"coef_w{w}.csv", weak, f"coef --widths {w} --tag _w{w}"))
    return jobs


QUICK = [("runs_quick.csv", "noise_estimator_study.py",
          f"--widths 1500 --fwhm 500 --peaks 0.3 --methods mad {IMPROVED} --seed0 1000 --tag _quick")]


def run_job(job, outdir):
    name, script, args = job
    if (outdir / name).exists():
        return name, 0, "済み(飛ばした)"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
    p = subprocess.run([sys.executable, f"tools/{script}", *args.split(), "--out", str(outdir)], cwd=ROOT, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    code = p.returncode or int(not (outdir / name).exists())
    return name, code, p.stdout.strip()[-3000:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                   help="同時に流す数(既定は CPU の数、最大 4。Kaggle の CPU は 4)")
    p.add_argument("--quick", action="store_true", help="動作確認だけ")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    out = a.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    jobs = QUICK if a.quick else make_jobs(range(a.seed0, a.seed0 + a.seeds))
    print(f"{len(jobs)} 本を {a.workers} 本ずつ並列に流します", flush=True)
    t0, failed = time.time(), []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (name, code, log) in enumerate(ex.map(lambda j: run_job(j, out), jobs), 1):
            print(f"[{i}/{len(jobs)}] {(time.time() - t0) / 60:.1f} 分  {log if code == 0 else name + ' 失敗: ' + log}", flush=True)
            if code:
                failed.append(name)
    if not a.no_plots:
        for script in ["plot_noise_estimator_study.py"] + ([] if a.quick else ["fit_weak_line_loss.py"]):
            r = subprocess.run([sys.executable, f"tools/{script}", "--out", str(out)], cwd=ROOT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"})
            if r.returncode:
                failed.append(script)
    print("失敗: " + ", ".join(failed) if failed else "すべて終わりました", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
