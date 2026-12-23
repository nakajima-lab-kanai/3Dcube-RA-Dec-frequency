"""FMLO と PSW(OFF 点あり)の感度の比を、(A) と (B) に分けて計算する

  T_rms = alpha * T_sys / sqrt(dnu * t_on)、t_on = eta * t_total   [Taniguchi et al. 2020 式 39-43]
  (A) 天体を見る時間の増加      : sqrt(eta_PSW / eta_FMLO)
  (B) OFF の引き算の雑音の回避  : alpha_FMLO / alpha_PSW
  総観測時間をそろえた比 = A * B、天体を見る時間をそろえた比 = B

--mc N を付けると、N 通りの乱数で 1 点観測を模擬し、同じ比を測る。
T_rms は輝線のないチャンネルの標準偏差。除去が輝線まで消すと T_rms も一緒に小さくなるので、
輝線の復元率(半値幅の内側の強度、正解 = 1)を必ず並べて出す。
--pattern four_step は基準設定の 4 段(±60 MHz)、fine_zigzag は細かい段(±250 MHz、10 MHz/サンプル)。
"""
import argparse
import csv
import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fmlo_sim import cube as cube_mod, modulation, noise, pipeline  # noqa: E402
from fmlo_sim.config import config_from_dict, read_yaml, spawn_rngs  # noqa: E402
from fmlo_sim.otf import polynomial_baseline  # noqa: E402

ETA_FMLO = 0.92      # 100 ms のうち LO の切り替え 8 ms を除いた割合 [論文 §4.1]


def split(alpha_f, alpha_ref, eta_f, eta_ref):
    a, b = np.sqrt(eta_ref / eta_f), alpha_f / alpha_ref
    return {"A": a, "B": b, "same_on": b, "same_total": a * b, "gain_total": 1 / (a * b)}


def theory():
    r2 = np.sqrt(2)
    return {
        "PSW: 理想の上限 (alpha=1, eta=1.00/0.50)": split(1.0, r2, 1.0, 0.5),
        "PSW: 論文の理想 (alpha=1.1, eta=0.92/0.50)": split(1.1, r2, ETA_FMLO, 0.5),
        "PSW: 論文の実測効率 (alpha=1.1, eta=0.69/0.42)": split(1.1, r2, 0.69, 0.42),
        "OTF: 論文 10'x10' (eta=0.50/0.39)": split(1.1, np.sqrt(1 + 1.45 / 20.0), 0.50, 0.39),
        "OTF: 論文 1度x1度 (eta=0.81/0.33)": split(1.1, np.sqrt(1 + 1.44 / 40.0), 0.81, 0.33),
    }


PATTERNS = {
    "four_step": {},
    "fine_zigzag": {"pattern": "zigzag", "half_width_ch": 256, "zigzag_step_ch": 10},
}


def monte_carlo(n_seed, ks, total_s, peak_k, fwhm_kms, block_s, pattern):
    data = read_yaml(ROOT / "config" / "step2c_multibeam.yaml")
    data.pop("sweep", None)
    data["spectrometer"]["n_channels"] = 1024      # 計算を軽くする。チャンネル幅は基準と同じ
    data["modulation"].update(PATTERNS[pattern])
    cfg = config_from_dict(data)
    dt, sp = cfg.modulation.dt_s, cfg.spectrometer
    grid = cube_mod.make_frequency_grid(cfg)
    n_ch, s0 = grid.n_channels, grid.start0
    x_kms = (grid.freq_ghz - sp.center_freq_ghz) / sp.center_freq_ghz * 299792.458
    truth = peak_k * np.exp(-4 * np.log(2) * (x_kms / fwhm_kms) ** 2)
    win = slice(s0, s0 + n_ch)
    x_win = x_kms[win]
    line = np.abs(x_win) < 0.5 * fwhm_kms            # 半値幅の内側
    free = np.abs(x_win) > 2 * fwhm_kms
    # 全段で観測されるチャンネルだけで比べる(両端は FMLO の積分時間が減るため)
    edge = np.zeros(n_ch, bool)
    m = cfg.modulation.half_width_ch + 2
    edge[m:n_ch - m] = True
    free &= edge

    n_f = int(round(total_s / dt))
    shifts = modulation.shifts_from_config(cfg.modulation, n_f, np.random.default_rng(0))
    # LO の切り替え時間の分だけ 1 サンプルの積分が短い → 熱雑音が 1/sqrt(0.92) 倍
    nz_f = dataclasses.replace(cfg.noise, thermal=dataclasses.replace(
        cfg.noise.thermal, tsys_k=cfg.noise.thermal.tsys_k / np.sqrt(ETA_FMLO)))

    def psw(rng_seed, t_on):
        n_pair = max(1, int(round(t_on / block_s)))
        n_b = int(round(t_on / n_pair / dt))
        assert np.isclose(n_b * n_pair * dt, t_on)
        zero = np.zeros(2 * n_b * n_pair, int)
        tod = noise.make_noise_components(cfg.noise, sp, grid, zero, dt, spawn_rngs(rng_seed, 7)).total()
        on = np.tile(np.r_[np.ones(n_b, bool), np.zeros(n_b, bool)], n_pair)
        return tod[on].mean(0) - tod[~on].mean(0) + truth[win]

    spec = {("PSW same_total", 0): [], ("PSW same_on", 0): [], **{("FMLO", k): [] for k in ks}}
    for i in range(n_seed):
        seed = 1000 + i
        spec["PSW same_total", 0].append(psw(seed, total_s / 2))
        spec["PSW same_on", 0].append(psw(seed + 10 ** 6, total_s * ETA_FMLO))
        tod = noise.make_noise_components(nz_f, sp, grid, shifts, dt, spawn_rngs(seed, 0)).total()
        tod += modulation.modulate(truth, shifts, s0, n_ch)
        for k in ks:
            r = cfg.removal
            blind, _ = pipeline.reduce_observed_iterative(tod, shifts, s0, grid.n_wide, k, r.mean_mode,
                                                          r.max_iter, r.tol, r.cutoff_sigma)
            spec["FMLO", k].append(blind.restored_k[win])
    out = {}
    for key, s in spec.items():
        s = polynomial_baseline(np.where(np.isfinite(s), s, 0.0), free, 1)[0]
        flux = (s[:, line].sum(1) / truth[win][line].sum())
        out[key] = {"rms_free": np.sqrt(np.mean(s[:, free].var(1))),
                    "rms_free_err": np.std(s[:, free].std(1), ddof=1) / np.sqrt(n_seed),
                    "recovery": flux.mean(), "recovery_std": flux.std(ddof=1)}
    ideal = noise.radiometer_sigma_k(cfg.noise.thermal.tsys_k, sp.channel_width_mhz * 1e6, total_s * ETA_FMLO)
    return out, ideal


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mc", type=int, default=0)
    p.add_argument("--k", type=int, nargs="+", default=[2, 3, 5])
    p.add_argument("--total-s", type=float, default=60.0)
    p.add_argument("--peak-k", type=float, default=3.0)
    p.add_argument("--fwhm-kms", type=float, default=50.0)
    p.add_argument("--block-s", type=float, default=10.0, help="PSW の ON・OFF それぞれの長さ")
    p.add_argument("--pattern", choices=list(PATTERNS), default="four_step")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "sensitivity_fmlo_psw")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [{"case": n, **{k: round(float(v), 4) for k, v in r.items()}} for n, r in theory().items()]
    with open(a.out / "theory.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
    if not a.mc:
        return
    res, ideal = monte_carlo(a.mc, a.k, a.total_s, a.peak_k, a.fwhm_kms, a.block_s, a.pattern)
    rows = []
    for (name, k), v in res.items():
        row = {"case": name, "K": k, **v, "alpha": ""}
        if name == "FMLO":
            row["alpha"] = v["rms_free"] / ideal
            for ref in ("same_total", "same_on"):
                row[f"ratio_{ref}"] = v["rms_free"] / res[f"PSW {ref}", 0]["rms_free"]
        rows.append({q: (round(float(x), 4) if isinstance(x, (float, np.floating)) else x) for q, x in row.items()})
    with open(a.out / f"monte_carlo_{a.pattern}_K{'-'.join(map(str, a.k))}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[-1]); w.writeheader(); w.writerows(rows)
    print(f"ideal (alpha=1) {ideal:.4f} K, seeds={a.mc}, total={a.total_s}s")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
