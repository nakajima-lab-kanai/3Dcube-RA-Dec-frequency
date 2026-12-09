"""一連のシミュレーター(run_simulator.py)と stepped 変調のテスト"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fmlo_sim import modulation
from fmlo_sim.config import load_config, stepped_levels

CONFIG = Path(__file__).resolve().parent.parent / "config" / "simulator.yaml"


def test_stepped_pattern_matches_paper_levels():
    """全幅 120 MHz・40 MHz/サンプル(0.977 MHz/ch で 61 ch・41 ch)→ 4 段を 1 段ずつ往復"""
    lo, n = stepped_levels(61, 41)
    assert (lo, n) == (-61, 3)
    x = modulation.make_shift_pattern("stepped", 13, 61, 41)
    np.testing.assert_array_equal(x, [-61, -20, 21, 62, 21, -20, -61, -20, 21, 62, 21, -20, -61])
    assert np.all(np.abs(np.diff(x)) == 41)


def test_stepped_max_abs_shift_and_config():
    cfg = load_config(CONFIG)
    assert cfg.modulation.pattern == "stepped"
    assert cfg.modulation.max_abs_shift_ch == 62
    full_mhz = 3 * cfg.modulation.zigzag_step_ch * cfg.spectrometer.channel_width_mhz
    assert abs(full_mhz - 120.0) < 1.0


def test_simulator_runs_end_to_end(tmp_path):
    """小さな設定で、正解キューブ → 観測 → 雑音 → 反復 PCA → キューブと図・HTML まで通る"""
    import run_simulator

    cfg = load_config(CONFIG, {
        "scan.map_size_arcsec": 60.0, "cube.half_extent_arcsec": 90.0, "source.sigma_arcsec": 20.0,
        "spectrometer.n_channels": 512, "mapping.grid_pixel_arcsec": 10.0,
        # 処理の流れを確かめるテストなので、小さいマップで輝線が残る除去設定に固定する
        # (論文の K = 5・θ = 5 はこの小さいマップでは輝線ごと除去される)
        "removal.n_components": 3, "removal.cutoff_sigma": 3.0, "removal.tol": 0.005})
    s = run_simulator.run(cfg, tmp_path, make_plots=True)
    m = s["metrics_basket_weave"]
    assert 0.7 < m["flux_recovery_vs_reference"] < 1.3
    for name in ["sim01_truth_cube.png", "sim02_fmlo_observation.png", "sim03_noise.png",
                 "sim05_iterative_pca.png", "sim06_cube_comparison.png", "sim07_spectra.png",
                 "sim_channel_viewer.html", "sim_cube3d.html", "cubes_simulator.npz"]:
        assert (tmp_path / name).stat().st_size > 0
    json.loads((tmp_path / "metrics_simulator.json").read_text(encoding="utf-8"))
    import numpy as np
    with np.load(tmp_path / "cubes_simulator.npz") as z:
        assert {"noise_only", "observed_before_pca"} <= set(z.files)
        # 観測(PCA 前)= 雑音 + 信号。信号は正解と同じグリッディングなので、差は正解とほぼ一致する
        sig = z["observed_before_pca"] - z["noise_only"]
        assert np.nanmax(np.abs(sig - z["reference"])) < 1e-3
    assert s["frequency_grid"]["shift_levels_ch"] == [-61, -20, 21, 62]
