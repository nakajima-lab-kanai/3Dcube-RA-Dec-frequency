"""段階 2-C:マルチビームの FMLO 観測(multibeam.py)と実行スクリプト(run_step2c_multibeam.py)のテスト"""
from pathlib import Path

import numpy as np
import pytest

from fmlo_sim import mapping, multibeam, pipeline, scan
from fmlo_sim import trajectory as T
from fmlo_sim.config import config_from_dict, read_yaml

MB = Path(__file__).resolve().parents[1] / "config" / "step2c_multibeam.yaml"
# 小さい条件:地図 60"、512 ch、処理の流れを見るため輝線が残る除去設定(K = 3、3σ)
SMALL = {"scan.map_size_arcsec": 60.0, "cube.half_extent_arcsec": 90.0, "source.sigma_arcsec": 20.0,
         "spectrometer.n_channels": 512, "removal.n_components": 3, "removal.cutoff_sigma": 3.0,
         "removal.tol": 0.005, "trajectory.total_time_s": 60.0, "coverage.region_size_arcsec": 50.0}
TWO_BEAMS = {"multibeam.offsets_arcsec": [[-10.0, 0.0], [10.0, 0.0]], "multibeam.rotation.mode": "constant_rate",
             "multibeam.rotation.rate_deg_s": 2.0}


def cfg_of(**over):
    data = read_yaml(MB)
    data.pop("sweep")
    return config_from_dict(data, {**SMALL, **over})


def observe_all(cfg):
    sky = pipeline.make_internal_sky_cube(cfg)
    tr = T.make_trajectory(cfg)
    ra, dec, _ = T.beam_positions(tr, cfg.multibeam.offsets, cfg.multibeam.rotation)
    return sky, tr, ra, dec


def test_single_beam_reproduces_step2b_pipeline():
    """回転なし 1 ビーム・折り返し 0 の basket weave は、段階 2-B(scan + mapping)と同じキューブになる"""
    n_rows, t_row = 11, 13 * 0.1          # 60" / 6" + 1 行、60" / 5" + 1 サンプル
    cfg = cfg_of(**{"multibeam.offsets_arcsec": [[0.0, 0.0]], "multibeam.rotation.mode": "fixed",
                    "trajectory.pattern": "basket_weave", "trajectory.turnaround_s": 0.0,
                    "trajectory.total_time_s": 2 * n_rows * t_row, "scan.mode": "basket_weave"})
    sky, tr, ra, dec = observe_all(cfg)
    map_grid = multibeam.make_map_grid(cfg, ra, dec)
    old_grid = mapping.make_map_grid(cfg)
    np.testing.assert_array_equal(map_grid.ra_arcsec, old_grid.ra_arcsec)

    new_total = None
    for p in (0, 1):
        obs = multibeam.observe_pass(sky, cfg, tr, ra, dec, p)
        red = multibeam.reduce_pass(obs, cfg, map_grid)
        new_total = red.gridded if new_total is None else new_total + red.gridded

    old_total = None
    m = cfg.mapping
    for i, sp in enumerate(scan.make_passes(cfg)):
        o = scan.observe_pass(sky, cfg, sp, i)
        wmat = mapping.gridding_matrix(old_grid, sp.ra_arcsec, sp.dec_arcsec, m.kernel_fwhm_arcsec,
                                       m.kernel_support_fwhm)
        geom = mapping.PassGeometry(sp.name, sp.ra_arcsec, sp.dec_arcsec, o.shifts_ch, wmat)
        red = mapping.reduce_passes(sp.name, [o.observed], [geom], old_grid, o.grid.start0, o.grid.n_wide,
                                    cfg.removal)
        old_total = red.gridded if old_total is None else old_total + red.gridded
    np.testing.assert_allclose(new_total.data, old_total.data, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_atmosphere_and_modulation_are_common_to_all_beams():
    """熱雑音・装置雑音・天体を切ると、全ビームの時系列は同じ(大気と変調が共通)"""
    cfg = cfg_of(**TWO_BEAMS, **{"noise.thermal.enabled": False, "noise.instrument.enabled": False,
                                 "source.peak_k": 0.0})
    sky, tr, ra, dec = observe_all(cfg)
    obs = multibeam.observe_pass(sky, cfg, tr, ra, dec, 0)
    np.testing.assert_array_equal(obs.observed[0], obs.observed[1])
    # 大気のずれ d > 0 ならビームごとに違う(共通成分は残る)
    cfg_d = cfg_of(**TWO_BEAMS, **{"noise.thermal.enabled": False, "noise.instrument.enabled": False,
                                   "source.peak_k": 0.0, "multibeam.atmosphere_decorrelation": 0.5})
    obs_d = multibeam.observe_pass(sky, cfg_d, tr, ra, dec, 0)
    a, b = obs_d.observed[0].mean(axis=1), obs_d.observed[1].mean(axis=1)
    assert not np.allclose(a, b)
    assert np.corrcoef(a - a.mean(), b - b.mean())[0, 1] > 0.3


def test_thermal_noise_is_independent_between_beams():
    cfg = cfg_of(**TWO_BEAMS, **{"noise.atmosphere.enabled": False, "noise.instrument.enabled": False,
                                 "source.peak_k": 0.0})
    sky, tr, ra, dec = observe_all(cfg)
    obs = multibeam.observe_pass(sky, cfg, tr, ra, dec, 0)
    a, b = obs.observed[0].ravel(), obs.observed[1].ravel()
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.02
    assert a.std() == pytest.approx(b.std(), rel=0.02)


@pytest.mark.parametrize("mode", ["per_beam", "joint"])
def test_noise_free_without_removal_equals_reference(mode):
    """雑音なし・主成分 0 なら、除去後のキューブは天体信号だけのグリッディング(基準)と一致する"""
    cfg = cfg_of(**TWO_BEAMS, **{"noise.thermal.enabled": False, "noise.atmosphere.enabled": False,
                                 "noise.instrument.enabled": False, "removal.method": "simple_pca",
                                 "removal.n_components": 0, "multibeam.removal_mode": mode})
    sky, tr, ra, dec = observe_all(cfg)
    map_grid = multibeam.make_map_grid(cfg, ra, dec)
    obs = multibeam.observe_pass(sky, cfg, tr, ra, dec, 0)
    red = multibeam.reduce_pass(obs, cfg, map_grid)
    np.testing.assert_allclose(red.gridded.data, red.reference.data, atol=1e-12, equal_nan=True)


def test_beams_outside_sky_cube_raise():
    cfg = cfg_of(**{"multibeam.offsets_arcsec": [[0.0, 80.0]]})
    sky, tr, ra, dec = observe_all(cfg)
    with pytest.raises(ValueError, match="正解キューブの範囲"):
        multibeam.observe_pass(sky, cfg, tr, ra, dec, 0)


@pytest.mark.parametrize("mode", ["per_beam", "joint"])
def test_run_one_end_to_end(tmp_path, mode):
    import run_step2c_multibeam as R

    cfg = cfg_of(**TWO_BEAMS, **{"trajectory.pattern": "spiral", "trajectory.spiral_radius_arcsec": 30.0,
                                 "multibeam.removal_mode": mode})
    m, maps = R.run_one(cfg, tmp_path, make_plots=True, log=lambda *a: None)
    assert 0.7 < m["flux_recovery_vs_reference"] < 1.3
    assert 0.7 < m["mom0_peak_ratio"] < 1.3
    assert m["noise_map_mean_k"] > 0 and np.isfinite(m["noise_map_cv"])
    for name in ("metrics.json", "maps.npz", "mb_maps.png"):
        assert (tmp_path / name).stat().st_size > 0


def _k_row(k, mode, residual, flux=1.0):
    return {"condition": "c", "sigma": 5.0, "removal_mode": mode, "n_components": k, "n_components_total": k,
            "mom0_residual_rms_kkms": residual, "flux_recovery_vs_reference": flux, "mom0_peak_ratio": 1.0,
            "faint_flux_ratio": None, "noise_map_mean_k": 0.1}


def test_best_k_is_the_smallest_residual_and_flags_the_edge():
    import run_step2c_multibeam as R

    rows = [_k_row(3, "per_beam", 4.0), _k_row(1, "per_beam", 5.0), _k_row(2, "per_beam", 2.0),
            _k_row(1, "joint", 9.0), _k_row(2, "joint", 7.0), _k_row(3, "joint", 6.0)]
    best = {b["removal_mode"]: b for b in R.best_k_rows(rows)}
    assert (best["per_beam"]["best_k"], best["per_beam"]["at_edge"]) == (2, False)
    assert (best["joint"]["best_k"], best["joint"]["at_edge"]) == (3, True)


def test_k_sweep_runs_every_k_and_writes_the_comparison(tmp_path, monkeypatch):
    """--n-components は全部の K を回し、設定の値を上書きする(計算そのものは run_one のテストで確認済み)"""
    import csv

    import run_step2c_multibeam as R

    seen = []

    def fake_run_one(cfg, outdir, make_plots=True, log=print):
        k, mode = cfg.removal.n_components, cfg.multibeam.removal_mode
        seen.append((outdir.name, cfg.multibeam.rotation.mode))
        m = {key: 1.0 for key in ("flux_recovery_vs_reference", "mom0_peak_ratio", "voxel_peak_ratio",
                                  "cube_line_free_rms_k", "noise_map_mean_k", "noise_map_cv",
                                  "noise_map_p95_over_median", "residual_axis_power_frac",
                                  "peak_position_error_arcsec", "duty", "elapsed_s", "runtime_s")}
        m["mom0_residual_rms_kkms"] = abs(k - 2) + (1.0 if mode == "joint" else 2.0)
        m["regions"] = {"off": {"mean_residual_kkms": None}, **{r: {"flux_ratio": 1.0} for r in
                                                                ("bright", "extended", "faint")}}
        m["coverage_disk"] = {"teff_mean_s": 1.0, "teff_cv": 0.1}
        return m, {}

    monkeypatch.setattr(R, "run_one", fake_run_one)
    monkeypatch.setattr("sys.argv", ["x", "--outdir", str(tmp_path), "--sigmas", "5", "--n-components", "1", "2", "3",
                                     "--removal-modes", "per_beam", "joint",
                                     "--conditions", "basket_weave,single,-", "basket_weave,2x2_50,fixed_0"])
    R.main()
    assert len(seen) == 9                                 # 1 ビームの joint は飛ばす:3 + 3 + 3
    assert {mode for _, mode in seen} == {"fixed"}        # 基準は空に固定
    rows = list(csv.DictReader(open(tmp_path / "multibeam_metrics.csv", encoding="utf-8")))
    totals = {(r["condition"], r["removal_mode"], r["n_components"]): int(r["n_components_total"]) for r in rows}
    assert totals["basket_weave | 2x2_50 | fixed_0", "per_beam", "3"] == 12
    assert totals["basket_weave | 2x2_50 | fixed_0", "joint", "3"] == 3
    best = list(csv.DictReader(open(tmp_path / "best_k.csv", encoding="utf-8")))
    assert [b["best_k"] for b in best] == ["2", "2", "2"]
    assert (tmp_path / "mb_ksweep.png").stat().st_size > 0


def test_kaggle_configs_use_a_beam_layout_fixed_on_the_sky():
    """2-C の既定と sweep.simulation の全条件は、ビーム配置が空に固定"""
    from pathlib import Path

    from fmlo_sim.config import read_yaml

    for name in ("step2c_multibeam.yaml", "step2c_cloud_bigmap.yaml"):
        data = read_yaml(Path(__file__).resolve().parents[1] / "config" / name)
        rot = data["multibeam"]["rotation"]
        assert rot["mode"] == "fixed" and rot.get("frame", "sky") == "sky"
        for _, _, r in data["sweep"]["simulation"]["conditions"]:
            assert r == "-" or data["sweep"]["rotations"][r]["multibeam.rotation.mode"] == "fixed"
