"""段階 2-C:マルチビームの軌跡(trajectory.py)と、軌跡だけの評価(coverage.py)のテスト"""
from pathlib import Path

import numpy as np
import pytest

from fmlo_sim import coverage, scan
from fmlo_sim import trajectory as T
from fmlo_sim.config import RotationConfig, load_config, read_yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
MB = CONFIG_DIR / "step2c_multibeam.yaml"
# 小さく速い条件(地図 200"、観測 300 s)
SMALL = {"scan.map_size_arcsec": 200.0, "trajectory.total_time_s": 300.0, "coverage.region_size_arcsec": 150.0}


def mb_cfg(**over):
    data = read_yaml(MB)
    data.pop("sweep")
    from fmlo_sim.config import config_from_dict
    return config_from_dict(data, {**SMALL, **over})


# ---------------------------------------------------------------------------
# 軌跡
# ---------------------------------------------------------------------------

def test_raster_without_turnaround_matches_step2b_raster():
    """折り返し 0・行数がちょうど入る時間なら、段階 2-B の raster_pass と同じ軌跡"""
    L, v, dt, spacing = 600.0, 50.0, 0.1, 6.0
    old = scan.raster_pass("x", L, v, spacing, dt)
    n_rows = int(old.row.max()) + 1
    t_row = (int(round(L / (v * dt))) + 1) * dt
    new = T.raster(["x"], L, v, dt, n_rows * t_row, 0.0)
    np.testing.assert_allclose(new.ra_arcsec, old.ra_arcsec)
    np.testing.assert_allclose(new.dec_arcsec, old.dec_arcsec)
    np.testing.assert_allclose(new.time_s, old.time_s)


def test_raster_fits_total_time_and_skips_turnaround():
    tr = T.raster(["x", "y"], 600.0, 50.0, 0.1, 2444.0, 5.0)
    assert tr.elapsed_s <= 2444.0 + 1e-9
    assert tr.elapsed_s > 2444.0 - 2 * (12.1 + 5.0)        # 1 行分 + 折り返し以内まで使う
    gaps = np.diff(tr.time_s)
    assert np.isclose(gaps.max(), 5.0 + 0.1)               # 折り返しの間は記録しない
    assert tr.recorded_s / tr.elapsed_s == pytest.approx(12.1 / 17.1, abs=0.01)
    assert set(np.unique(tr.pass_index)) == {0, 1}


@pytest.mark.parametrize("pattern", ["lissajous", "daisy"])
def test_parametric_patterns_have_requested_mean_speed(pattern):
    cfg = mb_cfg(**{"trajectory.pattern": pattern, "trajectory.total_time_s": 2000.0,
                    "scan.map_size_arcsec": 600.0})
    tr = T.make_trajectory(cfg)
    kin = T.kinematics(tr)
    assert kin["speed"].mean() == pytest.approx(cfg.scan.scan_speed_arcsec_s, rel=0.03)
    assert tr.elapsed_s == pytest.approx(2000.0)
    assert np.abs(tr.ra_arcsec).max() <= 300.0 + 1e-6


def test_auto_lissajous_closes_once_over_the_observation():
    tr = T.lissajous(300.0, None, 90.0, 50.0, 0.1, 2444.0)
    # ω = 2π N / T なので、終わりの次のサンプルが始点に戻る
    step = np.hypot(np.diff(tr.ra_arcsec), np.diff(tr.dec_arcsec)).max()
    gap = np.hypot(tr.ra_arcsec[0] - tr.ra_arcsec[-1], tr.dec_arcsec[0] - tr.dec_arcsec[-1])
    assert gap <= 1.01 * step


def test_spiral_respects_acceleration_limit_and_radius():
    tr = T.spiral(300.0, 50.0, 0.1, 2444.0, 2, max_accel=20.0)
    kin = T.kinematics(tr)
    assert np.mean(kin["accel"] > 1.1 * 20.0) < 0.005     # 中心で向きを変える数サンプルだけ
    r = np.hypot(tr.ra_arcsec, tr.dec_arcsec)
    assert r.max() == pytest.approx(300.0, rel=0.01)
    step = np.hypot(np.diff(tr.ra_arcsec), np.diff(tr.dec_arcsec))
    assert step.max() <= 50.0 * 0.1 * 1.05                 # 途切れずにつながる
    # 内向きは外周で速く、中心で遅い(外向きを時間で逆にたどる)
    assert kin["speed"][r[:-1] > 250].mean() > 45.0
    assert kin["speed"][r[:-1] < 20].mean() < 25.0


# ---------------------------------------------------------------------------
# 回転とビームの位置
# ---------------------------------------------------------------------------

def _line_traj(n=11, dt=0.1):
    t = np.arange(n) * dt
    return T.Trajectory("test", t, np.zeros(n), np.zeros(n), np.r_[np.zeros(n // 2, int), np.ones(n - n // 2, int)],
                        n * dt, dt)


def test_single_beam_at_origin_follows_array_center():
    tr = T.raster(["x"], 100.0, 50.0, 0.1, 30.0, 1.0)
    ra, dec, _ = T.beam_positions(tr, [[0.0, 0.0]], RotationConfig("constant_rate", 10.0, 3.0))
    np.testing.assert_allclose(ra[0], tr.ra_arcsec)
    np.testing.assert_allclose(dec[0], tr.dec_arcsec)


def test_rotation_modes_and_direction():
    tr = _line_traj()
    off = [[25.0, 0.0]]
    ra, dec, th = T.beam_positions(tr, off, RotationConfig("fixed", 90.0))
    np.testing.assert_allclose(ra, 0.0, atol=1e-12)        # +RA のビームは 90° で +Dec へ
    np.testing.assert_allclose(dec, 25.0)
    _, _, th = T.beam_positions(tr, off, RotationConfig("constant_rate", 5.0, 2.0))
    np.testing.assert_allclose(th, 5.0 + 2.0 * tr.time_s)
    _, _, th = T.beam_positions(tr, off, RotationConfig("per_pass", 0.0, 0.0, 45.0))
    np.testing.assert_allclose(th, 45.0 * tr.pass_index)
    # 回転してもビームと配列中心の距離は変わらない
    ra, dec, _ = T.beam_positions(tr, [[25.0, -25.0]], RotationConfig("constant_rate", 0.0, 37.0))
    np.testing.assert_allclose(np.hypot(ra, dec), np.hypot(25.0, 25.0))


def test_velocity_handles_gaps():
    t = np.array([0.0, 0.1, 0.2, 1.0, 1.1, 5.0])
    x = np.array([0.0, 1.0, 2.0, 10.0, 12.0, 50.0])
    vx, vy = T.velocity(x, np.zeros_like(x), t, 0.1)
    np.testing.assert_allclose(vx, [10.0, 10.0, 10.0, 20.0, 20.0, 0.0])   # 区間の最後は後退差分、孤立点は 0
    assert not vy.any()


# ---------------------------------------------------------------------------
# 軌跡だけの評価
# ---------------------------------------------------------------------------

def test_accumulate_effective_time_of_repeated_samples():
    g = coverage.make_grid(30.0, 10.0)
    n = 7
    acc = coverage.accumulate(g, np.zeros(n), np.zeros(n), 15.0, 1.5)
    teff = coverage.effective_time(acc, 0.1)
    i = np.argmin(np.abs(g.ra_arcsec))
    assert teff[i, i] == pytest.approx(n * 0.1)            # 同じ位置の n サンプル → N_eff = n
    assert acc["w"][i, i] == pytest.approx(n)


def test_label_metrics():
    sums = np.zeros((1, 2, 3))
    sums[0, 0] = [1.0, 1.0, 1.0]
    sums[0, 1] = [3.0, 0.0, 0.0]
    np.testing.assert_allclose(coverage.label_entropy(sums)[0], [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(coverage.label_cv(sums)[0], [0.0, np.sqrt(2.0)])


def test_coverage_of_single_beam_rasters():
    # 観測 600 s なら basket weave の行間隔 6.5"(カーネル 15" より十分細かい)
    one = {"multibeam.offsets_arcsec": [[0.0, 0.0]], "multibeam.rotation.mode": "fixed",
           "trajectory.total_time_s": 600.0}
    mx = coverage.evaluate(mb_cfg(**{"trajectory.pattern": "raster_x", **one}))["metrics"]
    bw = coverage.evaluate(mb_cfg(**{"trajectory.pattern": "basket_weave", **one}))["metrics"]
    for m in (mx, bw):
        d = m["regions"]["square"]
        assert d["teff_cv"] < 0.02                         # 中の領域はほぼ均一
        assert d["beam_cv_mean"] == 0.0
        assert d["efficiency"] == pytest.approx(d["frac_samples_in_region"] * m["duty"])
    assert mx["regions"]["square"]["direction_entropy_mean"] == pytest.approx(0.0, abs=1e-6)
    # x と y の 2 方向が同じ重み → log 2 / log 6
    assert bw["regions"]["square"]["direction_entropy_mean"] == pytest.approx(np.log(2) / np.log(6), abs=0.03)
    assert mx["frac_over_accel"] == 0.0 and mx["duty"] < 1.0


def test_coverage_multibeam_is_deeper_and_balanced_for_fixed_raster():
    one = coverage.evaluate(mb_cfg(**{"trajectory.pattern": "raster_x", "multibeam.offsets_arcsec": [[0.0, 0.0]],
                                      "multibeam.rotation.mode": "fixed"}))["metrics"]["regions"]["square"]
    four = coverage.evaluate(mb_cfg(**{"trajectory.pattern": "raster_x",
                                       "multibeam.rotation.mode": "fixed"}))["metrics"]["regions"]["square"]
    assert four["teff_mean_s"] == pytest.approx(4 * one["teff_mean_s"], rel=0.05)
    assert four["beam_cv_mean"] < 0.02                     # 平行移動するラスターでは、どの画素も全ビームが同じだけ通る


def test_invalid_multibeam_settings_raise():
    with pytest.raises(ValueError):
        mb_cfg(**{"multibeam.offsets_arcsec": [[0.0, 1.0, 2.0]]})
    with pytest.raises(ValueError):
        mb_cfg(**{"multibeam.offsets_arcsec": []})
    with pytest.raises(ValueError):
        mb_cfg(**{"multibeam.rotation.mode": "wobble"})
    with pytest.raises(ValueError):
        mb_cfg(**{"trajectory.pattern": "zigzag"})
    with pytest.raises(ValueError):
        mb_cfg(**{"trajectory.lissajous_ratio": 0.0})


def test_default_config_is_single_beam():
    cfg = load_config()
    assert cfg.multibeam.n_beams == 1 and cfg.multibeam.rotation.mode == "fixed"


def test_sweep_conditions_skip_redundant_rotations():
    from run_step2c_coverage import conditions
    sweep = read_yaml(MB)["sweep"]
    conds = conditions(sweep)
    singles = [c for c in conds if c[1] == "single"]
    assert len(singles) == len(sweep["patterns"])           # 1 ビームは回転 1 通りだけ
    assert all(c[2] != "per_pass_45" for c in conds if c[0] != "basket_weave")


# ---------------------------------------------------------------------------
# 受信機のパラメータ(ビーム数・間隔・配置・大きさ)
# ---------------------------------------------------------------------------

def _nearest_spacing(off):
    d = np.sqrt(((off[:, None] - off[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def test_grid_layout_reproduces_baseline_2x2_in_same_order():
    """layout: grid の 2 × 2・間隔 50" は、基準の 2x2_50(explicit)と同じ座標・同じ順番(= 同じ乱数の割り当て)"""
    base = mb_cfg().multibeam.offsets
    grid = mb_cfg(**{"multibeam.layout": "grid", "multibeam.grid_shape": [2, 2],
                     "multibeam.spacing_arcsec": 50.0}).multibeam.offsets
    np.testing.assert_array_equal(grid, base)


@pytest.mark.parametrize("rings, n", [(0, 1), (1, 7), (2, 19)])
def test_hex_layout_geometry(rings, n):
    from fmlo_sim.config import layout_offsets
    off = layout_offsets("hex", 40.0, hex_rings=rings)
    assert off.shape == (n, 2)
    assert len(np.unique(np.round(off, 6), axis=0)) == n
    np.testing.assert_allclose(off[0], [0.0, 0.0])
    if n > 1:
        np.testing.assert_allclose(_nearest_spacing(off), 40.0)
        assert np.hypot(*off.T).max() == pytest.approx(40.0 * rings)


def test_grid_and_line_layouts_are_centred_with_given_spacing():
    from fmlo_sim.config import layout_offsets
    for off in (layout_offsets("grid", 30.0, (3, 2)), layout_offsets("line", 30.0, line_n=4)):
        np.testing.assert_allclose(off.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(_nearest_spacing(off), 30.0)
    assert layout_offsets("grid", 30.0, (3, 2)).shape == (6, 2)
    assert np.all(layout_offsets("line", 30.0, line_n=4)[:, 1] == 0.0)


def test_layout_overrides_explicit_offsets_and_counts_beams():
    from fmlo_sim.config import multibeam_n_beams
    cfg = mb_cfg(**{"multibeam.layout": "hex", "multibeam.hex_rings": 1, "multibeam.spacing_arcsec": 20.0})
    assert cfg.multibeam.n_beams == 7
    data = read_yaml(MB)
    sweep = data.pop("sweep")
    counts = {a: multibeam_n_beams(data, over) for a, over in sweep["arrays"].items()}
    assert counts["single"] == 1 and counts["2x2_50"] == 4 and counts["3x3_50"] == 9 and counts["hex7_50"] == 7
    assert counts["1x2_50"] == 2


def test_invalid_receiver_parameters_raise():
    for over in ({"multibeam.layout": "ring"},
                 {"multibeam.layout": "grid", "multibeam.spacing_arcsec": 0.0},
                 {"multibeam.layout": "grid", "multibeam.grid_shape": [2, 0]},
                 {"multibeam.layout": "grid", "multibeam.grid_shape": [2.5, 2]},
                 {"multibeam.layout": "hex", "multibeam.hex_rings": -1}):
        with pytest.raises(ValueError):
            mb_cfg(**over)
    with pytest.warns(UserWarning, match="cube.pixel_arcsec"):      # 正解キューブの画素 4" に対してビームが小さい
        mb_cfg(**{"telescope.beam_fwhm_arcsec": 8.0})


def test_sweep_receiver_arrays_fit_inside_sky_cube():
    """sweep の受信機の配置は、どのパターンでもビームが正解キューブの中に収まる"""
    from fmlo_sim.config import config_from_dict
    data = read_yaml(MB)
    sweep = data.pop("sweep")
    for a, a_over in sweep["arrays"].items():
        for p in ("basket_weave", "spiral", "lissajous"):
            cfg = config_from_dict(data, {**a_over, **sweep["patterns"][p], **sweep["rotations"]["rate_0.1"],
                                          "trajectory.total_time_s": 600.0})
            tr = T.make_trajectory(cfg)
            ra, dec, _ = T.beam_positions(tr, cfg.multibeam.offsets, cfg.multibeam.rotation)
            assert max(np.abs(ra).max(), np.abs(dec).max()) <= cfg.cube.half_extent_arcsec, (a, p)
