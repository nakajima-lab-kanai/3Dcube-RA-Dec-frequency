"""段階 2-C:光学計算の配置(step2c_grasp_4beam.yaml)と Az-El ラスターのテスト"""
import sys
from pathlib import Path

import numpy as np
import pytest

from fmlo_sim import sky_motion as S
from fmlo_sim import trajectory as T
from fmlo_sim.config import config_from_dict, read_yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
GRASP = [[-15.69, 4.50], [4.36, 16.15], [-4.06, -15.59], [15.88, -3.95]]
SKY = {"sky_motion.source_ra_deg": 83.8104, "sky_motion.source_dec_deg": -5.375, "sky_motion.start_hour_angle_h": -1.0}


def cfg_of(**over):
    study = read_yaml(ROOT / "config" / "step2c_grasp_4beam.yaml")
    base = read_yaml(ROOT / "config" / study["base"])
    base.pop("sweep")
    return config_from_dict(base, {**study["common"], **SKY, **over})


def test_grasp_layout_is_separate_and_matches_the_optics_table():
    cfg = cfg_of()
    assert cfg.telescope.beam_fwhm_arcsec == 10.42
    off = cfg.multibeam.offsets
    np.testing.assert_allclose(off * [-1, 1], GRASP)                 # 受信機座標の x は Az と逆向き
    d = np.sort([np.hypot(*(off[i] - off[j])) for i in range(4) for j in range(i)])
    np.testing.assert_allclose(d[:4].mean(), 23.16, atol=0.02)
    np.testing.assert_allclose(d[4:].mean(), 32.76, atol=0.02)
    base = read_yaml(ROOT / "config" / "step2c_multibeam.yaml")      # 元の設定は 50"・11" のまま
    assert base["telescope"]["beam_fwhm_arcsec"] == 11.0 and base["multibeam"]["spacing_arcsec"] == 50.0
    # 周波数は画像に書かれていない。値を入れるときは出典を確認してからにする
    assert read_yaml(ROOT / "config" / "step2c_grasp_4beam.yaml")["provenance"]["frequency_ghz"] is None


def test_row_spacing_is_used_exactly_and_covers_the_map():
    t, a, c, el, n, sp = T.raster_segment("x", 600.0, 50.0, 0.1, 1.0, 5.0, row_spacing=43.0)
    rows = np.unique(c)
    assert n == rows.size == 15 and sp == 43.0
    np.testing.assert_allclose(np.diff(rows), 43.0)
    assert rows[0] == -rows[-1] and rows[-1] >= 300.0
    assert el == pytest.approx(15 * 12.1 + 14 * 5.0)


def test_azel_raster_is_straight_in_azel_and_beams_keep_their_offsets():
    cfg = cfg_of()
    tr = T.make_trajectory(cfg)
    bt = S.beam_tracks(tr, cfg)
    q = bt.geometry.parallactic_deg
    x, y = S.sky_to_azel_offset(tr.ra_arcsec, tr.dec_arcsec, q)
    cut = np.flatnonzero(~T.contiguous_pairs(tr.time_s, tr.dt_s)) + 1
    rows = np.split(y, cut)
    assert max(np.ptp(r) for r in rows) < 1e-8                       # 各行で El のずれは一定
    np.testing.assert_allclose(np.diff([r[0] for r in rows]), 13.6)
    np.testing.assert_allclose(np.abs(np.diff(np.split(x, cut)[3])), 5.0)     # 50"/s × 0.1 s
    xb, yb = S.sky_to_azel_offset(bt.ra, bt.dec, q)
    np.testing.assert_allclose(np.stack([xb - x, yb - y], -1), np.broadcast_to(np.array(GRASP)[:, None], xb.shape + (2,)),
                               atol=1e-8)
    assert not bt.has_position_error
    assert np.ptp(np.split(tr.dec_arcsec, cut)[0]) > 100             # RA-Dec では行が傾いている


def test_direction_of_azimuth_at_transit():
    cfg = cfg_of(**{"sky_motion.start_hour_angle_h": 0.0})
    azel = T.Trajectory("p", np.array([0.0]), np.array([10.0]), np.array([3.0]), np.array([0]), 0.1, 0.1)
    out = S.azel_raster_to_sky(azel, cfg.sky_motion)
    np.testing.assert_allclose([out.ra_arcsec[0], out.dec_arcsec[0]], [-10.0, 3.0], atol=1e-6)   # 南を向くと Az+ は西


@pytest.mark.parametrize("dec, tol", [(-5.375, 0.3), (47.1953, 1.0)])
def test_positions_agree_with_exact_spherical_geometry(dec, tol):
    import run_step2c_azel_raster as R
    cfg = cfg_of(**{"sky_motion.source_dec_deg": dec, "trajectory.row_spacing_arcsec": 43.0})
    tr = T.make_trajectory(cfg)
    assert R.exact_position_error(cfg, tr, S.beam_tracks(tr, cfg)) < tol


def test_line_gap_of_parallel_lines():
    import run_step2c_azel_raster as R
    tr = T.raster(["x"], 600.0, 50.0, 0.1, 1.0, 5.0, row_spacing=12.0)
    g, _ = R.line_gaps(tr.ra_arcsec[None], tr.dec_arcsec[None], tr, 250.0, 10.0, n_query=20000)
    assert g["max"] == pytest.approx(12.0, abs=0.15) and g["median"] == pytest.approx(6.0, abs=0.2)


@pytest.mark.parametrize("over", [
    {"trajectory.pattern": "lissajous"}, {"trajectory.row_spacing_arcsec": 0.0}, {"trajectory.frame": "galactic"},
    {"multibeam.rotation.frame": "sky"}, {"multibeam.offsets_frame": "altaz"}])
def test_invalid_combinations_are_rejected(over):
    with pytest.raises(ValueError):
        cfg_of(**over)


@pytest.mark.parametrize("n_level", [4, 8])
def test_constant_sky_makes_pca_remove_the_time_mean_of_white_noise(n_level):
    """大気の一定成分があると、K = 1 の PCA は熱雑音の時間平均も引く:T_rms は sqrt(1 − Σw²) 倍"""
    import modulation_study as M
    st = M.Setup(120.0, n_level, 512, 0.9765625)
    from fmlo_sim import removal
    r = []
    for seed in range(4):
        before = st.rms(st.demod(st.noise_tod(seed, "white")), st.use)
        r.append([st.rms(st.demod(removal.pca_remove(st.noise_tod(seed, k), 1).cleaned), st.use) / before
                  for k in ("white", "white_offset")])
    white, offset = np.mean(r, 0)
    assert white == pytest.approx(1.0, abs=0.01)
    assert offset == pytest.approx(np.sqrt(1 - st.sum_w2), abs=0.025)
