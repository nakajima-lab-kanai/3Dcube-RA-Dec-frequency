"""段階 2-C:地球の自転(sky_motion.py)のテスト"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from fmlo_sim import multibeam, pipeline
from fmlo_sim import sky_motion as S
from fmlo_sim import trajectory as T
from fmlo_sim.config import SkyMotionConfig, config_from_dict, read_yaml

ROOT = Path(__file__).resolve().parents[1]
LAT = 35.9447
SMALL = {"scan.map_size_arcsec": 60.0, "cube.half_extent_arcsec": 110.0, "source.sigma_arcsec": 10.0,
         "spectrometer.n_channels": 512, "trajectory.total_time_s": 60.0, "coverage.region_size_arcsec": 50.0}
SKY = {"sky_motion.enabled": True, "sky_motion.source_ra_deg": 83.8, "sky_motion.source_dec_deg": 20.0,
       "sky_motion.start_hour_angle_h": -0.3}
QUIET = {"noise.thermal.enabled": False, "noise.atmosphere.enabled": False, "noise.instrument.enabled": False,
         "removal.method": "simple_pca", "removal.n_components": 0}


def cfg_of(**over):
    data = read_yaml(ROOT / "config" / "step2c_multibeam.yaml")
    data.pop("sweep")
    return config_from_dict(data, {**SMALL, **over})


def tracks_of(cfg):
    tr = T.make_trajectory(cfg)
    return tr, S.beam_tracks(tr, cfg)


# --- 座標変換 ---------------------------------------------------------------

def test_transit_and_direction_of_motion():
    az, el = S.horizontal(0.0, -5.0, LAT)
    assert az == pytest.approx(180.0) and el == pytest.approx(90.0 - LAT - 5.0)
    assert S.parallactic_angle_deg(0.0, -5.0, LAT) == pytest.approx(0.0)
    az, _ = S.horizontal(-60.0, -5.0, LAT)                    # 南中の前は東にあり、視差角は負
    assert 90 < az < 180 and S.parallactic_angle_deg(-60.0, -5.0, LAT) < 0
    # 天の北極は動かない
    np.testing.assert_allclose(S.horizontal(np.array([0.0, 80.0]), 90.0, LAT)[1], LAT)


def test_sidereal_time_matches_astropy():
    at = pytest.importorskip("astropy.time")
    from astropy.utils import iers

    iers.conf.auto_download = False      # 通信しない。平均恒星時は地球回転の表を使わないので、古い表でよい
    iers.conf.auto_max_age = None
    t = datetime(2026, 12, 22, 14, 3, 7, tzinfo=timezone.utc)
    ref = at.Time(t.replace(tzinfo=None), scale="ut1").sidereal_time("mean", "greenwich").deg
    assert S.gmst_deg(t) == pytest.approx(ref, abs=0.001)


def test_start_time_with_time_zone():
    base = dict(enabled=True, source_ra_deg=80.0)
    a = S.start_hour_angle_deg(SkyMotionConfig(**base, start_utc="2026-12-22T14:00:00"))
    b = S.start_hour_angle_deg(SkyMotionConfig(**base, start_utc="2026-12-22T23:00:00+09:00"))
    assert a == pytest.approx(b)
    # 1 恒星日後は同じ時角
    c = S.start_hour_angle_deg(SkyMotionConfig(**base, start_utc="2026-12-23T13:56:04.0905"))
    assert a == pytest.approx(c, abs=0.001)


@pytest.mark.parametrize("dec", [-5.0, 20.0, 47.0])
@pytest.mark.parametrize("h", [-50.0, -5.0, 30.0])
def test_field_angle_maps_receiver_axes_to_az_el(dec, h):
    """R(f) で回した受信機の y 軸は天頂の向き、x 軸は Az が減る向き(Az・El を数値微分して独立に確かめる)"""
    f = np.deg2rad(-S.parallactic_angle_deg(h, dec, LAT))
    eps = 1e-3                                                # deg
    az0, el0 = S.horizontal(h, dec, LAT)

    def moved(x, y):                                          # 空の上で (ΔRA cosδ, ΔDec) = eps (x, y) 動かす
        az, el = S.horizontal(h - eps * x / np.cos(np.deg2rad(dec)), dec + eps * y, LAT)
        daz = (az - az0 + 180) % 360 - 180
        return daz * np.cos(np.deg2rad(el0)) / eps, (el - el0) / eps

    np.testing.assert_allclose(moved(np.cos(f), np.sin(f)), (-1.0, 0.0), atol=1e-3)
    np.testing.assert_allclose(moved(-np.sin(f), np.cos(f)), (0.0, 1.0), atol=1e-3)


# --- ビームの位置 -----------------------------------------------------------

def test_disabled_is_identical_to_beam_positions():
    cfg = cfg_of()
    tr, k = tracks_of(cfg)
    ra, dec, th = T.beam_positions(tr, cfg.multibeam.offsets, cfg.multibeam.rotation)
    np.testing.assert_array_equal(k.ra, ra)
    np.testing.assert_array_equal(k.dec, dec)
    assert not k.has_position_error and k.geometry is None


def test_receiver_fixed_to_telescope_or_to_sky():
    fixed = {"multibeam.rotation.mode": "fixed", "multibeam.rotation.start_deg": 10.0}
    _, a = tracks_of(cfg_of(**SKY, **fixed, **{"multibeam.rotation.frame": "telescope"}))
    np.testing.assert_allclose(a.receiver_deg, 10.0)
    np.testing.assert_allclose(a.theta_deg, 10.0 + a.geometry.field_deg)
    assert abs(a.geometry.field_deg[-1] - a.geometry.field_deg[0]) > 0.3
    _, b = tracks_of(cfg_of(**SKY, **fixed))                  # frame = sky:空に対して止まる
    np.testing.assert_allclose(b.theta_deg, 10.0)
    np.testing.assert_allclose(np.diff(b.receiver_deg), -np.diff(b.geometry.field_deg))
    assert not a.has_position_error and not b.has_position_error


def test_nasmyth_adds_elevation():
    over = {**SKY, "multibeam.rotation.frame": "telescope"}
    _, c = tracks_of(cfg_of(**over))
    _, n = tracks_of(cfg_of(**over, **{"sky_motion.focal_plane": "nasmyth", "sky_motion.nasmyth_sign": -1}))
    np.testing.assert_allclose(n.geometry.field_deg - c.geometry.field_deg, -c.geometry.el_deg)


def test_ignoring_field_rotation_moves_only_off_axis_beams():
    over = {**SKY, "multibeam.rotation.frame": "telescope", "multibeam.rotation.mode": "fixed",
            "sky_motion.correct_field_rotation": False,
            "multibeam.offsets_arcsec": [[0.0, 0.0], [35.0, 0.0]]}
    _, k = tracks_of(cfg_of(**over))
    err = k.position_error_arcsec
    np.testing.assert_allclose(err[0], 0.0, atol=1e-10)       # 中心のビームはずれない
    turn = np.deg2rad(k.geometry.field_deg - k.geometry.field_deg[0])
    np.testing.assert_allclose(err[1], 2 * 35.0 * np.abs(np.sin(turn / 2)), atol=1e-9)
    assert err[1, 0] == pytest.approx(0.0, abs=1e-9) and err[1, -1] > 0.2


def test_clock_error_shift_agrees_with_az_el():
    """時計が δ 進んだ望遠鏡の向き(Az・El)を、本当の時刻で空に戻すと、計算した RA のずれになる"""
    cfg = cfg_of(**SKY, **{"sky_motion.clock_error_s": 1.0})
    tr, k = tracks_of(cfg)
    dra = (k.ra - k.ra_assumed)
    np.testing.assert_allclose(dra, -15.041 * np.cos(np.deg2rad(20.0)), rtol=1e-4)
    np.testing.assert_allclose(k.dec, k.dec_assumed)
    h_true = -0.3 * 15 + S.SIDEREAL_DEG_S * tr.time_s         # 本当の時刻での天体の時角
    h_seen = h_true - dra[0] / 3600 / np.cos(np.deg2rad(20.0))
    az, el = S.horizontal(h_seen, 20.0, LAT)
    np.testing.assert_allclose(az, k.geometry.az_deg, atol=1e-9)
    np.testing.assert_allclose(el, k.geometry.el_deg, atol=1e-9)


def test_sync_error_shifts_along_scan_direction():
    cfg = cfg_of(**SKY, **{"sky_motion.sync_error_s": 0.1, "trajectory.pattern": "raster_x",
                           "multibeam.offsets_arcsec": [[0.0, 0.0]]})
    tr, k = tracks_of(cfg)
    vx, _ = T.velocity(tr.ra_arcsec, tr.dec_arcsec, tr.time_s, tr.dt_s)
    assert set(np.sign(vx)) == {-1.0, 1.0}                    # 往復で逆向きにずれる
    np.testing.assert_allclose((k.ra_assumed - k.ra)[0], -0.1 * vx, atol=1e-9)
    np.testing.assert_allclose(np.abs(vx), 50.0)


# --- 観測・処理 -------------------------------------------------------------

def reduce_first_pass(cfg):
    sky = pipeline.make_internal_sky_cube(cfg)
    tr, k = tracks_of(cfg)
    grid = multibeam.make_map_grid(cfg, *k.all_ra_dec())
    assumed = (k.ra_assumed, k.dec_assumed) if k.has_position_error else ()
    obs = multibeam.observe_pass(sky, cfg, tr, k.ra, k.dec, 0, *assumed)
    return multibeam.reduce_pass(obs, cfg, grid)


@pytest.mark.parametrize("mode", ["per_beam", "joint"])
def test_position_error_changes_restored_map_but_not_reference(mode):
    over = {**SKY, **QUIET, "multibeam.removal_mode": mode, "multibeam.rotation.frame": "telescope"}
    good = reduce_first_pass(cfg_of(**over))
    np.testing.assert_allclose(good.gridded.data, good.reference.data, atol=1e-12, equal_nan=True)
    bad = reduce_first_pass(cfg_of(**over, **{"sky_motion.angle_error_deg": 20.0}))
    np.testing.assert_allclose(bad.gridded.data, bad.position_only.data, atol=1e-12, equal_nan=True)
    both = np.isfinite(bad.reference.data) & np.isfinite(bad.gridded.data)
    assert np.abs(bad.gridded.data - bad.reference.data)[both].max() > 0.05
    assert np.nanmax(bad.reference.data) == pytest.approx(np.nanmax(good.reference.data), rel=1e-9)


def test_run_one_measures_clock_shift(tmp_path):
    import run_step2c_multibeam as R

    cfg = cfg_of(**SKY, **QUIET, **{"sky_motion.clock_error_s": 0.5})
    m, _ = R.run_one(cfg, tmp_path, make_plots=False, log=lambda *a: None)
    dx, dy = m["position_only"]["shift_arcsec"]
    # 本当は西(−RA)を見ているのに解析は 0 とみなすので、天体は +RA にずれて見える
    assert dx == pytest.approx(0.5 * 15.041 * np.cos(np.deg2rad(20.0)), abs=0.4) and abs(dy) < 0.2
    assert m["sky_motion"]["position_error_rms_arcsec"] == pytest.approx(7.07, abs=0.02)


@pytest.mark.parametrize("error", [{"sky_motion.angle_error_deg": 20.0}, {"sky_motion.sync_error_s": 0.1}])
def test_light_position_calculation_equals_full_pipeline(error):
    import run_step2c_multibeam as M
    import run_step2c_sky_motion as R

    cfg = cfg_of(**SKY, **QUIET, **error, **{"trajectory.pattern": "basket_weave"})
    full, _ = M.run_one(cfg, None, make_plots=False, log=lambda *a: None)
    light = R.run_position_only(cfg, R.sky_moment0(cfg))
    for key in ("peak_ratio", "flux_ratio", "shape_error", "shift_arcsec"):
        np.testing.assert_allclose(light["position_only"][key], full["position_only"][key], rtol=1e-6, atol=1e-6)


# --- 設定 -------------------------------------------------------------------

def test_study_config_builds_all_cases():
    import run_step2c_sky_motion as R

    study, base = R.load_study(R.DEFAULT_CONFIG)
    for tg in study["targets"]:
        for case in [*study["receivers"], *study["errors"]]:
            cfg = config_from_dict(base, R.case_overrides(study, tg, case))
            _, k = tracks_of(cfg)
            assert k.has_position_error == (case in study["errors"])
            assert max(np.abs(k.ra).max(), np.abs(k.dec).max()) < cfg.cube.half_extent_arcsec
    assert set(study["full"]["cases"]) <= {*study["receivers"], *study["errors"]}


@pytest.mark.parametrize("over, msg", [
    ({"multibeam.rotation.frame": "telescope"}, "sky_motion.enabled"),
    ({"sky_motion.clock_error_s": 1.0}, "sky_motion.enabled"),
    ({"sky_motion.enabled": True}, "start_utc"),
    ({**SKY, "sky_motion.focal_plane": "x"}, "focal_plane"),
    ({"sky_motion.enabled": True, "sky_motion.start_utc": "きのう"}, "start_utc"),
])
def test_invalid_settings_raise(over, msg):
    with pytest.raises(ValueError, match=msg):
        cfg_of(**over)


def test_source_below_horizon_raises():
    with pytest.raises(ValueError, match="仰角"):
        tracks_of(cfg_of(**{**SKY, "sky_motion.start_hour_angle_h": 11.0}))
