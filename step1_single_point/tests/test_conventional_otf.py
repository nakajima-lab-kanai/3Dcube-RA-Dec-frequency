"""従来 OTF(OFF 点あり)のマルチビーム版と、FMLO との比較のテスト"""
import numpy as np
import pytest

from fmlo_sim import conventional_otf as C
from fmlo_sim import noise, simulator
from test_simulator_bigmap import cfg_of

QUIET = {"noise.thermal.enabled": False, "noise.atmosphere.enabled": False, "noise.instrument.enabled": False}


def otf_sim(workers=2, **over):
    base = {"otf.tile_size_arcsec": 100.0, "otf.off_integration_s": 4.0, "otf.off_transition_s": 1.0}
    return C.OtfSimulator(cfg_of("A", **{**base, **over}), workers=workers, log=lambda *a: None)


def test_every_row_is_between_two_off_points_and_time_adds_up():
    s = otf_sim(**{"otf.off_interval_rows": 2, "otf.max_hours_per_night": 0.03})
    idx = s.traj.sample_index
    assert np.all(np.diff(idx) > 0) and s.n_nights > 1
    off = (s.off_start[:, None] + np.arange(s.n_off)).ravel()
    assert not np.intersect1d(idx, off).size                         # ON と OFF は重ならない
    b0, w = s.off_weights(idx)
    assert np.all((w > 0) & (w < 1)) and np.all(idx > s.off_start[b0]) and np.all(idx < s.off_start[b0 + 1])
    # 100" の区画は 5 行(間隔 25")、1 行 21 サンプル。2 行ごとなら 3 組
    tile = 3 * (10 + 10 + 40) + 5 * 21 + 2 * 50
    assert s.traj.n_time == 4 * 5 * 21
    assert s.traj.elapsed_s == pytest.approx((4 * tile + s.n_nights * 40) * 0.1)
    # どの晩も、まん中で南中する
    h = s.tracks.geometry.hour_angle_deg
    night = np.searchsorted(np.flatnonzero(np.diff(h) < 0) + 1, np.arange(h.size), side="right")
    assert np.unique(night).size == s.n_nights
    for k in range(s.n_nights):
        assert abs(h[night == k].min() + h[night == k].max()) < 0.03


def test_noise_free_otf_map_equals_the_reference():
    r = otf_sim(**{**QUIET, "otf.baseline_order": -1}).run()
    np.testing.assert_allclose(r.restored, r.reference, atol=1e-6)
    assert np.nanmax(r.restored) > 1.0


def test_constant_and_linearly_drifting_sky_is_subtracted(monkeypatch):
    monkeypatch.setattr(noise, "atmosphere_series", lambda atm, n, dt, rng, grid, key=None: 0.01 * np.arange(n) * dt)
    r = otf_sim(**{**QUIET, "noise.atmosphere.enabled": True, "otf.baseline_order": -1}).run()
    np.testing.assert_allclose(r.restored, r.reference, atol=2e-4)


def test_off_noise_adds_in_inverse_proportion_to_the_off_time():
    """OFF が十分長ければ ON だけの熱雑音になり、加わる分散は OFF の時間に反比例する"""
    over = {"noise.atmosphere.enabled": False, "noise.instrument.enabled": False, "otf.baseline_order": -1}

    def alpha(t):
        s = otf_sim(**over, **{"otf.off_integration_s": t})
        m, _ = simulator.evaluate(s, s.run())
        return m["t_rms_k"] / m["t_rms_thermal_only_k"]

    long, a, b = alpha(400.0), alpha(0.4), alpha(0.2)
    assert long == pytest.approx(1.0, abs=0.04) and b > a > long
    assert ((b / long) ** 2 - 1) / ((a / long) ** 2 - 1) == pytest.approx(2.0, rel=0.2)


def test_result_does_not_depend_on_the_number_of_workers():
    a, b = (otf_sim(n).run() for n in (1, 3))
    np.testing.assert_array_equal(a.restored, b.restored)


def test_lo_dead_time_raises_the_fmlo_noise_only():
    over = {"noise.atmosphere.enabled": False, "noise.instrument.enabled": False, "removal.method": "none"}
    try:
        cfg_of("A", **over)
    except ValueError:
        over.pop("removal.method")
    a, b = (simulator.Simulator(cfg_of("A", **over, **{"modulation.dead_time_s": d}), log=lambda *x: None) for d in (0.0, 0.008))
    assert b.on_source_s == pytest.approx(0.92 * a.on_source_s) and b.traj.elapsed_s == a.traj.elapsed_s
    o = otf_sim(**{"modulation.dead_time_s": 0.008})
    assert o.on_source_s == pytest.approx(o.traj.recorded_s)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:
        sa, sb = (np.std(np.diff(s.observe(ex)[0][0][:, :40], axis=1)) for s in (a, b))
    assert sb / sa == pytest.approx(1 / np.sqrt(0.92), rel=0.02)


def test_comparison_splits_the_noise_ratio_into_a_and_b():
    rng = np.random.default_rng(1)
    ref = np.linspace(0, 100, 10000).reshape(100, 100)
    maps = lambda k, s: {"mom0_reference": ref, "mom0_restored": k * ref + rng.normal(0, s, ref.shape)}
    mf = {"t_rms_k": 0.12, "on_source_time_h": 5.0, "observing_time_h": 6.0}
    mo = {"t_rms_k": 0.10, "on_source_time_h": 5.0, "observing_time_h": 15.0}
    c, _ = C.compare(maps(1.03, 1.2), maps(1.0, 1.0), mf, mo)
    assert c["slope_vs_otf"] == pytest.approx(1.03, abs=0.01) and c["slope_vs_otf_within_5_percent"]
    assert c["ratio_a_on_source_time"] == pytest.approx(np.sqrt(6 / 15)) and c["ratio_b_same_on_source_time"] == pytest.approx(1.2)
    assert c["ratio_same_total_time"] == pytest.approx(1.2 * np.sqrt(6 / 15))
    assert not C.compare(maps(0.9, 1.2), maps(1.0, 1.0), mf, mo)[0]["slope_vs_otf_within_5_percent"]


def test_comparison_shows_a_constant_deficit_that_the_slope_does_not():
    ref = np.linspace(0, 100, 10000).reshape(100, 100)
    m = {"t_rms_k": 0.1, "on_source_time_h": 5.0, "observing_time_h": 6.0}
    c, _ = C.compare({"mom0_reference": ref, "mom0_restored": ref - 5.0}, {"mom0_reference": ref, "mom0_restored": ref}, m, m)
    assert c["slope_vs_otf"] == pytest.approx(1.0) and c["offset_vs_otf_frac_of_peak"] == pytest.approx(-0.05)
    assert c["line_flux_vs_otf"] == pytest.approx(1 - 5 / 55, abs=1e-3)


@pytest.mark.parametrize("over", [{"otf.tile_size_arcsec": 0.0}, {"otf.max_hours_per_night": 0.0},
                                  {"otf.off_transition_s": -1.0}, {"modulation.dead_time_s": 0.1}])
def test_invalid_settings(over):
    with pytest.raises(ValueError):
        cfg_of("A", **over)
