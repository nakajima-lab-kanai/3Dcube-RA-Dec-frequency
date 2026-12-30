"""一連のシミュレーター(simulator.py)のテスト:これまでの multibeam.py と同じ計算になること、区画に分けたラスター"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from fmlo_sim import cube, multibeam, pipeline, simulator, sky_motion
from fmlo_sim import trajectory as T
from fmlo_sim.config import config_from_dict, read_yaml

ROOT = Path(__file__).resolve().parents[1]


def cfg_of(mode="A", **over):
    data = read_yaml(ROOT / "config" / "fmlo_simulator.yaml")
    modes, _ = data.pop("raster_modes"), data.pop("quick")
    small = {"scan.map_size_arcsec": 200.0, "source.sigma_arcsec": 30.0, "spectrometer.n_channels": 160,
             "modulation.half_width_ch": 15, "modulation.zigzag_step_ch": 10, "source.line_fwhm_kms": 20.0,
             "trajectory.row_spacing_arcsec": 25.0, "removal.model_smooth_ch": 5, "sky_motion.start_hour_angle_h": 1.0}
    return config_from_dict(data, {**modes[mode], **small, **over})


@pytest.mark.parametrize("mode, removal", [("A", "per_beam"), ("A", "joint"), ("one_azel", "per_beam")])
def test_matches_the_original_multibeam_pipeline(mode, removal):
    over = {"removal.chunk_s": None, "multibeam.removal_mode": removal, "cube.half_extent_arcsec": 240.0,
            "multibeam.atmosphere_decorrelation": 0.3, "noise.fm_gain.enabled": True,
            "modulation.dead_time_s": 0.0}
    if mode == "one_azel":
        over["trajectory.frame"] = "azel"
    cfg = cfg_of("A", **over)
    traj = T.make_trajectory(cfg)
    bt = sky_motion.beam_tracks(traj, cfg)
    mg = multibeam.make_map_grid(cfg, bt.ra, bt.dec)
    obs = multibeam.observe_pass(pipeline.make_internal_sky_cube(cfg), cfg, traj, bt.ra, bt.dec, 0)
    old = multibeam.reduce_pass(obs, cfg, mg)
    sim = simulator.Simulator(cfg, map_grid=mg, workers=2, log=lambda *a: None)
    with ThreadPoolExecutor(2) as ex:
        new_obs = sim.observe(ex)
    for b in range(4):
        np.testing.assert_allclose(new_obs[0][b], obs.observed[b], atol=2e-5)
    res = sim.run()
    assert len(res.iterations) == old.iterative.n_iter and res.converged == old.iterative.converged
    np.testing.assert_allclose(res.reference, old.reference.data, atol=1e-4)
    np.testing.assert_allclose(res.restored, old.gridded.data, atol=1e-3)
    assert np.nanmax(res.restored) > 1.0                      # 輝線が復元されている(両方 0 で一致したのではない)


def test_result_does_not_depend_on_the_number_of_workers():
    a, b = (simulator.Simulator(cfg_of("B", **{"removal.max_iter": 2}), workers=n, log=lambda *x: None).run() for n in (1, 3))
    np.testing.assert_array_equal(a.restored, b.restored)


def test_chunks_cover_every_sample_once_and_never_split_a_row_or_mix_tiles():
    cfg = cfg_of("B", **{"removal.chunk_s": 10.0})
    tr = T.make_trajectory(cfg)
    ch = simulator.make_chunks(tr, 10.0)
    assert ch[0][0] == 0 and ch[-1][1] == tr.n_time and all(a[1] == b[0] for a, b in zip(ch, ch[1:]))
    cont = T.contiguous_pairs(tr.time_s, tr.dt_s)
    assert not any(cont[a - 1] for a, _ in ch[1:])
    assert all(np.ptp(tr.pass_index[a:z]) == 0 for a, z in ch) and len(ch) > 4


def test_tiles_are_azel_rasters_around_each_tile_center():
    cfg = cfg_of("B")
    tr = T.make_trajectory(cfg)
    q = sky_motion.sky_geometry(tr.time_s, cfg.sky_motion).parallactic_deg
    c = T.tile_centers(200.0, 2)
    np.testing.assert_allclose(np.abs(c), 50.0)
    assert np.all(np.diff(tr.time_s) > 0)
    for k in range(4):
        s = tr.pass_index == k
        x, y = sky_motion.sky_to_azel_offset(tr.ra_arcsec[s] - c[k, 0], tr.dec_arcsec[s] - c[k, 1], q[s])
        assert np.abs(x).max() == pytest.approx(65.0, abs=1e-6)          # 200 / 2 × 1.3 / 2
        np.testing.assert_allclose(np.diff(np.unique(np.round(y, 6))), 25.0, atol=1e-5)


@pytest.mark.parametrize("over", [{"trajectory.tiles_per_side": 0}, {"trajectory.tile_overlap": 0.9},
                                  {"trajectory.pattern": "basket_weave"}, {"removal.chunk_s": 0.0}])
def test_invalid_settings(over):
    with pytest.raises(ValueError):
        cfg_of("B", **over)


def test_config_uses_an_anonymous_gaussian():
    text = (ROOT / "config" / "fmlo_simulator.yaml").read_text(encoding="utf-8").lower()
    assert "orion" not in text and "m51" not in text
    assert cfg_of().source.components is None


class _Stop(Exception):
    pass


def _run_until(cfg, path, n):
    """反復 n の記録が出たところで止める(接続が切れたときの代わり)"""
    def log(msg):
        if f"反復 {n}:" in msg:
            raise _Stop
    with pytest.raises(_Stop):
        simulator.Simulator(cfg, workers=2, log=log, checkpoint=path).run()


def test_resumed_run_gives_exactly_the_same_result(tmp_path):
    cfg, path = cfg_of("B", **{"removal.max_iter": 5, "removal.tol": 1e-9}), tmp_path / "c.npz"
    whole = simulator.Simulator(cfg, workers=2, log=lambda *a: None).run()
    _run_until(cfg, path, 4)                                  # 反復 3 までが保存されている
    sim = simulator.Simulator(cfg, workers=2, log=lambda *a: None, checkpoint=path)
    res = sim.run()
    assert len(sim.resumed_history) == 3 and len(res.iterations) == len(whole.iterations) == 5
    np.testing.assert_array_equal(res.restored, whole.restored)
    assert [h["rel_change"] for h in res.iterations] == [h["rel_change"] for h in whole.iterations]


@pytest.mark.parametrize("broken", [False, True])
def test_checkpoint_of_other_settings_or_broken_file_is_not_used(tmp_path, broken):
    path, over = tmp_path / "c.npz", {"removal.max_iter": 3, "removal.tol": 1e-9}
    _run_until(cfg_of("A", **over), path, 3)
    cfg = cfg_of("A", **over) if broken else cfg_of("A", **{**over, "source.peak_k": 2.0})
    if broken:
        path.write_bytes(path.read_bytes()[:200])
    sim = simulator.Simulator(cfg, workers=2, log=lambda *a: None, checkpoint=path)
    assert len(sim.run().iterations) == 3 and sim.resumed_history == []
