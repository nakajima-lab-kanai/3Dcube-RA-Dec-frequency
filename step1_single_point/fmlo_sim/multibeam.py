"""回転するマルチビーム受信機の FMLO 観測と雑音除去(段階 2-C)

観測(パスごと):
  - ビームの位置は sky_motion.beam_tracks(配列中心 + 回転したビームの相対座標。自転・位置の誤差を含む)
  - LO の変調(シフト量)は全ビームで共通(LO は 1 つ)
  - 大気は全ビームで共通(multibeam.atmosphere_decorrelation = d で、独立な成分を混ぜられる:
    ビーム b の変動 = sqrt(1 − d²) × 共通 + d × 独立)
  - 熱雑音・装置の 1/f 雑音はビームごとに独立
  - 変調・大気・装置雑音は、記録しない時間(ラスターの折り返し)も含めた経過時間の上で連続に作り、
    記録したサンプルだけを取り出す

乱数:ビーム 0 はパス p の spawn_rngs(seed, p)(段階 2-B の scan.observe_pass と同じ)、
ビーム b は spawn_rngs(seed, p + BEAM_KEY_STRIDE × b)。そのため、回転なしの 1 ビーム・折り返し 0 の
ラスターは scan.observe_pass と同じ観測になる(tests/test_multibeam_sim.py で確認)。

雑音除去(multibeam.removal_mode):
  per_beam : ビームごとに PCA。輝線モデルは、そのパスの全ビームをまとめた地図から作って各ビームへ逆投影する(案 B)
  joint    : 全ビームのチャンネルを横に並べた (n_time × n_beams·n_ch) の行列に PCA(案 C)。大気のように
             全ビームで同時に変わる成分は 1 つの主成分にまとまり、ビームごとに違う天体の信号とは分けやすくなる
パスごとに除去し(段階 2-B と同じ)、全パス・全ビームのグリッディング結果を足し合わせる。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cube as cube_mod
from . import mapping, modulation, noise, observation, removal
from . import trajectory as traj_mod
from .config import Config, spawn_rngs

BEAM_KEY_STRIDE = 100_000


def beam_rngs(seed, pass_index, beam):
    """ビーム b・パス p の成分別の乱数生成器(ビーム 0 は段階 2-B のパスの乱数と同じ)"""
    return spawn_rngs(seed, int(pass_index) + BEAM_KEY_STRIDE * int(beam))


@dataclass
class PassObservation:
    """1 パス分の全ビームの観測。signal は正解情報(評価専用)"""

    pass_index: int
    name: str
    grid: cube_mod.FrequencyGrid
    shifts_ch: np.ndarray        # (n_time,) 全ビーム共通
    time_s: np.ndarray           # (n_time,)
    ra_arcsec: np.ndarray        # (n_beams, n_time)
    dec_arcsec: np.ndarray
    signal: list                 # ビームごとの (n_time, n_channels) [K]
    observed: list               # ビームごとの 天体 + 雑音 [K]
    atmosphere_series: np.ndarray = None   # 共通の大気の時間変動(経過時間上)[K]
    ra_assumed: np.ndarray = None          # 解析で使う位置(None なら本当の位置 ra_arcsec と同じ)
    dec_assumed: np.ndarray = None

    @property
    def n_beams(self) -> int:
        return len(self.observed)


def check_inside_sky(sky, ra, dec):
    """ビームの位置が正解キューブの範囲に入っているか(外ならわかりやすいエラー)"""
    lo_r, hi_r = sky.ra_arcsec[0], sky.ra_arcsec[-1]
    lo_d, hi_d = sky.dec_arcsec[0], sky.dec_arcsec[-1]
    if ra.min() < lo_r or ra.max() > hi_r or dec.min() < lo_d or dec.max() > hi_d:
        raise ValueError(
            f"ビームの位置 RA [{ra.min():.1f}, {ra.max():.1f}]、Dec [{dec.min():.1f}, {dec.max():.1f}] arcsec が "
            f"正解キューブの範囲 ±{hi_r:.0f} arcsec の外です。cube.half_extent_arcsec を広げてください")


def observe_pass(sky: observation.SkyCube, cfg: Config, traj: traj_mod.Trajectory, beam_ra, beam_dec,
                 pass_index: int, assumed_ra=None, assumed_dec=None) -> PassObservation:
    """パス pass_index の全ビームの FMLO 観測(天体 + 熱雑音 + 共通の大気 + 装置雑音)

    beam_ra, beam_dec は本当の位置(天体の信号を取る)。assumed_ra, assumed_dec は解析で使う位置で、
    観測には使わず reduce_pass に渡すだけ(省略すると本当の位置と同じ)。
    """
    if cfg.modulation.dead_time_s:
        raise ValueError("modulation.dead_time_s は run_multibeam_simulator.py(simulator.py)でだけ使えます")
    observation.validate_sky_cube(sky)
    grid = observation.match_frequency_grid(sky.freq_ghz, cfg.spectrometer)
    sel = traj.pass_index == pass_index
    idx = traj.sample_index[sel]
    local = idx - idx.min()
    n_el = int(local.max()) + 1            # 折り返しを含む経過サンプル数
    n_time, n_ch, dt = int(sel.sum()), grid.n_channels, traj.dt_s
    ra, dec = beam_ra[:, sel], beam_dec[:, sel]
    check_inside_sky(sky, ra, dec)
    name = f"{traj.name}_pass{pass_index}" if traj.pass_index.max() > 0 else traj.name

    rng0 = beam_rngs(cfg.seed, pass_index, 0)
    shifts = modulation.shifts_from_config(cfg.modulation, n_el, rng0["modulation"])[local]
    observation.check_modulation_band(grid, shifts)

    nz = cfg.noise
    atm = nz.atmosphere
    d = cfg.multibeam.atmosphere_decorrelation
    common = None
    if atm.enabled:
        common = noise.atmosphere_series(atm, n_el, dt, rng0["atmosphere"], grid, f"atmosphere_{name}")
        if np.ndim(common) == 2 and d > 0:
            raise ValueError("外部大気の 2 次元配列では multibeam.atmosphere_decorrelation を使えません")

    signals, observed = [], []
    for b in range(ra.shape[0]):
        rngs = rng0 if b == 0 else beam_rngs(cfg.seed, pass_index, b)
        wide = cube_mod.sample_spectra(sky.data, sky.ra_arcsec, sky.dec_arcsec, ra[b], dec[b])
        sig = modulation.modulate(wide, shifts, grid.start0, n_ch)
        del wide
        # 足す順番は NoiseComponents.total() と同じ(熱雑音 → 大気 → 装置)
        tot = np.zeros((n_time, n_ch))
        if nz.thermal.enabled:
            tot += noise.thermal_noise(n_time, n_ch, nz.thermal.tsys_k, cfg.spectrometer.channel_width_mhz * 1e6,
                                       dt, rngs["thermal"])
        if atm.enabled:
            series = common
            if d > 0:
                own = noise.atmosphere_series(atm, n_el, dt, rngs["atmosphere"], grid)
                series = np.sqrt(1.0 - d * d) * common + d * own
            tot += noise.atmosphere_tod(atm, series[local], grid, shifts)
        if nz.instrument.enabled:
            inst = noise.colored_noise_timeseries(n_el, dt, nz.instrument.alpha, nz.instrument.rms_k,
                                                  rngs["instrument"])[local]
            tot += np.repeat(inst[:, None], n_ch, axis=1)
        if nz.fm_gain.enabled:
            tot += noise.fm_gain_tod(nz.fm_gain, grid, shifts, sig + tot)
        signals.append(sig)
        observed.append(sig + tot)
    return PassObservation(pass_index, name, grid, shifts, traj.time_s[sel], ra, dec, signals, observed,
                           None if common is None or np.ndim(common) == 2 else common,
                           None if assumed_ra is None else assumed_ra[:, sel],
                           None if assumed_dec is None else assumed_dec[:, sel])


def make_map_grid(cfg, beam_ra, beam_dec) -> mapping.MapGrid:
    """全ビームの位置を含む出力グリッド(逆投影でグリッドの外を引かないよう、位置の最大を含める)"""
    pix = cfg.mapping.grid_pixel_arcsec
    c = (cfg.scan.center_ra_arcsec, cfg.scan.center_dec_arcsec)
    reach = max(np.abs(beam_ra - c[0]).max(), np.abs(beam_dec - c[1]).max(), cfg.scan.map_size_arcsec / 2.0)
    n_half = int(np.ceil(reach / pix - 1e-9))
    axis = np.arange(-n_half, n_half + 1) * pix
    return mapping.MapGrid(axis + c[0], axis + c[1], pix)


@dataclass
class PassReduction:
    gridded: mapping.GriddedCube        # 全ビームの和
    reference: mapping.GriddedCube      # 天体信号だけを同じ手順でグリッディング(評価の基準)
    iterative: removal.IterativePcaResult
    cleaned: list                       # ビームごとの X − C
    position_only: mapping.GriddedCube = None   # 天体信号だけを「解析で使う位置」でグリッディング(位置の誤差だけの影響)


def reduce_pass(obs: PassObservation, cfg: Config, map_grid: mapping.MapGrid,
                release_signal: bool = False) -> PassReduction:
    """1 パスの全ビームから雑音を除去し、出力キューブにグリッディングする(正解は使わない)

    基準(天体信号だけのグリッディング)を先に作る。release_signal = True なら、その後 obs.signal を空にして
    メモリを空ける(反復 PCA の間、天体信号の時系列を持たない)。
    """
    m, r = cfg.mapping, cfg.removal
    if r.chunk_s is not None:
        raise ValueError("removal.chunk_s は run_multibeam_simulator.py(simulator.py)でだけ使えます")
    g = obs.grid
    nb, n_ch = obs.n_beams, g.n_channels

    def geometries(ra, dec):
        return [mapping.PassGeometry(f"{obs.name}_b{b}", ra[b], dec[b], obs.shifts_ch,
                                     mapping.gridding_matrix(map_grid, ra[b], dec[b], m.kernel_fwhm_arcsec,
                                                             m.kernel_support_fwhm)) for b in range(nb)]

    def grid_signal(gs):
        return mapping.combine_weighted_mean(
            [mapping.grid_tod(s, geo.shifts_ch, g.start0, g.n_wide, geo.wmat, map_grid.shape)
             for s, geo in zip(obs.signal, gs)])

    # 基準は本当の位置で作る。雑音除去と地図作りは、解析で使う位置だけを使う
    geoms = geometries(obs.ra_arcsec, obs.dec_arcsec)
    reference = position_only = grid_signal(geoms)
    if obs.ra_assumed is not None:
        geoms = geometries(obs.ra_assumed, obs.dec_assumed)
        position_only = grid_signal(geoms)
    if release_signal:
        obs.signal.clear()
    if cfg.multibeam.removal_mode == "per_beam" or nb == 1:
        red = mapping.reduce_passes(obs.name, obs.observed, geoms, map_grid, g.start0, g.n_wide, r)
        gridded, it, cleaned = red.gridded, red.iterative, red.cleaned
    else:
        x = np.hstack(obs.observed)
        if r.method == "simple_pca":
            cleaned = np.split(removal.pca_remove(x, r.n_components, r.mean_mode).cleaned, nb, axis=1)
            it = None
        else:
            inner = mapping.scan_model_fn(geoms, map_grid, g.start0, g.n_wide, n_ch, r.cutoff_sigma,
                                          r.model_smooth_ch)

            def model_fn(cleaned_joint):
                return [np.hstack(inner(np.split(cleaned_joint[0], nb, axis=1)))]

            it = removal.iterative_pca([x], r.n_components, r.mean_mode, model_fn, r.max_iter, r.tol)
            cleaned = np.split(it.cleaned[0], nb, axis=1)
        del x
        gridded = mapping.combine_weighted_mean(
            [mapping.grid_tod(c, geo.shifts_ch, g.start0, g.n_wide, geo.wmat, map_grid.shape)
             for c, geo in zip(cleaned, geoms)])
    return PassReduction(gridded, reference, it, cleaned, position_only)
