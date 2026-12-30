"""比べる相手:従来の OTF(LO を固定し、OFF 点を引く)をマルチビームで観測する

FMLO(simulator.Simulator)と、天体・受信機(ビームの配置)・走査の速さ・行間隔・雑音の模型・出力の地図を同じにして、
観測のしかたと処理だけを変える:
  - LO は変調しない。otf.off_interval_rows 行ごとに望遠鏡を OFF 点へ動かし(片道 off_transition_s)、off_integration_s 秒観測する
  - 行は RA に平行。長い行は途中で大気が変わるので、otf.tile_size_arcsec 以下の区画に分ける
    (論文 §5.3.3:1 度四方の従来 OTF は 20' 四方の 9 区画に分ける必要がある)
  - 1 晩に max_hours_per_night まで。どの晩も、まん中で南中するように観測する(区画の途中では晩をまたがない)
  - 処理は ON − OFF(前後の OFF を時間で補間)→ 輝線のないチャンネルで多項式ベースラインを引く。otf.py と同じ式

OFF のスペクトルは時間平均しか使わないので、平均した値を直接作る(熱雑音は σ / √n。1 点ずつ作って平均するのと同じ分布)。
簡略化:OFF 点に天体の放射はない。強度の較正はしない(加算的な K 単位のまま)。
"""
from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import evaluation, mapping, modulation, noise, sky_motion
from . import trajectory as traj_mod
from .multibeam import beam_rngs
from .otf import OTF_PASS_INDEX_OFFSET, polynomial_baseline
from .simulator import SimulationResult, Simulator, bounded_map


def _join(items):
    """同じ dataclass を時間方向(最後の軸)につなぐ"""
    first = items[0]
    if first is None:
        return None
    return type(first)(*(np.concatenate([getattr(i, f.name) for i in items], axis=-1) for f in dataclasses.fields(first)))


class OtfSimulator(Simulator):
    """時刻・サンプル番号は、全部の晩をつないだ通し番号(晩の間の待ち時間は数えない)"""

    def _make_tracks(self):
        cfg, o, sc, dt = self.cfg, self.cfg.otf, self.cfg.scan, self.cfg.modulation.dt_s
        n_side = 1 if o.tile_size_arcsec is None else max(1, int(np.ceil(sc.map_size_arcsec / o.tile_size_arcsec - 1e-9)))
        _, along, cross, _, n_rows, _ = traj_mod.raster_segment(
            "x", sc.map_size_arcsec / n_side, sc.scan_speed_arcsec_s, dt, 1.0, 0.0,
            row_spacing=cfg.trajectory.row_spacing_arcsec)
        n_row = along.size // n_rows                                    # 1 行のサンプル数
        n_off, n_move, n_turn = (int(round(t / dt)) for t in
                                 (o.off_integration_s, o.off_transition_s, cfg.trajectory.turnaround_s))
        n_off = max(1, n_off)
        groups = [range(g, min(g + o.off_interval_rows, n_rows)) for g in range(0, n_rows, o.off_interval_rows)]
        n_tile = sum(2 * n_move + n_off + len(g) * n_row + (len(g) - 1) * n_turn for g in groups)
        centers = traj_mod.tile_centers(sc.map_size_arcsec, n_side) + [sc.center_ra_arcsec, sc.center_dec_arcsec]
        per_night = max(1, int((o.max_hours_per_night * 3600 / dt - n_off) // n_tile))
        nights = np.array_split(np.arange(len(centers)), int(np.ceil(len(centers) / per_night)))

        self.off_start, t0, parts, tracks = [], 0, [], []
        for tiles in nights:
            t, index = 0, []
            self.off_start.append(t0)
            t += n_off
            for _ in tiles:
                for g in groups:
                    t += n_move
                    for k, _row in enumerate(g):
                        t += n_turn if k else 0
                        index.append(t + np.arange(n_row))
                        t += n_row
                    t += n_move
                    self.off_start.append(t0 + t)
                    t += n_off
            index = np.concatenate(index)
            ra = np.concatenate([along + centers[k, 0] for k in tiles])
            dec = np.concatenate([cross + centers[k, 1] for k in tiles])
            tile = np.repeat(tiles, along.size)
            sm = dataclasses.replace(cfg.sky_motion, start_utc=None,
                                     start_hour_angle_h=-t * dt / 2 * sky_motion.SIDEREAL_DEG_S / 15.0)
            night = traj_mod.Trajectory("otf", index * dt, ra, dec, tile, t * dt, dt)
            tracks.append(sky_motion.beam_tracks(night, dataclasses.replace(cfg, sky_motion=sm)))
            parts.append((index + t0, ra, dec, tile))
            t0 += t
        self.n_nights, self.n_off, self.n_el = len(nights), n_off, t0
        self.off_start = np.array(self.off_start)
        index, ra, dec, tile = (np.concatenate(p) for p in zip(*parts))
        geo = _join([b.geometry for b in tracks])
        b_ra, b_dec, theta = (np.concatenate([getattr(b, k) for b in tracks], axis=-1) for k in ("ra", "dec", "theta_deg"))
        if any(b.has_position_error for b in tracks):                   # Simulator.__init__ がエラーにする
            return traj_mod.Trajectory("otf", index * dt, ra, dec, tile, t0 * dt, dt), tracks[0]
        joined = sky_motion.BeamTracks(b_ra, b_dec, theta, b_ra, b_dec, theta, None, geo)
        return traj_mod.Trajectory("otf", index * dt, ra, dec, tile, t0 * dt, dt), joined

    def _make_shifts(self):
        # FMLO と同じ周波数の範囲で評価するため、FMLO がどの段でも観測する範囲を控えておく
        g = self.grid
        lv = np.unique(modulation.shifts_from_config(self.cfg.modulation, 20000, np.random.default_rng(0)))
        self.fmlo_coverage = np.zeros(g.n_wide, dtype=bool)
        self.fmlo_coverage[g.start0 + lv.max():g.start0 + lv.min() + g.n_channels] = True
        return np.zeros(self.traj.n_time, dtype=int)

    @property
    def integration_s(self):
        return self.cfg.modulation.dt_s                                 # LO を切り替えないので、休みがない

    @property
    def tsys_k(self):
        return self.cfg.otf.tsys_k or self.cfg.noise.thermal.tsys_k

    def full_coverage(self):
        return super().full_coverage() & self.fmlo_coverage

    def off_weights(self, idx):
        """ON のサンプル番号 → 前後の OFF の番号と、後ろの OFF の重み"""
        mid = self.off_start + (self.n_off - 1) / 2.0
        b0 = np.searchsorted(self.off_start, idx) - 1
        w = (idx - mid[b0]) / (mid[b0 + 1] - mid[b0])
        return b0, (w >= 0.5).astype(float) if self.cfg.otf.off_interpolation == "nearest" else w

    def _additive(self, series, inst, thermal, shape_n):
        """天体以外の成分(ON のサンプル、または平均した OFF)(shape_n, n_channels)"""
        x = np.zeros((shape_n, self.grid.n_channels))
        if thermal is not None:
            x += thermal
        if series is not None:
            x += noise.atmosphere_tod(self.cfg.noise.atmosphere, series, self.grid, np.zeros(shape_n, dtype=int))
        if inst is not None:
            x += inst[:, None]
        return x

    def run(self) -> SimulationResult:
        cfg, g, nz, dt, log = self.cfg, self.grid, self.cfg.noise, self.traj.dt_s, self.log
        log(f"  走査:{self.traj.n_time} サンプル × {self.n_beams} ビーム × {g.n_channels} ch、"
            f"{self.traj.elapsed_s / 3600:.2f} 時間の観測({self.n_nights} 晩)、OFF 点 {self.off_start.size} 回")
        sig = noise.radiometer_sigma_k(self.tsys_k, cfg.spectrometer.channel_width_mhz * 1e6, dt) if nz.thermal.enabled else 0.0
        gain = nz.fm_gain if nz.fm_gain.enabled else None
        on_idx, off_idx = self.traj.sample_index, self.off_start[:, None] + np.arange(self.n_off)
        zeros = np.zeros(self.off_start.size, dtype=int)
        d, rng0 = cfg.multibeam.atmosphere_decorrelation, beam_rngs(cfg.seed, OTF_PASS_INDEX_OFFSET, 0)
        common = noise.atmosphere_series(nz.atmosphere, self.n_el, dt, rng0["atmosphere"], g) if nz.atmosphere.enabled else None

        def prepare(b):
            """ビーム b の大気・装置の時系列(ON の分)と、OFF のスペクトル"""
            rngs = rng0 if b == 0 else beam_rngs(cfg.seed, OTF_PASS_INDEX_OFFSET, b)
            series = common
            if common is not None and d > 0:
                series = np.sqrt(1.0 - d * d) * common + d * noise.atmosphere_series(nz.atmosphere, self.n_el, dt, rngs["atmosphere"], g)
            inst = noise.colored_noise_timeseries(self.n_el, dt, nz.instrument.alpha, nz.instrument.rms_k,
                                                  rngs["instrument"]) if nz.instrument.enabled else None
            off = self._additive(None if series is None else series[off_idx].mean(axis=1),
                                 None if inst is None else inst[off_idx].mean(axis=1),
                                 rngs["thermal"].normal(0.0, sig / np.sqrt(self.n_off), (self.off_start.size, g.n_channels)),
                                 self.off_start.size)
            if gain is not None:
                off += noise.fm_gain_tod(gain, g, zeros, off)
            return None if series is None else series[on_idx], None if inst is None else inst[on_idx], off

        free = evaluation.line_masks(g.freq_ghz, cfg.source.center_freq_ghz, cfg.source.line_fwhm_kms,
                                     cfg.evaluation.line_free_n_fwhm)[1][g.start0:g.start0 + g.n_channels]
        src = cfg.source
        t = int(np.argmin(np.hypot(self.tracks.ra[0] - src.center_ra_arcsec, self.tracks.dec[0] - src.center_dec_arcsec)))
        snap = next(c for c, (a, z) in enumerate(self.chunks) if a <= t < z)
        snapshot = {}
        with ThreadPoolExecutor(self.workers) as ex:
            self.prepare_geometry(ex)
            beams = list(ex.map(prepare, range(self.n_beams)))
            log("  観測と処理:ON − OFF → ベースラインを引く → 地図")

            def work(c):
                a, z = self.chunks[c]
                b0, w1 = self.off_weights(on_idx[a:z])
                out = []
                for b, (series, inst, off) in enumerate(beams):
                    s = self.signal_tod(c, b)
                    rng = np.random.default_rng([cfg.seed, OTF_PASS_INDEX_OFFSET, b, c])     # 区切りごとに独立(並列でも同じ値)
                    x = s + self._additive(None if series is None else series[a:z], None if inst is None else inst[a:z],
                                           rng.normal(0.0, sig, s.shape), z - a)
                    if gain is not None:
                        x += noise.fm_gain_tod(gain, g, np.zeros(z - a, dtype=int), x)
                    y = x - ((1.0 - w1)[:, None] * off[b0] + w1[:, None] * off[b0 + 1])
                    y = polynomial_baseline(y, free, cfg.otf.baseline_order)[0]
                    if c == snap and b == 0:
                        snapshot.update(time_s=self.traj.time_s[a:z], signal=s, observed=x, cleaned=y, shifts_ch=self.shifts[a:z])
                    gc = self.geo[c][b]
                    out.append((gc.pixels, self._grid_beam(gc, y), self._grid_beam(gc, s)))
                return out

            num, ref = (np.zeros((self.n_pix, g.n_wide), dtype=np.float32) for _ in range(2))
            for parts in bounded_map(ex, work, range(len(self.chunks)), self.workers + 2):
                for pix, v, r in parts:
                    num[pix] += v
                    ref[pix] += r
        return SimulationResult(self.map_grid, g.freq_ghz, self._to_cube(num), self._to_cube(ref),
                                self.thermal_map(), [], True, snapshot)


def compare(fmlo, otf, m_fmlo, m_otf):
    """FMLO と従来 OTF の地図を比べる。fmlo / otf は積分強度・雑音の地図(cube.npz と同じ名前)

    T_rms の比(FMLO ÷ OTF)を 2 つに分ける。雑音は天体を見た時間の平方根に反比例するとして、時間をそろえる:
      (A) 天体を見る時間の増加         : sqrt(η_OTF / η_FMLO)。η = 天体を見た時間 ÷ 総観測時間
      (B) OFF の引き算の雑音の回避     : 天体を見た時間をそろえたときの T_rms の比
      A × B = 総観測時間をそろえたときの T_rms の比
    傾きは論文 Fig. 13 と同じく、両方の誤差を考えた直線の当てはめ(横軸 OTF、縦軸 FMLO)。画素は雑音のない基準で選ぶ
    傾きは、全体が一定量だけ低くても 1 のままなので、切片(ピークに対する割合)と輝線の量の比も必ず一緒に見る
    """
    x, y, ref = otf["mom0_restored"], fmlo["mom0_restored"], fmlo["mom0_reference"]
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(ref) & np.isfinite(otf["mom0_reference"])
    bright = ok & (ref >= 0.1 * np.nanmax(ref))
    fit = evaluation.deming_fit(x[bright], y[bright], m_otf["t_rms_k"], m_fmlo["t_rms_k"]) \
        if m_otf["t_rms_k"] > 1e-9 else evaluation.deming_fit(x[bright], y[bright], 0.0, 1.0)
    ratio = m_fmlo["t_rms_k"] / m_otf["t_rms_k"] if m_otf["t_rms_k"] > 0 else None
    on_f, on_o = m_fmlo["on_source_time_h"], m_otf["on_source_time_h"]
    a = float(np.sqrt((on_o / m_otf["observing_time_h"]) / (on_f / m_fmlo["observing_time_h"])))
    b = None if ratio is None else float(ratio * np.sqrt(on_f / on_o))
    return {"slope_vs_otf": fit["a"], "slope_vs_otf_err": fit["a_err"],
            "offset_vs_otf_frac_of_peak": None if fit["b"] is None else float(fit["b"] / np.nanmax(ref)),
            "line_flux_vs_otf": float(y[bright].sum() / x[bright].sum()),
            "slope_vs_otf_within_5_percent": bool(fit["a"] is not None and abs(fit["a"] - 1) <= 0.05),
            "t_rms_ratio": ratio, "ratio_a_on_source_time": a, "ratio_b_same_on_source_time": b,
            "ratio_same_total_time": None if b is None else a * b}, {"bright": bright}
