"""マルチビーム + FMLO + OTF の一連のシミュレーション(広い地図用)

  1. 天体   : ガウシアン(ビームで畳み込んだ空間分布 × スペクトル)
  2. 走査   : trajectory(ラスター。RA に平行 / Az-El に平行・区画に分けて重ねる)と、自転・4 ビームの位置
  3. 観測   : LO の変調 + 熱雑音 + 全ビーム共通の大気 + 装置の雑音(+ 周波数で変わる利得)
  4. 除去   : 時系列を removal.chunk_s ごとに区切った反復 PCA。輝線モデルは全ビーム・全時間の地図から作る
  5. 地図   : 復調してグリッディングした 3D キューブ(RA × Dec × 周波数)
  6. 評価   : 雑音のない同じ手順の地図(基準)と比べる

multibeam.py と同じ計算を、広い地図でもメモリに入るように組み直したもの(tests/test_simulator_bigmap.py で一致を確認)。
  - 天体は空間分布とスペクトルの積なので、キューブを持たずに各時刻のスペクトルを作る(キューブから取り出すのと同じ値)
  - 重み Σ w W は変調の段ごとに持つ(段の中では、観測した周波数の範囲が同じ)
  - 出力の画素は scan の領域だけ。領域の外のサンプルは、輝線モデルを 0 とみなす
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cube as cube_mod
from . import evaluation, mapping, modulation, noise, removal, sky_motion
from . import trajectory as traj_mod
from .multibeam import beam_rngs
from .units import freq_width_to_velocity_width, fwhm_to_sigma, velocity_width_to_freq_width

SIGMA_MAX_SAMPLES = 20_000_000       # 雑音の見積もり(MAD)に使うサンプル数の上限。超えたら等間隔に間引く


def bounded_map(ex, fn, items, window):
    """順番を保った並列 map。先に計算しておく数を window に抑える(結果でメモリを使い切らないため)"""
    q = deque()
    for it in items:
        q.append(ex.submit(fn, it))
        if len(q) >= window:
            yield q.popleft().result()
    while q:
        yield q.popleft().result()


def make_chunks(traj, chunk_s):
    """時系列を区切る。行の途中と区画(pass_index)の途中では切らない。Returns [(先頭, 末尾の次), ...]"""
    n = traj.n_time
    if chunk_s is None:
        return [(0, n)]
    cut = np.flatnonzero(~traj_mod.contiguous_pairs(traj.time_s, traj.dt_s) | (np.diff(traj.pass_index) != 0)) + 1
    edges = np.r_[0, cut, n]
    per = max(1, int(round(chunk_s / (np.median(np.diff(edges)) * traj.dt_s))))
    out = []
    for p in np.unique(traj.pass_index):
        e = edges[(edges[:-1] < n).nonzero()[0]]
        first = e[traj.pass_index[e] == p]
        end = int(np.flatnonzero(traj.pass_index == p)[-1]) + 1
        starts = list(first[::per])
        if len(starts) > 1 and (len(first) % per) and (len(first) % per) < per / 2:
            starts.pop()                             # 半端な行は前のまとまりに入れる
        out += [(int(a), int(b)) for a, b in zip(starts, starts[1:] + [end])]
    return out


@dataclass
class BeamChunk:
    """1 区切り・1 ビーム分の位置の情報"""

    pixels: np.ndarray            # 重みが入る出力画素(平らな添字)
    level_idx: list               # 変調の段ごとのサンプル番号
    level_w: list                 # 段ごとの重み (n_pixels × サンプル数) の疎行列
    inside: np.ndarray            # 出力の領域に入るサンプル
    interp: object                # 出力キューブ → 各サンプルのバイリニア補間(inside のサンプルだけ)


@dataclass
class SimulationResult:
    map_grid: mapping.MapGrid
    freq_ghz: np.ndarray
    restored: np.ndarray          # (n_ra, n_dec, n_wide) [K]。データのない画素は NaN
    reference: np.ndarray         # 雑音も除去もない同じ手順の地図 [K]
    thermal_map_k: np.ndarray     # 熱雑音だけで決まる画素ごとの雑音の理論値 [K](全部の段で観測した周波数)
    iterations: list              # 反復ごとの記録
    converged: bool
    snapshot: dict = field(default_factory=dict)


def fingerprint(cfg):
    """設定とコードの指紋。途中経過や完成した結果が、いまの条件のものかを確かめるのに使う"""
    h = hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode())
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


class Simulator:
    """checkpoint にファイル名を渡すと、反復ごとに輝線モデルを保存し、次に同じ条件で実行したとき続きから始める"""

    def __init__(self, cfg, map_grid=None, workers=1, log=print, checkpoint=None):
        self.cfg, self.workers, self.log = cfg, max(1, int(workers)), log
        self.checkpoint = None if checkpoint is None else Path(checkpoint)
        self.resumed_history = []                         # 再開したとき、前回までの反復の記録
        self.grid = g = cube_mod.make_frequency_grid(cfg)
        self.traj, self.tracks = self._make_tracks()
        if self.tracks.has_position_error:
            raise ValueError("位置の誤差(sky_motion の *_error_*)は run_step2c_multibeam.py でだけ使えます")
        self.map_grid = map_grid or mapping.make_map_grid(cfg)
        self.n_pix = int(np.prod(self.map_grid.shape))
        self.n_beams = cfg.multibeam.n_beams
        self.shifts = self._make_shifts()
        self.levels = np.unique(self.shifts)
        self.windows = np.zeros((self.levels.size, g.n_wide), dtype=np.float32)
        for i, s in enumerate(self.levels):
            self.windows[i, g.start0 + s:g.start0 + s + g.n_channels] = 1.0
        self.chunks = make_chunks(self.traj, cfg.removal.chunk_s)
        self._make_source()

    def _make_tracks(self):
        traj = traj_mod.make_trajectory(self.cfg)
        self.n_el = int(traj.sample_index.max()) + 1      # 折り返しも含むサンプル数
        return traj, sky_motion.beam_tracks(traj, self.cfg)

    def _make_shifts(self):
        return modulation.shifts_from_config(self.cfg.modulation, self.n_el,
                                             beam_rngs(self.cfg.seed, 0, 0)["modulation"])[self.traj.sample_index]

    @property
    def integration_s(self):
        """1 サンプルで実際に積分する時間 [s](LO を切り替えている間は観測できない)"""
        return self.cfg.modulation.dt_s - self.cfg.modulation.dead_time_s

    @property
    def tsys_k(self):
        return self.cfg.noise.thermal.tsys_k

    @property
    def on_source_s(self):
        return self.traj.n_time * self.integration_s

    def thermal_map(self):
        """天体を見た時間の熱雑音だけで決まる、画素ごとの雑音の理論値 [K](全部の段で観測した周波数)"""
        sig = noise.radiometer_sigma_k(self.tsys_k, self.cfg.spectrometer.channel_width_mhz * 1e6, self.integration_s) \
            if self.cfg.noise.thermal.enabled else 0.0
        den, den2 = self.den.sum(1), self.den2.sum(1)
        out = np.full(self.n_pix, np.nan)
        np.divide(sig * np.sqrt(den2), den, out=out, where=den > 0)
        return out.reshape(self.map_grid.shape)

    # ---- 1. 天体 ----------------------------------------------------------
    def _make_source(self):
        cfg, src, g = self.cfg, self.cfg.source, self.grid
        if src.components:
            raise ValueError("このシミュレーターの天体はガウシアン 1 つです(source.components は使えません)")
        pix = cfg.cube.pixel_arcsec
        reach = max(np.abs(self.tracks.ra).max(), np.abs(self.tracks.dec).max(),
                    np.abs(self.map_grid.ra_arcsec).max(), np.abs(self.map_grid.dec_arcsec).max())
        n = int(np.ceil(reach / pix)) + 1
        self.sky_axis = ax = np.arange(-n, n + 1) * pix
        sp = np.outer(np.exp(-0.5 * ((ax - src.center_ra_arcsec) / src.sigma_arcsec) ** 2),
                      np.exp(-0.5 * ((ax - src.center_dec_arcsec) / src.sigma_arcsec) ** 2)) * src.peak_k
        if cfg.telescope.beam_convolve:
            sp = cube_mod.convolve_beam(sp[:, :, None], pix, cfg.telescope.beam_fwhm_arcsec)[:, :, 0]
        self.sky_map = sp                                  # (n, n) 輝線中心の輝度温度 [K]
        sf = fwhm_to_sigma(velocity_width_to_freq_width(src.line_fwhm_kms, src.center_freq_ghz))
        self.profile = np.exp(-0.5 * ((g.freq_ghz - src.center_freq_ghz) / sf) ** 2)

    def sky_at(self, ra, dec):
        """各位置の輝線中心の輝度温度 [K](正解の地図のバイリニア補間)"""
        return cube_mod.bilinear_matrix(self.sky_axis, self.sky_axis, ra, dec) @ self.sky_map.ravel()

    def signal_tod(self, c, b):
        a, z = self.chunks[c]
        amp = self.sky_at(self.tracks.ra[b, a:z], self.tracks.dec[b, a:z])
        return amp[:, None] * modulation.modulate(self.profile, self.shifts[a:z], self.grid.start0, self.grid.n_channels)

    # ---- 3. 観測 ----------------------------------------------------------
    def observe(self, ex):
        """全ビームの時系列(天体 + 雑音)を作る。乱数は multibeam.observe_pass と同じ順に使う"""
        cfg, g, nz, dt = self.cfg, self.grid, self.cfg.noise, self.traj.dt_s
        idx, d = self.traj.sample_index, cfg.multibeam.atmosphere_decorrelation
        rng0 = beam_rngs(cfg.seed, 0, 0)                  # 毎回作り直す(何回呼んでも同じ観測になる)
        common = noise.atmosphere_series(nz.atmosphere, self.n_el, dt, rng0["atmosphere"], g) \
            if nz.atmosphere.enabled else None

        def one_beam(b):
            rngs = rng0 if b == 0 else beam_rngs(cfg.seed, 0, b)
            series = common
            if common is not None and d > 0:
                own = noise.atmosphere_series(nz.atmosphere, self.n_el, dt, rngs["atmosphere"], g)
                series = np.sqrt(1.0 - d * d) * common + d * own
            inst = noise.colored_noise_timeseries(self.n_el, dt, nz.instrument.alpha, nz.instrument.rms_k,
                                                  rngs["instrument"]) if nz.instrument.enabled else None
            out = []
            for c, (a, z) in enumerate(self.chunks):
                x = self.signal_tod(c, b)
                if nz.thermal.enabled:
                    x += noise.thermal_noise(z - a, g.n_channels, nz.thermal.tsys_k,
                                             cfg.spectrometer.channel_width_mhz * 1e6, self.integration_s, rngs["thermal"])
                if series is not None:
                    x += noise.atmosphere_tod(nz.atmosphere, series[idx[a:z]], g, self.shifts[a:z])
                if inst is not None:
                    x += inst[idx[a:z]][:, None]
                if nz.fm_gain.enabled:
                    x += noise.fm_gain_tod(nz.fm_gain, g, self.shifts[a:z], x)
                out.append(x.astype(np.float32))
            return out

        by_beam = list(ex.map(one_beam, range(self.n_beams)))
        return [[by_beam[b][c] for b in range(self.n_beams)] for c in range(len(self.chunks))]

    # ---- 5. 地図 ----------------------------------------------------------
    def _geometry(self, cb):
        c, b = cb
        a, z = self.chunks[c]
        m, mg = self.cfg.mapping, self.map_grid
        ra, dec = self.tracks.ra[b, a:z], self.tracks.dec[b, a:z]
        w = mapping.gridding_matrix(mg, ra, dec, m.kernel_fwhm_arcsec, m.kernel_support_fwhm)
        pixels = np.flatnonzero(np.diff(w.indptr))
        w = w[pixels].tocsc()
        level_idx = [np.flatnonzero(self.shifts[a:z] == s) for s in self.levels]
        inside = np.flatnonzero((ra >= mg.ra_arcsec[0]) & (ra <= mg.ra_arcsec[-1])
                                & (dec >= mg.dec_arcsec[0]) & (dec <= mg.dec_arcsec[-1]))
        interp = cube_mod.bilinear_matrix(mg.ra_arcsec, mg.dec_arcsec, ra[inside], dec[inside]) if inside.size else None
        return BeamChunk(pixels, level_idx, [w[:, i].tocsr() for i in level_idx], inside, interp)

    def prepare_geometry(self, ex):
        cbs = [(c, b) for c in range(len(self.chunks)) for b in range(self.n_beams)]
        geo = list(ex.map(self._geometry, cbs))
        self.geo = [geo[c * self.n_beams:(c + 1) * self.n_beams] for c in range(len(self.chunks))]
        self.den = np.zeros((self.n_pix, self.levels.size))       # Σ w(段ごと)
        self.den2 = np.zeros_like(self.den)                       # Σ w²
        for gc in geo:
            for i, w in enumerate(gc.level_w):
                self.den[gc.pixels, i] += np.asarray(w.sum(axis=1)).ravel()
                self.den2[gc.pixels, i] += np.asarray(w.multiply(w).sum(axis=1)).ravel()

    def _grid_beam(self, gc, tod):
        """1 区切り・1 ビームの Σ w d (n_pixels, n_wide)"""
        g = self.grid
        out = np.zeros((gc.pixels.size, g.n_wide), dtype=np.float32)
        for s, i, w in zip(self.levels, gc.level_idx, gc.level_w):
            if i.size:
                out[:, g.start0 + s:g.start0 + s + g.n_channels] += w @ tod[i].astype(np.float64)
        return out

    def _slabs(self, n=32):
        return [slice(p[0], p[-1] + 1) for p in np.array_split(np.arange(self.n_pix), min(n, self.n_pix))]

    def _to_cube(self, num):
        """Σ w d → 重み付き平均 [K]。データのない所は NaN。num を書き換えて返す"""
        for sl in self._slabs():
            den = self.den[sl] @ self.windows
            with np.errstate(invalid="ignore", divide="ignore"):
                num[sl] = np.where(den > 0, num[sl] / den, np.nan)
        return num.reshape(*self.map_grid.shape, self.grid.n_wide)

    # ---- 4. 除去 ----------------------------------------------------------
    def _model_tod(self, model, c, b):
        """輝線モデルのキューブを、区切り c・ビーム b の時系列に直す"""
        g, gc, (a, z) = self.grid, self.geo[c][b], self.chunks[c]
        out = np.zeros((z - a, g.n_channels))
        if model is not None and gc.inside.size:
            wide = gc.interp @ model
            out[gc.inside] = modulation.modulate(np.asarray(wide), self.shifts[a:z][gc.inside], g.start0, g.n_channels)
        return out

    def _clean(self, obs, model, c):
        """区切り c の全ビームから相関雑音を除く。Returns ビームごとの X − C"""
        r, nb = self.cfg.removal, self.n_beams
        xs = [x.astype(np.float64) for x in obs[c]]
        ys = [x - self._model_tod(model, c, b) for b, x in enumerate(xs)] if model is not None else xs
        if self.cfg.multibeam.removal_mode == "joint" and nb > 1:
            rem = np.split(removal.pca_remove(np.hstack(ys), r.n_components, r.mean_mode).removed, nb, axis=1)
        else:
            rem = [removal.pca_remove(y, r.n_components, r.mean_mode).removed for y in ys]
        return [x - q for x, q in zip(xs, rem)]

    def _make_model(self, num, sigma):
        """地図から輝線モデルのキューブを作る(mapping.cutoff_cube と同じ判定)"""
        r = self.cfg.removal
        out = np.zeros((self.n_pix, self.grid.n_wide), dtype=np.float32)
        for sl in self._slabs():
            gc = mapping.GriddedCube(num[sl][None].astype(np.float64), (self.den[sl] @ self.windows)[None],
                                     (self.den2[sl] @ self.windows)[None])
            out[sl] = mapping.cutoff_cube(gc, sigma, r.cutoff_sigma, r.model_smooth_ch)[0]
        return out

    def _save_checkpoint(self, model, history):
        """観測は乱数の種から同じものを作り直せるので、輝線モデルと反復の記録だけを保存する"""
        tmp = self.checkpoint.with_name(self.checkpoint.name + ".tmp")
        idx = np.flatnonzero(model)
        try:
            with open(tmp, "wb") as f:
                np.savez(f, idx=idx, val=model.ravel()[idx], history=json.dumps(history), fingerprint=fingerprint(self.cfg))
            os.replace(tmp, self.checkpoint)              # 書きかけのファイルを残さない
        except OSError as e:
            self.log(f"    注意:途中経過を保存できませんでした({e})。計算は続けます")

    def _load_checkpoint(self):
        if self.checkpoint is None or not self.checkpoint.exists():
            return None, []
        try:
            with np.load(self.checkpoint, allow_pickle=False) as d:
                if str(d["fingerprint"]) != fingerprint(self.cfg):
                    self.log("    途中経過は別の設定かコードのものなので使いません。最初から計算します")
                    return None, []
                model = np.zeros((self.n_pix, self.grid.n_wide), dtype=np.float32)
                model.ravel()[d["idx"]] = d["val"]
                history = json.loads(str(d["history"]))
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
            self.log(f"    途中経過を読めませんでした({e})。最初から計算します")
            return None, []
        self.log(f"    前回の続きから:反復 {len(history)} まで終わっています")
        self.resumed_history = list(history)
        return model, history

    def reduce(self, obs, ex, snap=None):
        r, w = self.cfg.removal, self.workers + 2
        n_c = len(self.chunks)
        total = sum(x.size for ch in obs for x in ch)
        stride = int(np.ceil(total / SIGMA_MAX_SAMPLES)) | 1          # 奇数にして、いつも同じチャンネルを選ばない
        converged = False
        model, history = self._load_checkpoint() if r.method == "iterative_pca" else (None, [])
        n_iter = r.max_iter if r.method == "iterative_pca" else 1
        import time
        for it in range(len(history) + 1, n_iter + 1):
            t0 = time.time()

            def work(c, model=model):
                cl = self._clean(obs, model, c)
                keep = [x for x in cl] if snap is not None and c == snap else None
                return ([(self.geo[c][b].pixels, self._grid_beam(self.geo[c][b], x)) for b, x in enumerate(cl)],
                        np.concatenate([x.ravel()[(c * 7919 + b) % stride::stride] for b, x in enumerate(cl)]).astype(np.float32),
                        keep)

            num, picks, kept = np.zeros((self.n_pix, self.grid.n_wide), dtype=np.float32), [], None
            for parts, pick, keep in bounded_map(ex, work, range(n_c), w):
                for pix, v in parts:
                    num[pix] += v
                picks.append(pick)
                kept = keep or kept
            sigma = mapping.robust_sigma(np.concatenate(picks))
            if r.method != "iterative_pca":
                return num, history, True, kept, None
            new = self._make_model(num, sigma)

            def norms(c, old=model, new=new):
                a = d = 0.0
                for b in range(self.n_beams):
                    p = self._model_tod(new, c, b)
                    a += float(np.sum(p ** 2))
                    d += float(np.sum((p - self._model_tod(old, c, b)) ** 2)) if old is not None else 0.0
                return a, d

            a, d = np.sum(list(bounded_map(ex, norms, range(n_c), w)), axis=0) ** 0.5
            rel = None if it == 1 else (0.0 if a == 0 and d == 0 else (np.inf if a == 0 else float(d / a)))
            history.append({"iteration": it, "rel_change": rel, "model_norm_k": float(a), "sigma_k": float(sigma),
                            "model_voxels": int(np.count_nonzero(new)), "seconds": round(time.time() - t0, 1)})
            self.log(f"    反復 {it}: モデルの変化 {'-' if rel is None else format(rel, '.3f')}"
                     f"(止める条件 {r.tol:g})、{history[-1]['seconds']} 秒")
            if rel is not None and rel < r.tol:
                converged = True
                break
            model = new
            if self.checkpoint is not None and it < n_iter:       # 最後の反復の地図は保存しないので、そこだけはやり直す
                self._save_checkpoint(model, history)
        return num, history, converged, kept, model

    # ---- 全体 --------------------------------------------------------------
    def run(self) -> SimulationResult:
        g, log = self.grid, self.log
        with ThreadPoolExecutor(self.workers) as ex:
            log(f"  走査:{self.traj.n_time} サンプル × {self.n_beams} ビーム × {g.n_channels} ch、"
                f"{self.traj.elapsed_s / 3600:.2f} 時間の観測、PCA は {len(self.chunks)} 区切り")
            self.prepare_geometry(ex)
            log(f"  観測:天体と雑音の時系列を作成(出力の画素 {self.map_grid.shape})")
            obs = self.observe(ex)
            # 天体の中心に最も近い区切りを、時系列の図に残す
            src = self.cfg.source
            t = int(np.argmin(np.hypot(self.tracks.ra[0] - src.center_ra_arcsec, self.tracks.dec[0] - src.center_dec_arcsec)))
            snap = next(c for c, (a, z) in enumerate(self.chunks) if a <= t < z)
            ref = np.zeros((self.n_pix, g.n_wide), dtype=np.float32)

            def grid_signal(c):
                return [(self.geo[c][b].pixels, self._grid_beam(self.geo[c][b], self.signal_tod(c, b)))
                        for b in range(self.n_beams)]

            for parts in bounded_map(ex, grid_signal, range(len(self.chunks)), self.workers + 2):
                for pix, v in parts:
                    ref[pix] += v
            log("  除去:反復 PCA")
            num, history, converged, kept, _ = self.reduce(obs, ex, snap)
        a, z = self.chunks[snap]
        snapshot = {"time_s": self.traj.time_s[a:z], "signal": self.signal_tod(snap, 0), "observed": obs[snap][0],
                    "cleaned": kept[0], "shifts_ch": self.shifts[a:z]}
        return SimulationResult(self.map_grid, g.freq_ghz, self._to_cube(num), self._to_cube(ref),
                                self.thermal_map(), history, converged, snapshot)

    def truth_map(self):
        """正解(ビームで畳み込んだ天体)の輝線中心の地図 [K]。キューブは truth_map × profile"""
        return self.sky_at(*self.map_grid.pixel_centers()).reshape(self.map_grid.shape)

    def full_coverage(self):
        """全部の段で観測した周波数 (n_wide,)"""
        return self.windows.min(axis=0) > 0


def evaluate(sim: Simulator, res: SimulationResult):
    """基準(雑音のない同じ手順の地図)との比較。Returns (評価値, 地図)"""
    cfg, src, g = sim.cfg, sim.cfg.source, sim.grid
    in_line, line_free = evaluation.line_masks(g.freq_ghz, src.center_freq_ghz, src.line_fwhm_kms,
                                               cfg.evaluation.line_free_n_fwhm)
    full = sim.full_coverage()
    line, free = in_line & full, line_free & full
    if not free.any():
        raise ValueError("輝線のない周波数がありません。spectrometer.n_channels を増やしてください")
    dv = freq_width_to_velocity_width(g.channel_width_ghz, src.center_freq_ghz)
    mom, ref = (np.sum(c[:, :, line], axis=2, dtype=np.float64) * dv for c in (res.restored, res.reference))
    truth = sim.truth_map() * float(sim.profile[line].sum() * dv)
    rms = np.sqrt(np.mean((res.restored[:, :, free] - res.reference[:, :, free]) ** 2, axis=2, dtype=np.float64))
    ok = np.isfinite(mom) & np.isfinite(ref)
    bright = ok & (ref >= 0.1 * np.nanmax(ref))
    fit = evaluation.deming_fit(ref[bright], mom[bright], 0.0, 1.0)      # 基準には雑音がないので、普通の最小二乗
    expected = res.thermal_map_k
    m = {
        "observing_time_h": sim.traj.elapsed_s / 3600, "on_source_time_h": sim.on_source_s / 3600,
        "line_recovery": float(mom[bright].sum() / ref[bright].sum()),
        "scatter_slope": fit["a"], "scatter_slope_err": fit["a_err"],
        "within_5_percent": bool(fit["a"] is not None and abs(fit["a"] - 1) <= 0.05),
        "peak_ratio": float(np.nanmax(np.where(ok, mom, np.nan)) / np.nanmax(ref)),
        "t_rms_k": float(np.median(rms[ok])), "t_rms_thermal_only_k": float(np.median(expected[ok])),
        "noise_removed_vs_thermal": float(1 - np.median(rms[ok] / expected[ok])) if np.nanmax(expected) > 0 else None,
        "no_data_pixel_frac": float(1 - ok.mean()),
        "n_iter": len(res.iterations), "converged": bool(res.converged),
        "regions": evaluation.region_stats(np.where(ok, mom, np.nan), ref, ok),
    }
    return m, {"mom0_restored": mom, "mom0_reference": ref, "mom0_truth": truth, "noise_k": rms,
               "noise_thermal_k": expected, "in_line": line, "line_free": free, "bright": bright}
