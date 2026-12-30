"""マルチビームのスキャン軌跡(段階 2-C)

配列中心の軌跡 c(t)(スキャンパターン)と、回転する配列の各ビームの空の位置
    p_b(t) = c(t) + R(θ(t)) · o_b
を作る。o_b は配列中心からのビームの相対座標、θ(t) は配列(受信機)の回転角。

回転の向き:R(θ) は +RA 軸から +Dec 軸へ回す(ΔRA' = cosθ ΔRA − sinθ ΔDec、ΔDec' = sinθ ΔRA + cosθ ΔDec)。

パターン(trajectory.pattern):
  raster_x / raster_y / basket_weave : 往復ラスター。観測時間 total_time_s に収まる行数を入れ、
                                       行間隔は map_size / (行数 − 1)。折り返し(turnaround_s)の間は記録しない
  lissajous : x = A sin(s)、y = A sin(r s + φ)。r を省略すると観測時間全体で 1 回閉じる最も密な (N+1)/N
  daisy     : r = R sin(s)、方位角 = p s(中心を通る花びらが少しずつ回る)
  spiral    : アルキメデスらせん。外向き → 鏡映した内向き → 回した外向き … をくり返す
lissajous / daisy は s を一定の割合 ω で進め、長時間の平均速度が scan_speed になるよう ω を決める
(速度は一定ではない)。spiral は scan_speed で進むが、中心付近は加速度の上限に収まるよう速度を落とす。

ラスターの行間隔は trajectory.row_spacing_arcsec で直接指定もできる(行数は領域を覆う最小の数)。
trajectory.frame = azel なら、天体を追尾しながら Az・El に平行なラスターを描く。Trajectory に入る位置は、
各時刻の視野の回転 f(t) で RA・Dec に直したもの(受信機座標 (−ΔAz cos El, ΔEl) を f(t) だけ回す)。

簡略化:ラスターの折り返しは「記録しない時間」として数えるだけで、その間の動きは作らない。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GOLDEN_ANGLE_RAD = np.pi * (3.0 - np.sqrt(5.0))


@dataclass
class Trajectory:
    """配列中心の軌跡(記録したサンプルのみ)"""

    name: str
    time_s: np.ndarray        # (n,) 各サンプルの時刻 [s](折り返しの分だけ飛ぶ)
    ra_arcsec: np.ndarray     # (n,) 配列中心
    dec_arcsec: np.ndarray    # (n,)
    pass_index: np.ndarray    # (n,) パスの番号(basket weave の x = 0、y = 1。他は 0)
    elapsed_s: float          # 折り返しを含む経過時間 [s]
    dt_s: float

    @property
    def n_time(self) -> int:
        return self.time_s.size

    @property
    def recorded_s(self) -> float:
        return self.n_time * self.dt_s

    @property
    def sample_index(self) -> np.ndarray:
        """経過時間上のサンプル番号(LO の変調・大気の時系列を引く添字)"""
        return np.rint(self.time_s / self.dt_s).astype(int)


# ---------------------------------------------------------------------------
# パターン
# ---------------------------------------------------------------------------

def raster_segment(direction, map_size, speed, dt, pass_time, turnaround, t0=0.0, pass_index=0,
                   row_spacing=None):
    """1 方向の往復ラスター。pass_time(折り返しを含む)に収まる行数で領域を埋める

    1 行のサンプル数は round(L / (v Δt)) + 1。行数 n は n t_row + (n − 1) t_turn <= pass_time を満たす最大
    (2 以上)、行間隔は L / (n − 1)。row_spacing を与えると pass_time は使わず、領域を覆う最小の行数にする
    (行は中心に対して対称。端の行は領域の少し外に出ることがある)。Returns (time, along, across, elapsed, n_rows, spacing)
    """
    if direction not in ("x", "y"):
        raise ValueError(f"direction は 'x' か 'y' です: {direction}")
    step = speed * dt
    n_along = int(round(map_size / step)) + 1
    t_row = n_along * dt
    n_rows = max(2, int(np.floor((pass_time + turnaround) / (t_row + turnaround) + 1e-9)))
    spacing = map_size / (n_rows - 1)
    half = map_size / 2.0
    first, last = -half, half
    if row_spacing is not None:
        spacing = float(row_spacing)
        n_rows = max(2, int(np.ceil(map_size / spacing - 1e-9)) + 1)
        first, last = -(n_rows - 1) * spacing / 2.0, (n_rows - 1) * spacing / 2.0
    along = -half + np.arange(n_along) * step
    t_list, a_list, c_list = [], [], []
    for k in range(n_rows):
        t_list.append(t0 + k * (t_row + turnaround) + np.arange(n_along) * dt)
        a_list.append(along if k % 2 == 0 else along[::-1])
        c_list.append(np.full(n_along, min(first + k * spacing, last)))
    elapsed = n_rows * t_row + (n_rows - 1) * turnaround
    return (np.concatenate(t_list), np.concatenate(a_list), np.concatenate(c_list), elapsed, n_rows, spacing)


def raster(directions, map_size, speed, dt, total_time, turnaround, center=(0.0, 0.0),
           row_spacing=None) -> Trajectory:
    """1 方向または複数方向(basket weave)のラスター。パスの間にも折り返し 1 回分の時間を置く"""
    n_pass = len(directions)
    pass_time = (total_time - turnaround * (n_pass - 1)) / n_pass
    t0 = 0.0
    ts, ras, decs, pis = [], [], [], []
    for i, d in enumerate(directions):
        t, a, c, el, _, _ = raster_segment(d, map_size, speed, dt, pass_time, turnaround, t0, i, row_spacing)
        ra, dec = (a, c) if d == "x" else (c, a)
        ts.append(t)
        ras.append(ra)
        decs.append(dec)
        pis.append(np.full(t.size, i))
        t0 += el + turnaround
    elapsed = t0 - turnaround
    name = "basket_weave" if n_pass == 2 else f"raster_{directions[0]}"
    return Trajectory(name, np.concatenate(ts), np.concatenate(ras) + center[0],
                      np.concatenate(decs) + center[1], np.concatenate(pis), elapsed, dt)


def _mean_param_speed(curve, s_max=2 * np.pi * 400, n=400_000):
    """曲線 P(s) の |dP/ds| の長い区間での平均(平均速度 = ω × これ)"""
    s = np.linspace(0.0, s_max, n)
    x, y = curve(s)
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))) / s_max)


def parametric(name, curve, speed, dt, total_time, center=(0.0, 0.0), omega=None) -> Trajectory:
    """s = ω t で進む曲線。ω を与えなければ、長時間の平均速度が speed になる値"""
    omega = speed / _mean_param_speed(curve) if omega is None else omega
    n = int(round(total_time / dt))
    t = np.arange(n) * dt
    x, y = curve(omega * t)
    return Trajectory(name, t, x + center[0], y + center[1], np.zeros(n, dtype=int), n * dt, dt)


def lissajous_curve(amplitude, ratio, phase_deg):
    ph = np.deg2rad(phase_deg)
    return lambda s: (amplitude * np.sin(s), amplitude * np.sin(ratio * s + ph))


def lissajous(amplitude, ratio, phase_deg, speed, dt, total_time, center=(0.0, 0.0)) -> Trajectory:
    """リサージュ。ratio = None なら、観測時間全体でちょうど 1 回閉じる比 (N+1)/N を選ぶ

    x が N 周・y が N+1 周で閉じる図形は、N が大きいほど線が密になる。N は平均速度が speed になる
    周回数(x の 1 周の弧長は比によってほとんど変わらないので、2 回の反復で決まる)。
    このとき ω = 2π N / T とし(ちょうど閉じる)、平均速度は speed からわずかにずれる。
    """
    if ratio is not None:
        return parametric("lissajous", lissajous_curve(amplitude, ratio, phase_deg), speed, dt, total_time, center)
    r = 1.0
    for _ in range(2):
        m = _mean_param_speed(lissajous_curve(amplitude, r, phase_deg))
        n = max(1, int(round(speed * total_time / m / (2 * np.pi))))
        r = (n + 1) / n
    return parametric("lissajous", lissajous_curve(amplitude, r, phase_deg), speed, dt, total_time, center,
                      omega=2 * np.pi * n / total_time)


def daisy_curve(radius, precession):
    return lambda s: (radius * np.sin(s) * np.cos(precession * s), radius * np.sin(s) * np.sin(precession * s))


def _spiral_leg_profile(s_leg, radius, speed, max_accel, n_grid=20001):
    """らせん 1 本の弧長 s と時刻 t(s) の表

    速度は min(v, sqrt(a_max / κ))(向心加速度 v² κ を上限に収める)。κ はアルキメデスらせん r = b φ の曲率
    κ = (φ² + 2) / (b (φ² + 1)^(3/2))(外側では ≈ 1/r、中心では 2/b)。
    """
    dr = np.pi * radius ** 2 / s_leg
    s = np.linspace(0.0, s_leg, n_grid)
    sm = 0.5 * (s[1:] + s[:-1])
    phi = np.sqrt(4 * np.pi * sm / dr)
    b = dr / (2 * np.pi)
    kappa = (phi ** 2 + 2) / (b * (phi ** 2 + 1) ** 1.5)
    v = speed if max_accel is None else np.minimum(speed, np.sqrt(max_accel / kappa))
    t = np.concatenate([[0.0], np.cumsum(np.diff(s) / v)])
    return s, t, dr


def spiral(radius, speed, dt, total_time, n_cycles, center=(0.0, 0.0), max_accel=None) -> Trajectory:
    """アルキメデスらせん(外向き・内向きを n_cycles 回)

    外向きの 1 本(弧長 S_leg)は r = sqrt(Δr s / π)、方位角 φ = sqrt(4π s / Δr)、巻きの間隔 Δr = π R^2 / S_leg。
    速度は scan_speed だが、max_accel を与えると中心付近では sqrt(a_max / κ) に落とす(κ は曲率。外側では
    ≈ 1/r。向心加速度 v² κ を上限に収める)。1 本の時間が T / (2 n_cycles) になるよう S_leg を決める。
    内向きは外向きを逆にたどり、終点を通る直線で鏡映する(巻く向きが逆になり、外向きの軌跡と交差する)。
    次の外向きは黄金角だけ回す。中心で連続につながる。
    """
    n = int(round(total_time / dt))
    t = np.arange(n) * dt
    n_legs = 2 * n_cycles
    t_leg = total_time / n_legs
    lo, hi = 1e-3 * speed * t_leg, speed * t_leg
    if max_accel is not None:          # 1 本の時間が t_leg になる弧長を二分法で探す(弧長が長いほど時間も長い)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _spiral_leg_profile(mid, radius, speed, max_accel)[1][-1] > t_leg:
                hi = mid
            else:
                lo = mid
    s_leg = hi
    s_tab, t_tab, dr = _spiral_leg_profile(s_leg, radius, speed, max_accel)
    t_tab = t_tab * (t_leg / t_tab[-1])   # 二分法の残りの誤差を吸収
    leg = np.minimum((t // t_leg).astype(int), n_legs - 1)
    tau = t - leg * t_leg
    inward = leg % 2 == 1
    # 内向きは外向きを時間で逆にたどる(外周から速く入り、中心付近で遅くなる)
    s = np.interp(np.where(inward, t_leg - tau, tau), t_tab, s_tab)
    r = np.sqrt(dr * s / np.pi)
    phi = np.sqrt(4 * np.pi * s / dr)
    alpha = (leg // 2) * GOLDEN_ANGLE_RAD          # 外向き・内向きの組ごとに回す
    x, y = r * np.cos(phi + alpha), r * np.sin(phi + alpha)
    # 内向き:外向きの終点の方位 β を通る直線で鏡映 (x, y) → (x cos2β + y sin2β, x sin2β − y cos2β)
    beta = np.sqrt(4 * np.pi * s_leg / dr) + alpha
    c2, s2 = np.cos(2 * beta), np.sin(2 * beta)
    xm, ym = x * c2 + y * s2, x * s2 - y * c2
    x, y = np.where(inward, xm, x), np.where(inward, ym, y)
    return Trajectory("spiral", t, x + center[0], y + center[1], np.zeros(n, dtype=int), n * dt, dt)


def tile_centers(map_size, n):
    """n × n の区画の中心 (n², 2)。望遠鏡の移動が短くなるよう、隣の区画へ往復しながら進む"""
    s = map_size / n
    c = (np.arange(n) - (n - 1) / 2.0) * s
    return np.array([[x, y] for j, y in enumerate(c) for x in (c if j % 2 == 0 else c[::-1])])


def tiled_raster(cfg, dirs, center) -> Trajectory:
    """地図を区画に分けたラスター。区画の間にも折り返し 1 回分の時間を置く。pass_index は区画の番号"""
    from . import sky_motion
    tr, sc, dt = cfg.trajectory, cfg.scan, cfg.modulation.dt_s
    size = sc.map_size_arcsec / tr.tiles_per_side * tr.tile_overlap
    one = raster(dirs, size, sc.scan_speed_arcsec_s, dt, 1.0, tr.turnaround_s, row_spacing=tr.row_spacing_arcsec)
    parts, t0 = [], 0.0
    for c in tile_centers(sc.map_size_arcsec, tr.tiles_per_side) + np.asarray(center):
        t = Trajectory(one.name, one.time_s + t0, one.ra_arcsec, one.dec_arcsec, one.pass_index, one.elapsed_s, dt)
        if tr.frame == "azel":
            t = sky_motion.azel_raster_to_sky(t, cfg.sky_motion, tuple(c))
        else:
            t = Trajectory(t.name, t.time_s, t.ra_arcsec + c[0], t.dec_arcsec + c[1], t.pass_index, t.elapsed_s, dt)
        parts.append(t)
        t0 += one.elapsed_s + tr.turnaround_s
    return Trajectory(f"{parts[0].name}_tiles", *(np.concatenate([getattr(p, k) for p in parts])
                                                  for k in ("time_s", "ra_arcsec", "dec_arcsec")),
                      np.repeat(np.arange(len(parts)), one.n_time), t0 - tr.turnaround_s, dt)


def make_trajectory(cfg) -> Trajectory:
    """cfg.trajectory と cfg.scan(大きさ・速さ・中心)から配列中心の軌跡を作る"""
    tr, sc, dt = cfg.trajectory, cfg.scan, cfg.modulation.dt_s
    L, v, T = sc.map_size_arcsec, sc.scan_speed_arcsec_s, tr.total_time_s
    center = (sc.center_ra_arcsec, sc.center_dec_arcsec)
    p = tr.pattern
    if p in ("raster_x", "raster_y", "basket_weave"):
        dirs = {"raster_x": ["x"], "raster_y": ["y"], "basket_weave": ["x", "y"]}[p]
        if tr.tiles_per_side > 1:
            return tiled_raster(cfg, dirs, center)
        if tr.frame == "azel":
            from . import sky_motion          # 循環 import を避けるため、ここで読む
            azel = raster(dirs, L, v, dt, T, tr.turnaround_s, row_spacing=tr.row_spacing_arcsec)
            return sky_motion.azel_raster_to_sky(azel, cfg.sky_motion, center)
        return raster(dirs, L, v, dt, T, tr.turnaround_s, center, tr.row_spacing_arcsec)
    if p == "lissajous":
        return lissajous(tr.lissajous_amplitude_arcsec or L / 2.0, tr.lissajous_ratio, tr.lissajous_phase_deg,
                         v, dt, T, center)
    if p == "daisy":
        R = tr.daisy_radius_arcsec or L / 2.0
        return parametric("daisy", daisy_curve(R, tr.daisy_precession), v, dt, T, center)
    if p == "spiral":
        return spiral(tr.spiral_radius_arcsec or L / 2.0, v, dt, T, tr.spiral_n_cycles, center,
                      max_accel=tr.max_accel_arcsec_s2)
    raise ValueError(f"未知の trajectory.pattern です: {p}")


# ---------------------------------------------------------------------------
# 回転とビームの位置
# ---------------------------------------------------------------------------

def rotation_angle_deg(traj: Trajectory, rot) -> np.ndarray:
    """各サンプルの配列の回転角 θ [deg]"""
    if rot.mode == "fixed":
        return np.full(traj.n_time, float(rot.start_deg))
    if rot.mode == "constant_rate":
        return rot.start_deg + rot.rate_deg_s * traj.time_s
    if rot.mode == "per_pass":
        return rot.start_deg + rot.step_deg * traj.pass_index
    raise ValueError(f"未知の rotation.mode です: {rot.mode}")


def beam_positions(traj: Trajectory, offsets_arcsec, rot):
    """各ビームの空の位置。Returns ra, dec : (n_beams, n_time) [arcsec]、theta_deg : (n_time,)"""
    theta = rotation_angle_deg(traj, rot)
    ra, dec = place_beams(traj.ra_arcsec, traj.dec_arcsec, offsets_arcsec, theta)
    return ra, dec, theta


def place_beams(center_ra, center_dec, offsets_arcsec, theta_deg):
    """配列中心 (n_time,) と配列の角度 θ (n_time,) [deg] から各ビームの位置 (n_beams, n_time) を作る"""
    off = np.asarray(offsets_arcsec, dtype=float).reshape(-1, 2)
    theta = np.asarray(theta_deg, dtype=float)
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    dx, dy = off[:, 0:1], off[:, 1:2]
    ra = np.asarray(center_ra)[None, :] + c[None, :] * dx - s[None, :] * dy
    dec = np.asarray(center_dec)[None, :] + s[None, :] * dx + c[None, :] * dy
    return ra, dec


# ---------------------------------------------------------------------------
# 運動(速度・加速度)
# ---------------------------------------------------------------------------

def contiguous_pairs(time_s, dt):
    """隣り合うサンプルが連続(間隔 Δt)かどうか (n − 1,)"""
    return np.abs(np.diff(time_s) - dt) < 1e-6 * max(dt, 1.0)


def velocity(ra, dec, time_s, dt):
    """各サンプルの速度 (vx, vy) [arcsec/s]。前進差分、区間の最後のサンプルは後退差分

    ra, dec は (..., n)。連続でない(前後とも途切れる)サンプルは 0。
    """
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    cont = contiguous_pairs(time_s, dt)
    fx, fy = np.diff(ra, axis=-1) / dt, np.diff(dec, axis=-1) / dt
    vx, vy = np.zeros_like(ra), np.zeros_like(dec)
    vx[..., :-1] = np.where(cont, fx, 0.0)
    vy[..., :-1] = np.where(cont, fy, 0.0)
    # 前が連続で後ろが途切れる(区間の最後)サンプルは後退差分
    last = np.zeros(ra.shape[-1], dtype=bool)
    last[1:] = cont & ~np.append(cont[1:], False)
    vx[..., last] = fx[..., last[1:]]
    vy[..., last] = fy[..., last[1:]]
    return vx, vy


def kinematics(traj: Trajectory) -> dict:
    """配列中心の速度・加速度(望遠鏡の動き)。連続な 2 点・3 点だけを使う"""
    dt = traj.dt_s
    cont = contiguous_pairs(traj.time_s, dt)
    dx, dy = np.diff(traj.ra_arcsec), np.diff(traj.dec_arcsec)
    speed = np.hypot(dx, dy)[cont] / dt
    c3 = cont[:-1] & cont[1:]
    ax = (traj.ra_arcsec[2:] - 2 * traj.ra_arcsec[1:-1] + traj.ra_arcsec[:-2]) / dt ** 2
    ay = (traj.dec_arcsec[2:] - 2 * traj.dec_arcsec[1:-1] + traj.dec_arcsec[:-2]) / dt ** 2
    accel = np.hypot(ax, ay)[c3]
    return {"speed": speed, "accel": accel}
