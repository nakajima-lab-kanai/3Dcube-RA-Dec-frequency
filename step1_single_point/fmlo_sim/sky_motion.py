"""地球の自転(日周運動)と、それに対する望遠鏡・受信機の動き(段階 2-C)

経緯台(方位 Az・仰角 El で動く望遠鏡)で天体を追いながら走査するとき、自転のために
  1. 天体の Az・El が変わる(望遠鏡は追尾しながら走査する)
  2. 望遠鏡に固定した座標が、空(RA・Dec)に対して回る(視野の回転)
が起きる。2 のため、中心から離れたビームの空の位置は、受信機を回さなくても変わっていく。

角度の約束:θ は trajectory.beam_positions と同じ向き(+RA → +Dec)。
  - 受信機の座標は、視差角 q = 0(天頂より南を通る天体の南中)で (RA, Dec) と重なるように決める
    (y = 天頂の向き、x = Az が減る向き)。
  - 視差角 q は天頂の向きの位置角(北から東へ測る)なので、θ とは逆向きに増える。
    視野の回転角:f(t) = −q(t)                           (focal_plane = cassegrain)
                  f(t) = −q(t) + nasmyth_sign × El(t)      (focal_plane = nasmyth)
  - 空の上での配列の角度:θ_空(t) = θ_受信機(t) + f(t)

受信機の回し方(multibeam.rotation.mode と frame の組):
  frame = telescope : rotation の角度は望遠鏡から見た角度。θ_空 = 角度 + f(t)
                      (mode = fixed なら「望遠鏡に固定」、constant_rate なら「一定の速さで回す」)
  frame = sky       : rotation の角度は空の上の角度。受信機を f(t) だけ逆に回して打ち消している
                      (mode = fixed なら「空に固定」)

「本当の位置」と「解析で使う位置」を分けて持つ:
  本当の位置       : 天体の信号はここから取る。評価の基準(reference)もこの位置で作る
  解析で使う位置   : 雑音除去の輝線モデルと地図作りで使う。次の誤差を入れられる
    correct_field_rotation = false : 視野の回転を無視する(観測開始のときの角度のまま解析する)
    angle_error_deg : 配列の向きの測定誤差(一定のずれ)
    clock_error_s   : 望遠鏡の時計の進み δ。望遠鏡は δ だけ先の時刻の Az・El を向くので、
                      本当に見ている場所は RA 方向に −15.04″ × δ × cos(Dec) ずれる
    sync_error_s    : 分光データと望遠鏡の位置の記録のずれ δ。時刻 t のデータに c(t − δ) の位置を付ける

簡略化:歳差・章動・光行差・大気差は入れない(Az・El の絶対値は 1° 弱ずれうるが、41 分間の変化への影響は
小さい)。視野の回転は地図の中心の値で代表させる。UT1 = UTC とみなす。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from . import trajectory as traj_mod

SIDEREAL_DEG_S = 360.0 / 86164.0905          # 自転の角速度(恒星時)[deg/s]
ARCSEC_PER_DEG = 3600.0


# ---------------------------------------------------------------------------
# 時刻と座標変換
# ---------------------------------------------------------------------------

def parse_utc(text) -> datetime:
    """'2026-12-22T14:00:00' のような時刻(時差の指定がなければ UTC)"""
    t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def gmst_deg(utc: datetime) -> float:
    """グリニッジ平均恒星時 [deg](UT1 = UTC とみなす)"""
    days = (utc - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400.0
    return (280.46061837 + 360.98564736629 * days + 0.000387933 * (days / 36525.0) ** 2) % 360.0


def horizontal(hour_angle_deg, dec_deg, lat_deg):
    """時角・赤緯 → 方位(北 0°、東 90°)・仰角 [deg]"""
    h, d, p = np.deg2rad(hour_angle_deg), np.deg2rad(dec_deg), np.deg2rad(lat_deg)
    sin_el = np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(h)
    az = np.arctan2(-np.cos(d) * np.sin(h), np.sin(d) * np.cos(p) - np.cos(d) * np.sin(p) * np.cos(h))
    return np.mod(np.rad2deg(az), 360.0), np.rad2deg(np.arcsin(np.clip(sin_el, -1.0, 1.0)))


def parallactic_angle_deg(hour_angle_deg, dec_deg, lat_deg):
    """視差角 q(天頂の向きの位置角。北から東へ)[deg]"""
    h, d, p = np.deg2rad(hour_angle_deg), np.deg2rad(dec_deg), np.deg2rad(lat_deg)
    return np.rad2deg(np.arctan2(np.cos(p) * np.sin(h),
                                 np.sin(p) * np.cos(d) - np.cos(p) * np.sin(d) * np.cos(h)))


def start_hour_angle_deg(sm) -> float:
    """観測開始の時角 [deg](−180〜180)。start_hour_angle_h があればそれを、なければ start_utc から求める"""
    if sm.start_hour_angle_h is not None:
        return 15.0 * float(sm.start_hour_angle_h)
    h = gmst_deg(parse_utc(sm.start_utc)) + sm.site_lon_deg - sm.source_ra_deg
    return (h + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# 観測中の天体の動き
# ---------------------------------------------------------------------------

@dataclass
class SkyGeometry:
    """地図の中心の天体の動き(各サンプル)"""

    hour_angle_deg: np.ndarray
    az_deg: np.ndarray            # 0° / 360° をまたいでも連続
    el_deg: np.ndarray
    parallactic_deg: np.ndarray   # 連続
    field_deg: np.ndarray         # 視野の回転角 f(t)


def sky_geometry(time_s, sm) -> SkyGeometry:
    """時刻(観測開始からの秒)ごとの方位・仰角・視差角・視野の回転角"""
    h = start_hour_angle_deg(sm) + SIDEREAL_DEG_S * np.asarray(time_s, dtype=float)
    az, el = horizontal(h, sm.source_dec_deg, sm.site_lat_deg)
    q = parallactic_angle_deg(h, sm.source_dec_deg, sm.site_lat_deg)
    az, q = np.unwrap(az, period=360.0), np.unwrap(q, period=360.0)
    field = -q + (sm.nasmyth_sign * el if sm.focal_plane == "nasmyth" else 0.0)
    return SkyGeometry(h, az, el, q, field)


# ---------------------------------------------------------------------------
# Az-El に平行な走査
# ---------------------------------------------------------------------------

def azel_raster_to_sky(azel: traj_mod.Trajectory, sm, center=(0.0, 0.0)) -> traj_mod.Trajectory:
    """(ΔAz cos El, ΔEl) で書いた軌跡(地図の中心を追尾した座標)を、各時刻に (RA, Dec) のずれへ直す

    azel の ra_arcsec / dec_arcsec には ΔAz cos El / ΔEl が入っている。どちらの座標も地図の中心を接点とする
    接平面の座標なので、変換は視野の回転 −q(t) だけの回転になる(受信機座標は x の向きが Az と逆)。
    """
    q = sky_geometry(azel.time_s, sm).parallactic_deg
    ra, dec = traj_mod.place_beams(np.zeros(azel.n_time), np.zeros(azel.n_time), [[1.0, 0.0], [0.0, 1.0]], -q)
    x, y = -azel.ra_arcsec, azel.dec_arcsec
    return traj_mod.Trajectory(azel.name + "_azel", azel.time_s, center[0] + x * ra[0] + y * ra[1],
                               center[1] + x * dec[0] + y * dec[1], azel.pass_index, azel.elapsed_s, azel.dt_s)


def sky_to_azel_offset(ra_arcsec, dec_arcsec, parallactic_deg):
    """(RA, Dec) のずれ (..., n_time) を (ΔAz cos El, ΔEl) に戻す(azel_raster_to_sky の逆)"""
    q = np.deg2rad(parallactic_deg)
    c, s = np.cos(q), np.sin(q)
    return -(c * ra_arcsec - s * dec_arcsec), s * ra_arcsec + c * dec_arcsec


def tangent_to_sphere(x_arcsec, y_arcsec, lon0_deg, lat0_deg):
    """接平面(心射図法)の座標 → 球面の座標 [deg]。x は経度が増える向き、y は緯度が増える向き"""
    x, y = np.deg2rad(np.asarray(x_arcsec) / ARCSEC_PER_DEG), np.deg2rad(np.asarray(y_arcsec) / ARCSEC_PER_DEG)
    p = np.deg2rad(lat0_deg)
    den = np.cos(p) - y * np.sin(p)
    lon = lon0_deg + np.rad2deg(np.arctan2(x, den))
    lat = np.rad2deg(np.arctan2(np.sin(p) + y * np.cos(p), np.hypot(x, den)))
    return lon, lat


def sphere_to_tangent(lon_deg, lat_deg, lon0_deg, lat0_deg):
    """球面の座標 → 接平面(心射図法)の座標 [arcsec](tangent_to_sphere の逆)"""
    d, b, p = np.deg2rad(np.asarray(lon_deg) - lon0_deg), np.deg2rad(lat_deg), np.deg2rad(lat0_deg)
    den = np.sin(p) * np.sin(b) + np.cos(p) * np.cos(b) * np.cos(d)
    k = np.rad2deg(1.0) * ARCSEC_PER_DEG / den
    return k * np.cos(b) * np.sin(d), k * (np.cos(p) * np.sin(b) - np.sin(p) * np.cos(b) * np.cos(d))


# ---------------------------------------------------------------------------
# ビームの位置
# ---------------------------------------------------------------------------

@dataclass
class BeamTracks:
    """全ビームの空の位置 (n_beams, n_time) [arcsec] と配列の角度 (n_time,) [deg]"""

    ra: np.ndarray                # 本当の位置
    dec: np.ndarray
    theta_deg: np.ndarray
    ra_assumed: np.ndarray        # 解析で使う位置(誤差がなければ本当の位置と同じ配列)
    dec_assumed: np.ndarray
    theta_assumed_deg: np.ndarray
    receiver_deg: Optional[np.ndarray] = None    # 望遠鏡から見た受信機の角度
    geometry: Optional[SkyGeometry] = None       # sky_motion.enabled = false なら None

    @property
    def has_position_error(self) -> bool:
        return self.ra_assumed is not self.ra

    @property
    def position_error_arcsec(self) -> np.ndarray:
        """本当の位置と解析で使う位置の距離 (n_beams, n_time)"""
        return np.hypot(self.ra_assumed - self.ra, self.dec_assumed - self.dec)

    def all_ra_dec(self):
        """本当の位置と解析で使う位置を合わせた範囲(地図の大きさを決めるときに使う)"""
        if not self.has_position_error:
            return self.ra, self.dec
        return np.concatenate([self.ra, self.ra_assumed]), np.concatenate([self.dec, self.dec_assumed])


def beam_tracks(traj: traj_mod.Trajectory, cfg) -> BeamTracks:
    """軌跡・受信機の回転・自転から、全ビームの本当の位置と解析で使う位置を作る"""
    sm, rot, off = cfg.sky_motion, cfg.multibeam.rotation, cfg.multibeam.offsets
    if not sm.enabled:
        ra, dec, theta = traj_mod.beam_positions(traj, off, rot)
        return BeamTracks(ra, dec, theta, ra, dec, theta)

    t = traj.time_s
    # 望遠鏡は自分の時計(clock_error_s だけ進んでいる)で Az・El を計算して向く
    geo = sky_geometry(t + sm.clock_error_s, sm)
    check_elevation(geo, sm)
    angle = traj_mod.rotation_angle_deg(traj, rot)
    receiver = angle if rot.frame == "telescope" else angle - geo.field_deg
    theta = receiver + geo.field_deg
    drift = -SIDEREAL_DEG_S * ARCSEC_PER_DEG * np.cos(np.deg2rad(sm.source_dec_deg)) * sm.clock_error_s
    ra, dec = traj_mod.place_beams(traj.ra_arcsec + drift, traj.dec_arcsec, off, theta)

    if (sm.correct_field_rotation and sm.angle_error_deg == 0.0 and sm.clock_error_s == 0.0
            and sm.sync_error_s == 0.0):
        return BeamTracks(ra, dec, theta, ra, dec, theta, receiver, geo)

    # 解析で使う角度:記録した受信機の角度 + (視野の回転、または観測開始のときの値) + 測定誤差
    field = geo.field_deg if sm.correct_field_rotation else np.full(t.size, geo.field_deg[0])
    theta_a = receiver + field + sm.angle_error_deg
    ra_c, dec_c = traj.ra_arcsec, traj.dec_arcsec
    if sm.sync_error_s != 0.0:
        # c(t − δ) と θ(t − δ) を速度から求める(1 次。折り返しの間は記録がないので、行の端では外挿になる)
        vx, vy = traj_mod.velocity(ra_c, dec_c, t, traj.dt_s)
        ra_c, dec_c = ra_c - vx * sm.sync_error_s, dec_c - vy * sm.sync_error_s
        theta_a = theta_a - np.gradient(theta_a, t) * sm.sync_error_s
    ra_a, dec_a = traj_mod.place_beams(ra_c, dec_c, off, theta_a)
    return BeamTracks(ra, dec, theta, ra_a, dec_a, theta_a, receiver, geo)


def check_elevation(geo: SkyGeometry, sm) -> None:
    lo, hi = float(geo.el_deg.min()), float(geo.el_deg.max())
    if lo < sm.min_elevation_deg or hi > sm.max_elevation_deg:
        raise ValueError(
            f"観測中の仰角が {lo:.1f}〜{hi:.1f}° で、観測できる範囲 {sm.min_elevation_deg:g}〜{sm.max_elevation_deg:g}° の外です。"
            f"sky_motion の開始時刻(start_utc / start_hour_angle_h)か天体の座標を変えてください")


def summary(traj: traj_mod.Trajectory, tracks: BeamTracks, cfg) -> dict:
    """自転・追尾・位置の誤差のまとめ(数値だけ)"""
    geo, sm = tracks.geometry, cfg.sky_motion
    if geo is None:
        return {"enabled": False}
    # 走査の中心の Az・El の動き(追尾 + 走査)。RA のずれは cos(Dec) で割って座標に直す
    cos_d = np.cos(np.deg2rad(sm.source_dec_deg))
    az, el = horizontal(geo.hour_angle_deg - traj.ra_arcsec / ARCSEC_PER_DEG / cos_d,
                        sm.source_dec_deg + traj.dec_arcsec / ARCSEC_PER_DEG, sm.site_lat_deg)
    cont = traj_mod.contiguous_pairs(traj.time_s, traj.dt_s)
    az_rate = np.abs(np.diff(np.unwrap(az, period=360.0)))[cont] / traj.dt_s * ARCSEC_PER_DEG
    el_rate = np.abs(np.diff(el))[cont] / traj.dt_s * ARCSEC_PER_DEG
    rx, err = tracks.receiver_deg, tracks.position_error_arcsec
    span = max(float(traj.time_s[-1] - traj.time_s[0]), traj.dt_s)
    return {
        "enabled": True,
        "hour_angle_h": [float(geo.hour_angle_deg[0] / 15), float(geo.hour_angle_deg[-1] / 15)],
        "az_deg": [float(geo.az_deg[0]), float(geo.az_deg[-1])],
        "el_deg": [float(geo.el_deg[0]), float(geo.el_deg[-1])],
        "el_range_deg": [float(geo.el_deg.min()), float(geo.el_deg.max())],
        "field_rotation_deg": float(geo.field_deg[-1] - geo.field_deg[0]),
        "array_rotation_on_sky_deg": float(tracks.theta_deg[-1] - tracks.theta_deg[0]),
        "receiver_rotation_deg": float(rx[-1] - rx[0]),
        "receiver_rate_mean_deg_s": float((rx[-1] - rx[0]) / span),
        "az_rate_max_arcsec_s": float(az_rate.max()) if az_rate.size else 0.0,
        "el_rate_max_arcsec_s": float(el_rate.max()) if el_rate.size else 0.0,
        "position_error_rms_arcsec": float(np.sqrt(np.mean(err ** 2))),
        "position_error_max_arcsec": float(err.max()),
    }
