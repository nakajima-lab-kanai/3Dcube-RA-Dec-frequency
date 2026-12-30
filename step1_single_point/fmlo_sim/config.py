"""設定ファイル(YAML)の読み込み

既定値は config/default.yaml だけに置く。ここの dataclass は型とキーの定義のみで、
YAML にキーの過不足があればエラーにする。
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, get_type_hints

import numpy as np
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "default.yaml"

# 受信機の観測帯域 [GHz]。輝線の中心周波数はこの範囲に制限する
BAND_MIN_GHZ = 125.0
BAND_MAX_GHZ = 163.0

MEAN_MODES = ("none", "channel_mean")
# stepped: 全幅 2 × half_width_ch を zigzag_step_ch 刻みの段に分け、最低段 → 最高段 → 最低段と往復する
# (Taniguchi et al. 2020 の Orion KL: 全幅 120 MHz・40 MHz/サンプル → 4 段)
PATTERNS = ("zigzag", "random", "stepped")


# laminar: 穏やかなドリフト / colored(= turbulent): f^-alpha の有色雑音 /
# random_walk: 正規乱数の累積和 / external: 外部シミュレータ(Gateau など)の配列を読み込む
ATMOSPHERE_MODELS = ("laminar", "colored", "turbulent", "random_walk", "external")
REMOVAL_METHODS = ("simple_pca", "iterative_pca")
SCAN_MODES = ("single_point", "x_scan", "y_scan", "basket_weave")
MAPPING_KERNELS = ("gaussian",)
BASKET_WEAVE_METHODS = ("weighted_mean", "fourier")
ROTATION_MODES = ("fixed", "constant_rate", "per_pass")
ROTATION_FRAMES = ("sky", "telescope")
FOCAL_PLANES = ("cassegrain", "nasmyth")
MULTIBEAM_REMOVAL_MODES = ("per_beam", "joint")
MULTIBEAM_LAYOUTS = ("explicit", "grid", "hex", "line")
TRAJECTORY_PATTERNS = ("raster_x", "raster_y", "basket_weave", "lissajous", "daisy", "spiral")
TRAJECTORY_FRAMES = ("radec", "azel")
OFFSETS_FRAMES = ("receiver", "azel")
OFF_INTERPOLATIONS = ("linear", "nearest")


@dataclass
class SourceComponent:
    """天体の 1 成分:空間は楕円ガウシアン、スペクトルはガウシアン

    位置角 pa_deg は長軸の向きを北(+Dec)から東(+RA)へ測った角度(天文の慣例)。
    sigma_minor_arcsec を省略すると円形(= sigma_major_arcsec)。
    """

    ra_arcsec: float
    dec_arcsec: float
    sigma_major_arcsec: float
    peak_k: float
    line_fwhm_kms: float
    sigma_minor_arcsec: Optional[float] = None
    pa_deg: float = 0.0
    velocity_kms: float = 0.0     # 輝線中心(source.center_freq_ghz)からの速度のずれ(radio 定義)
    name: str = ""


@dataclass
class SourceConfig:
    sigma_arcsec: float
    line_fwhm_kms: float
    center_freq_ghz: float
    peak_k: float
    center_ra_arcsec: float
    center_dec_arcsec: float
    # 複数成分の天体(案 B:Orion に似せた模型など)。指定すると、正解キューブは成分の和で作り、
    # 上の sigma_arcsec・peak_k は天体の生成に使わない。line_fwhm_kms(輝線のない帯域のマスク)、
    # center_*(スペクトルの図の位置など)は評価用の代表値としてそのまま使う
    components: Optional[list] = None

    def __post_init__(self):
        if self.components is not None:
            self.components = [c if isinstance(c, SourceComponent) else _build(SourceComponent, c,
                                                                              f"source.components[{i}]")
                               for i, c in enumerate(self.components)]


@dataclass
class CubeConfig:
    half_extent_arcsec: float
    pixel_arcsec: float
    margin_ch: int


@dataclass
class PointingConfig:
    ra_arcsec: Optional[float]
    dec_arcsec: Optional[float]


@dataclass
class SpectrometerConfig:
    n_channels: int
    channel_width_mhz: float
    center_freq_ghz: float


@dataclass
class ModulationConfig:
    pattern: str
    dt_s: float
    half_width_ch: int
    zigzag_step_ch: int
    # zigzag の 1 周期ごとに [-floor(step/2), +floor(step/2)] の整数オフセットを足し、
    # 変調が厳密な周期にならないようにする(既定 false = 従来と同じ)
    cycle_jitter: bool = False
    # LO を切り替えるたびに観測できない時間 [s](論文 §4.1 は 0.1 s のうち < 8 ms)。熱雑音の積分時間が dt_s からこれだけ減る。
    # simulator.py(run_multibeam_simulator.py)だけが使う
    dead_time_s: float = 0.0

    @property
    def jitter_max_ch(self) -> int:
        """cycle_jitter で足されるオフセットの最大値 [ch]"""
        return int(self.zigzag_step_ch) // 2 if self.cycle_jitter else 0

    @property
    def max_abs_shift_ch(self) -> int:
        """シフト量の絶対値の上限 [ch](周波数グリッドの幅を決める)"""
        if self.pattern == "stepped":
            lo, n = stepped_levels(self.half_width_ch, self.zigzag_step_ch)
            return max(-lo, lo + n * int(self.zigzag_step_ch))
        return int(self.half_width_ch) + self.jitter_max_ch


def stepped_levels(half_width_ch: int, step_ch: int):
    """stepped パターンの最低段 lo [ch] と段の数 - 1(n)。段は lo + k × step(k = 0..n)

    n = round(2 × half_width / step)、lo = −floor(n × step / 2)(段の全体をほぼ 0 中心に置く)
    """
    step = int(step_ch)
    n = max(1, int(round(2 * int(half_width_ch) / step)))
    return -((n * step) // 2), n


@dataclass
class ObservationConfig:
    duration_s: float


@dataclass
class ThermalConfig:
    enabled: bool
    tsys_k: float


@dataclass
class AtmosphereConfig:
    enabled: bool
    alpha: float
    rms_k: float
    offset_k: float
    slope_frac: float
    model: str = "laminar"
    external_path: Optional[str] = None   # model = external のときの配列ファイル(.npy / .npz)


@dataclass
class InstrumentConfig:
    """装置由来の 1/f^alpha 雑音。チャンネル(IF)に固定され、変調で動かない"""

    enabled: bool = False
    alpha: float = 1.0
    rms_k: float = 0.1


@dataclass
class FmGainConfig:
    """LO 周波数を動かすと変わる利得(Taniguchi 2020 §4.3・Fig. 8・§5.2.2)。くわしくは noise.fm_gain

    g = amplitude_frac × cos(2π (Δν_LO + if_coupling × ν_IF) / period_mhz + phase)、観測値 → X + g (X + power_k)
    既定値は Fig. 8 の補正前の大きさ(98 GHz の TZ 受信機。山と谷で約 ±12 %、T_cal で約 ±45 K)から読んだ仮の値。
    """

    enabled: bool = False
    amplitude_frac: float = 0.1
    power_k: float = 400.0        # 利得 1 あたりの T_cal の変化 [K](45 K / 0.115)
    period_mhz: float = 250.0     # 論文 §5.2.2
    phase_deg: float = 0.0
    if_coupling: float = 0.0      # 0:LO だけで決まる(論文の仮定)/ 1:空の周波数 LO + IF で決まる


@dataclass
class NoiseConfig:
    thermal: ThermalConfig
    atmosphere: AtmosphereConfig
    instrument: InstrumentConfig = dataclasses.field(default_factory=InstrumentConfig)
    fm_gain: FmGainConfig = dataclasses.field(default_factory=FmGainConfig)


@dataclass
class RemovalConfig:
    n_components: int
    mean_mode: str
    method: str = "simple_pca"   # simple_pca(1 回)/ iterative_pca(反復)
    max_iter: int = 20           # iterative_pca の最大反復回数
    tol: float = 0.005           # |A_i - A_(i-1)|_F / |A_i|_F がこれ未満で収束
    cutoff_sigma: float = 5.0    # 輝線モデルに採用する S/N の閾値(0 なら全チャンネルを採用)
    # 時系列をこの長さ [s] ごとに区切って PCA する(論文 §4.3 は約 600 サンプル = 60 s)。null なら区切らない。
    # simulator.py(run_multibeam_simulator.py)だけが使う
    chunk_s: Optional[float] = None
    # 1 点観測の反復だけに効く(スキャンは時系列の MAD で雑音を測る。mapping.scan_model_fn)。line_detection.py を参照
    noise_estimator: str = "mad"        # mad / diff / masked
    detect_smooth_ch: list = dataclasses.field(default_factory=lambda: [1])   # 検出に使う平滑化の幅 [ch](複数可)
    detect_peak_fraction: float = 0.0   # 1 回目の閾値の下限(ピークに対する割合)。反復ごとに 0.7 倍にする。0 なら使わない
    detect_positive_only: bool = False  # true なら正の信号だけを輝線とする(放射輝線だけを仮定)
    model_smooth_ch: int = 1     # スキャンの輝線モデルで、判定前に周波数方向に平滑化する幅 [ch]


@dataclass
class EvaluationConfig:
    line_free_n_fwhm: float


@dataclass
class TelescopeConfig:
    """望遠鏡ビーム。beam_convolve = true なら正解キューブを空間方向にガウシアンで畳み込む"""

    beam_convolve: bool = False
    beam_fwhm_arcsec: float = 12.0   # 野辺山 45m・150 GHz を想定 要確認


@dataclass
class ScanConfig:
    """1 ビーム OTF スキャンの軌跡(段階 2-B)。run_step1.py では使わない"""

    mode: str = "single_point"         # single_point / x_scan / y_scan / basket_weave
    map_size_arcsec: float = 400.0     # スキャンする正方形領域の一辺 [arcsec]
    scan_speed_arcsec_s: float = 20.0  # スキャン速度 [arcsec/s]
    row_spacing_arcsec: float = 10.0   # スキャンライン(行)の間隔 [arcsec]
    center_ra_arcsec: float = 0.0      # スキャン領域の中心 [arcsec]
    center_dec_arcsec: float = 0.0


@dataclass
class MappingConfig:
    """タイムストリームから出力キューブを作るグリッディングの設定(段階 2-B)"""

    grid_pixel_arcsec: float = 10.0
    kernel: str = "gaussian"
    kernel_fwhm_arcsec: float = 15.0
    kernel_support_fwhm: float = 1.5             # カーネルを打ち切る半径(kernel_fwhm の何倍か)
    basket_weave_method: str = "weighted_mean"   # weighted_mean / fourier


@dataclass
class OtfConfig:
    """従来の OTF(変調なし・OFF 点を引く)の比較観測の設定。

    run_step2_otf_vs_fmlo.py と run_multibeam_simulator.py が使う(下の 3 つは run_multibeam_simulator.py だけ)
    """

    off_interval_rows: int = 1         # OFF 点を何行ごとに観測するか 要確認
    off_integration_s: float = 5.0     # 1 回の OFF 点の積分時間 [s] 要確認
    off_interpolation: str = "linear"  # linear(前後の OFF を時間で線形補間)/ nearest
    baseline_order: int = 1            # 輝線のないチャンネルで引く多項式ベースラインの次数(-1 なら引かない)
    tsys_k: Optional[float] = None     # OTF 観測だけの T_sys [K]。None なら noise.thermal.tsys_k と同じ
    off_transition_s: float = 10.0     # 天体と OFF 点の間の移動(片道)[s](論文 表 2 の t_tran^off)
    tile_size_arcsec: Optional[float] = None   # 地図をこの大きさ以下の区画に分ける。None なら分けない
    max_hours_per_night: float = 8.0   # 1 晩に観測する時間の上限 [h](仮の値)


@dataclass
class ComparisonConfig:
    """OTF と FMLO の比較図の積分範囲(輝線中心から ± 何 FWHM)。run_step2_otf_vs_fmlo.py だけが使う

    *_width_kms(全幅 [km/s])を指定すると、FWHM の倍数より優先する(論文と同じ絶対幅で比べるとき)。
    """

    single_half_width_fwhm: float = 1.0   # 単一スキャン(論文 Fig. 14 は 50.5 km/s 幅)
    basket_half_width_fwhm: float = 0.6   # basket weave(論文は 30.5 km/s 幅 = 約 0.6 倍)
    single_width_kms: Optional[float] = None
    basket_width_kms: Optional[float] = None


@dataclass
class RotationConfig:
    """ビーム配列(受信機)の回転角 θ(t)。ビーム b の空の位置は p_b(t) = c(t) + R(θ(t)) o_b

    fixed         : θ = start_deg(回さない)
    constant_rate : θ = start_deg + rate_deg_s × t(連続的に回す)
    per_pass      : θ = start_deg + step_deg × (パスの番号)(パスの間だけ回す)

    frame(sky_motion.enabled = true のときに意味を持つ):
      sky       : 上の角度は空(RA・Dec)に対する角度。自転による視野の回転は、受信機を逆に回して打ち消している
      telescope : 上の角度は望遠鏡に対する角度。空に対する角度は、視野の回転の分だけさらに変わる
    """

    mode: str = "fixed"
    start_deg: float = 0.0
    rate_deg_s: float = 0.0
    step_deg: float = 0.0
    frame: str = "sky"


def layout_offsets(layout, spacing_arcsec, grid_shape=(2, 2), hex_rings=1, line_n=2) -> np.ndarray:
    """ビーム配置からビームの相対座標 (n_beams, 2) [arcsec] を作る(配列中心が原点)

    grid : grid_shape = [n_x, n_y] の格子。隣のビームとの間隔 spacing。並びは x が速く変わる
           (2 × 2 なら [[-s/2, -s/2], [s/2, -s/2], [-s/2, s/2], [s/2, s/2]]。これまでの 2x2_50 と同じ順番)
    hex  : 中心 1 ビーム + 六角形の環 hex_rings 重(1 環で 7 ビーム、2 環で 19 ビーム)。隣との間隔 spacing
    line : RA 方向に line_n ビームを一列に並べる
    ビームの順番は乱数の割り当て(ビーム b の乱数)を決めるので、同じ設定なら毎回同じ順番になる。
    """
    s = float(spacing_arcsec)
    if layout == "grid":
        nx, ny = (int(v) for v in grid_shape)
        xs = (np.arange(nx) - (nx - 1) / 2.0) * s
        ys = (np.arange(ny) - (ny - 1) / 2.0) * s
        return np.array([[x, y] for y in ys for x in xs], dtype=float)
    if layout == "line":
        xs = (np.arange(int(line_n)) - (int(line_n) - 1) / 2.0) * s
        return np.column_stack([xs, np.zeros_like(xs)])
    if layout == "hex":
        pts = [(0, 0)]
        # 軸座標 (q, r) の 6 方向。環は「方向 4 に k 歩」の点から始め、方向 0〜5 に k 歩ずつ進むと一周する
        dirs = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
        for k in range(1, int(hex_rings) + 1):
            q, r = -k, k
            for dq, dr in dirs:
                for _ in range(k):
                    pts.append((q, r))
                    q, r = q + dq, r + dr
        q, r = np.array(pts, dtype=float).T
        return np.column_stack([s * (q + r / 2.0), s * (np.sqrt(3) / 2.0) * r])
    raise ValueError(f"未知の multibeam.layout です: {layout}")


@dataclass
class MultibeamConfig:
    """マルチビーム受信機(段階 2-C)

    ビームの位置(配列中心からの相対座標)の決め方は 2 通り:
      layout = explicit : offsets_arcsec [[ΔRA, ΔDec], ...] をそのまま使う
      layout = grid / hex / line : spacing_arcsec(隣のビームとの間隔)と grid_shape / hex_rings / line_n から作る
                                   (layout_offsets を参照)。このとき offsets_arcsec は使わない
    ビームの大きさは telescope.beam_fwhm_arcsec(全ビーム共通)。
    """

    offsets_arcsec: list = dataclasses.field(default_factory=lambda: [[0.0, 0.0]])
    # offsets_arcsec の軸(layout = explicit のとき):
    #   receiver : これまでどおり (ΔRA, ΔDec) と同じ向きの受信機座標(x = Az が減る向き、y = 天頂の向き)
    #   azel     : (ΔAz cos El, ΔEl)。+ΔAz は方位角が増える向き。受信機座標には x の符号を変えて直す
    offsets_frame: str = "receiver"
    layout: str = "explicit"
    spacing_arcsec: float = 50.0
    grid_shape: list = dataclasses.field(default_factory=lambda: [2, 2])
    hex_rings: int = 1
    line_n: int = 2
    rotation: RotationConfig = dataclasses.field(default_factory=RotationConfig)
    # 大気の時間変動のビーム間のずれ d(0 = 全ビーム共通)。ビーム b の変動 = sqrt(1 − d²) 共通 + d 独立
    atmosphere_decorrelation: float = 0.0
    # 雑音除去:per_beam = ビームごとに PCA、輝線モデルは全ビームの地図から(設計案の案 B)
    #           joint    = 全ビームのチャンネルを横に並べた 1 つの行列に PCA(案 C。大気の成分をビーム間で共有)
    removal_mode: str = "per_beam"

    @property
    def offsets(self) -> np.ndarray:
        if self.layout == "explicit":
            off = np.asarray(self.offsets_arcsec, dtype=float).reshape(-1, 2)
            return off * [-1.0, 1.0] if self.offsets_frame == "azel" else off
        return layout_offsets(self.layout, self.spacing_arcsec, self.grid_shape, self.hex_rings, self.line_n)

    @property
    def n_beams(self) -> int:
        return self.offsets.shape[0]


@dataclass
class TrajectoryConfig:
    """配列中心の軌跡(段階 2-C のスキャンパターン)。大きさ・速さは scan.map_size_arcsec・scan_speed_arcsec_s

    pattern:
      raster_x / raster_y / basket_weave : 往復ラスター。行数は total_time_s に収まる数にし、行間隔は
                                           map_size / (行数 - 1)。折り返しに turnaround_s かかり、その間は記録しない
      lissajous : x = A sin(s)、y = A sin(r s + φ)(A = lissajous_amplitude_arcsec、null なら map_size / 2、
                  r = lissajous_ratio。null なら観測時間全体でちょうど 1 回閉じる (N+1)/N を選ぶ = 最も密な図形)
      daisy     : 中心を通る花びら。r = R sin(s)、方位角 = daisy_precession × s(R = daisy_radius_arcsec)
      spiral    : 一定速度のアルキメデスらせん。外向き・内向きを spiral_n_cycles 回くり返す
    lissajous / daisy の s は一定の割合で進め、平均速度が scan_speed_arcsec_s になるようにする。
    """

    pattern: str = "basket_weave"
    # ラスターの行の向き。radec:RA・Dec に平行 / azel:天体を追尾しながら Az・El に平行(sky_motion が必要。
    # raster_x は Az 方向に走って El 方向にずらす。raster_y はその逆)
    frame: str = "radec"
    # ラスターの行間隔 [arcsec]。指定すると行数は領域を覆う最小の数になり、total_time_s は使わない
    row_spacing_arcsec: Optional[float] = None
    # 地図を n × n の区画に分け、1 区画ずつラスターする(1 = 分けない)。区画の一辺は map_size / n × tile_overlap。
    # Az-El に平行な行は自転で開くので、区画を小さくして重ねると隙間が埋まる
    tiles_per_side: int = 1
    tile_overlap: float = 1.0
    total_time_s: float = 2444.0        # 観測時間の合計(折り返しを含む)[s]。パターンの比較はこれをそろえる
    turnaround_s: float = 5.0           # ラスターの折り返し時間 [s](論文 表 2 の t_tran = 5 s)
    lissajous_ratio: Optional[float] = None
    lissajous_amplitude_arcsec: Optional[float] = None   # None なら map_size / 2
    lissajous_phase_deg: float = 90.0
    daisy_radius_arcsec: Optional[float] = None   # None なら map_size / 2
    daisy_precession: float = 0.0819
    spiral_radius_arcsec: Optional[float] = None  # None なら map_size / 2
    spiral_n_cycles: int = 2
    max_speed_arcsec_s: float = 100.0   # 望遠鏡の速度の上限(評価用の仮の値) 要確認
    max_accel_arcsec_s2: float = 20.0   # 加速度の上限(評価用の仮の値。50"/s の折り返しを 5 s で行う加速度) 要確認


@dataclass
class SkyMotionConfig:
    """地球の自転(日周運動)と、位置の誤差(段階 2-C)。くわしくは sky_motion.py

    enabled = false なら、空は止まっていて追尾は完璧とみなす(これまでと同じ計算)。
    観測の開始は start_utc(時刻)か start_hour_angle_h(時角 [h]。0 が南中)で指定する。両方あれば時角を使う。
    """

    enabled: bool = False
    site_lat_deg: float = 35.9447      # 野辺山 45m 要確認
    site_lon_deg: float = 138.4726     # 東経 要確認
    source_ra_deg: float = 0.0         # 地図の中心の天体の座標
    source_dec_deg: float = 0.0
    start_utc: Optional[str] = None    # 例 "2026-12-22T14:00:00"(時差の指定がなければ UTC。日本時間は +09:00 を付ける)
    start_hour_angle_h: Optional[float] = None
    focal_plane: str = "cassegrain"    # cassegrain(視野の回転 = 視差角だけ。45m は仰角の分は加わらない:2026-12-22 確認)/ nasmyth(± 仰角が加わる)
    nasmyth_sign: float = 1.0
    min_elevation_deg: float = 12.0    # 観測できる仰角の範囲(仮の値) 要確認
    max_elevation_deg: float = 85.0
    # 解析で使う位置の誤差
    correct_field_rotation: bool = True
    angle_error_deg: float = 0.0
    clock_error_s: float = 0.0
    sync_error_s: float = 0.0

    def __post_init__(self):
        if self.start_utc is not None:     # YAML は引用符のない時刻を datetime として読む
            self.start_utc = self.start_utc.isoformat() if hasattr(self.start_utc, "isoformat") else str(self.start_utc)


@dataclass
class CoverageConfig:
    """軌跡だけの評価(段階 2-C)の設定"""

    region_size_arcsec: float = 500.0   # 評価する領域(中心の正方形の一辺 / 円の直径)[arcsec]
    fine_pixel_arcsec: float = 3.0      # ビーム尺度のむら(筋)を見る細かいグリッド [arcsec]
    n_direction_bins: int = 6           # 走査方向の多様さを測るビン数(0〜180°)
    visit_block_s: float = 5.0          # 「別々の訪問」を数える時間の区切り [s]
    slow_speed_frac: float = 0.25       # 速度がこの割合 × scan_speed 未満を「遅い」とする


@dataclass
class Config:
    seed: int
    source: SourceConfig
    cube: CubeConfig
    pointing: PointingConfig
    spectrometer: SpectrometerConfig
    modulation: ModulationConfig
    observation: ObservationConfig
    noise: NoiseConfig
    removal: RemovalConfig
    evaluation: EvaluationConfig
    telescope: TelescopeConfig = dataclasses.field(default_factory=TelescopeConfig)
    scan: ScanConfig = dataclasses.field(default_factory=ScanConfig)
    mapping: MappingConfig = dataclasses.field(default_factory=MappingConfig)
    otf: OtfConfig = dataclasses.field(default_factory=OtfConfig)
    comparison: ComparisonConfig = dataclasses.field(default_factory=ComparisonConfig)
    multibeam: MultibeamConfig = dataclasses.field(default_factory=MultibeamConfig)
    trajectory: TrajectoryConfig = dataclasses.field(default_factory=TrajectoryConfig)
    coverage: CoverageConfig = dataclasses.field(default_factory=CoverageConfig)
    sky_motion: SkyMotionConfig = dataclasses.field(default_factory=SkyMotionConfig)

    @property
    def n_time(self) -> int:
        """時間サンプル数"""
        return int(round(self.observation.duration_s / self.modulation.dt_s))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, data, path=""):
    """辞書から dataclass を組み立てる。キーの過不足はエラー"""
    if not isinstance(data, dict):
        raise ValueError(f"設定 '{path}' は辞書である必要があります")
    hints = get_type_hints(cls)
    fields = dataclasses.fields(cls)
    names = [f.name for f in fields]
    required = [f.name for f in fields if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    unknown = set(data) - set(names)
    missing = set(required) - set(data)
    if unknown or missing:
        raise ValueError(
            f"設定 '{path or 'root'}' のキーが不正です: 未知={sorted(unknown)}, 不足={sorted(missing)}"
        )
    kwargs = {}
    for f in fields:
        name = f.name
        typ = hints[name]
        if name in data:
            value = data[name]
            if dataclasses.is_dataclass(typ):
                value = _build(typ, value, f"{path}.{name}".lstrip("."))
            elif typ is float and value is not None:
                value = float(value)
            kwargs[name] = value
        elif f.default is not dataclasses.MISSING:
            kwargs[name] = f.default
        elif f.default_factory is not dataclasses.MISSING:
            kwargs[name] = f.default_factory()
    return cls(**kwargs)


def _apply_override(data: dict, key: str, value, schema=None) -> None:
    """'noise.atmosphere.offset_k' のようなドット区切りのキーで値を上書きする

    schema(dataclass)を渡すと、YAML に書かれていなくても dataclass に定義された
    キー(既定値を持つ新しい設定項目)は上書きできる。どちらにも無いキーはエラー。
    """
    parts = key.split(".")
    node = data
    cls = schema
    for i, p in enumerate(parts):
        field_cls = None
        if cls is not None:
            hints = get_type_hints(cls)
            if p not in hints:
                raise KeyError(f"設定キー '{key}' は存在しません")
            field_cls = hints[p] if dataclasses.is_dataclass(hints[p]) else None
        last = i == len(parts) - 1
        if last:
            if p not in node and cls is None:
                raise KeyError(f"設定キー '{key}' は存在しません")
            node[p] = value
            return
        if not isinstance(node.get(p), dict):
            if field_cls is None or p in node:
                raise KeyError(f"設定キー '{key}' は存在しません")
            node[p] = {}   # YAML に無いセクション(既定値を持つもの)を作る
        node = node[p]
        cls = field_cls


def multibeam_n_beams(data: dict, overrides: Optional[dict] = None) -> int:
    """YAML の辞書と上書き(sweep の 1 項目など)から、ビーム数だけを求める(配置 layout にも対応)"""
    d = {"multibeam": copy.deepcopy(data.get("multibeam") or {})}
    for key, value in (overrides or {}).items():
        if key.startswith("multibeam."):
            _apply_override(d, key, value, schema=Config)
    return _build(MultibeamConfig, d["multibeam"], "multibeam").n_beams


def parse_set_args(items) -> dict:
    """コマンドラインの 'key=value' のリストを上書き用の辞書にする"""
    overrides = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set は key=value の形で指定してください: {item}")
        overrides[key.strip()] = yaml.safe_load(value)
    return overrides


def validate_observing(spectrometer: SpectrometerConfig, modulation: ModulationConfig,
                       noise: NoiseConfig, n_time: int) -> None:
    """観測処理(分光器・変調・雑音・観測時間)だけに関わる検証

    天体キューブの作り方に依存しないので、内部生成キューブと外部入力キューブで共用する。
    """
    if modulation.pattern not in PATTERNS:
        raise ValueError(f"modulation.pattern は {PATTERNS} のいずれかです")
    if noise.atmosphere.model not in ATMOSPHERE_MODELS:
        raise ValueError(f"noise.atmosphere.model は {ATMOSPHERE_MODELS} のいずれかです")
    if modulation.half_width_ch < 0:
        raise ValueError("half_width_ch と margin_ch は 0 以上である必要があります")
    if modulation.zigzag_step_ch < 1:
        raise ValueError("modulation.zigzag_step_ch は 1 以上である必要があります")
    if modulation.cycle_jitter and modulation.pattern != "zigzag":
        raise ValueError("modulation.cycle_jitter は pattern = zigzag のときだけ使えます")
    if 2 * modulation.max_abs_shift_ch >= spectrometer.n_channels:
        raise ValueError("変調幅が分光計の帯域以上になっています")
    atm = noise.atmosphere
    if atm.enabled and atm.model == "external" and not atm.external_path:
        raise ValueError("noise.atmosphere.model = external には noise.atmosphere.external_path が必要です")
    g = noise.fm_gain
    if not (g.period_mhz > 0 and 0 <= g.amplitude_frac < 1 and g.power_k >= 0):
        raise ValueError("noise.fm_gain は period_mhz > 0、0 <= amplitude_frac < 1、power_k >= 0 が必要です")
    if noise.instrument.rms_k < 0:
        raise ValueError("noise.instrument.rms_k は 0 以上である必要があります")
    if n_time < 2:
        raise ValueError("観測時間が短すぎます")


def validate(cfg: Config) -> None:
    if not BAND_MIN_GHZ <= cfg.source.center_freq_ghz <= BAND_MAX_GHZ:
        raise ValueError(
            f"source.center_freq_ghz は {BAND_MIN_GHZ}–{BAND_MAX_GHZ} GHz の範囲で指定してください"
        )
    for i, c in enumerate(cfg.source.components or []):
        if not (c.sigma_major_arcsec > 0 and (c.sigma_minor_arcsec is None or c.sigma_minor_arcsec > 0)
                and c.line_fwhm_kms > 0 and np.isfinite(c.peak_k)):
            raise ValueError(f"source.components[{i}] は sigma > 0、line_fwhm_kms > 0、有限の peak_k が必要です")
    if cfg.source.components is not None and not cfg.source.components:
        raise ValueError("source.components を使うときは 1 つ以上の成分が必要です")
    for key in ("single_width_kms", "basket_width_kms"):
        v = getattr(cfg.comparison, key)
        if v is not None and not v > 0:
            raise ValueError(f"comparison.{key} は正の値か null です")
    if cfg.removal.mean_mode not in MEAN_MODES:
        raise ValueError(f"removal.mean_mode は {MEAN_MODES} のいずれかです")
    if cfg.cube.margin_ch < 0:
        raise ValueError("half_width_ch と margin_ch は 0 以上である必要があります")
    r = cfg.removal
    if r.method not in REMOVAL_METHODS:
        raise ValueError(f"removal.method は {REMOVAL_METHODS} のいずれかです")
    if r.n_components < 0:
        raise ValueError("removal.n_components は 0 以上である必要があります")
    if r.max_iter < 1 or not r.tol > 0 or r.cutoff_sigma < 0 or r.model_smooth_ch < 1:
        raise ValueError("removal.max_iter >= 1、tol > 0、cutoff_sigma >= 0、model_smooth_ch >= 1 が必要です")
    from .line_detection import NOISE_ESTIMATORS
    if r.noise_estimator not in NOISE_ESTIMATORS:
        raise ValueError(f"removal.noise_estimator は {NOISE_ESTIMATORS} のいずれかです")
    if not 0 <= r.detect_peak_fraction < 1:
        raise ValueError("removal.detect_peak_fraction は 0 以上 1 未満です")
    if not r.detect_smooth_ch or any(int(w) != w or w < 1 for w in r.detect_smooth_ch):
        raise ValueError("removal.detect_smooth_ch は 1 以上の整数のリストです")
    if cfg.telescope.beam_convolve and not cfg.telescope.beam_fwhm_arcsec > 0:
        raise ValueError("telescope.beam_fwhm_arcsec は正の値である必要があります")
    sc = cfg.scan
    if sc.mode not in SCAN_MODES:
        raise ValueError(f"scan.mode は {SCAN_MODES} のいずれかです")
    if not (sc.map_size_arcsec > 0 and sc.scan_speed_arcsec_s > 0 and sc.row_spacing_arcsec > 0):
        raise ValueError("scan.map_size_arcsec / scan_speed_arcsec_s / row_spacing_arcsec は正の値です")
    m = cfg.mapping
    if m.kernel not in MAPPING_KERNELS:
        raise ValueError(f"mapping.kernel は {MAPPING_KERNELS} のいずれかです")
    if m.basket_weave_method not in BASKET_WEAVE_METHODS:
        raise ValueError(f"mapping.basket_weave_method は {BASKET_WEAVE_METHODS} のいずれかです")
    if not (m.grid_pixel_arcsec > 0 and m.kernel_fwhm_arcsec > 0 and m.kernel_support_fwhm > 0):
        raise ValueError("mapping.grid_pixel_arcsec / kernel_fwhm_arcsec / kernel_support_fwhm は正の値です")
    o = cfg.otf
    if o.off_interval_rows < 1 or not o.off_integration_s > 0 or o.baseline_order < -1:
        raise ValueError("otf.off_interval_rows >= 1、off_integration_s > 0、baseline_order >= -1 が必要です")
    if not (cfg.comparison.single_half_width_fwhm > 0 and cfg.comparison.basket_half_width_fwhm > 0):
        raise ValueError("comparison の積分範囲は正の値です")
    if not (o.off_transition_s >= 0 and o.max_hours_per_night > 0 and (o.tile_size_arcsec is None or o.tile_size_arcsec > 0)):
        raise ValueError("otf.off_transition_s >= 0、max_hours_per_night > 0、tile_size_arcsec は正の値か null です")
    if not 0 <= cfg.modulation.dead_time_s < cfg.modulation.dt_s:
        raise ValueError("modulation.dead_time_s は 0 以上 dt_s 未満です")
    if o.tsys_k is not None and o.tsys_k <= 0:
        raise ValueError("otf.tsys_k は正の値か null です")
    if o.off_interpolation not in OFF_INTERPOLATIONS:
        raise ValueError(f"otf.off_interpolation は {OFF_INTERPOLATIONS} のいずれかです")
    validate_multibeam(cfg)
    validate_sky_motion(cfg)
    validate_observing(cfg.spectrometer, cfg.modulation, cfg.noise, cfg.n_time)


def validate_multibeam(cfg: Config) -> None:
    """マルチビーム・軌跡・被覆評価の設定(段階 2-C)の検証"""
    mb = cfg.multibeam
    if mb.layout not in MULTIBEAM_LAYOUTS:
        raise ValueError(f"multibeam.layout は {MULTIBEAM_LAYOUTS} のいずれかです")
    if mb.layout == "explicit":
        try:
            off = np.asarray(mb.offsets_arcsec, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("multibeam.offsets_arcsec は [[ΔRA, ΔDec], ...] の数値のリストです")
        if off.ndim != 2 or off.shape[1] != 2 or off.shape[0] < 1 or not np.all(np.isfinite(off)):
            raise ValueError("multibeam.offsets_arcsec は [[ΔRA, ΔDec], ...](1 ビーム以上)の形です")
    else:
        if not (np.isfinite(mb.spacing_arcsec) and mb.spacing_arcsec > 0):
            raise ValueError("multibeam.spacing_arcsec は正の値です")
        gs = np.asarray(mb.grid_shape)
        if gs.shape != (2,) or np.any(gs < 1) or np.any(gs != np.round(gs)):
            raise ValueError("multibeam.grid_shape は [n_x, n_y](1 以上の整数)です")
        if not (int(mb.hex_rings) == mb.hex_rings and mb.hex_rings >= 0 and int(mb.line_n) == mb.line_n
                and mb.line_n >= 1):
            raise ValueError("multibeam.hex_rings は 0 以上、line_n は 1 以上の整数です")
    # ビームの大きさに対して正解キューブの画素が粗すぎないか(FWHM を 2.5 画素以上で表す)。
    # 速さ優先のテストでは粗い画素を使うので、止めずに警告だけ出す
    if cfg.telescope.beam_convolve and cfg.telescope.beam_fwhm_arcsec < 2.5 * cfg.cube.pixel_arcsec:
        import warnings
        warnings.warn(f"telescope.beam_fwhm_arcsec = {cfg.telescope.beam_fwhm_arcsec}\" に対して "
                      f"cube.pixel_arcsec = {cfg.cube.pixel_arcsec}\" が粗い(FWHM / 2.5 以下を推奨)", stacklevel=2)
    if mb.offsets_frame not in OFFSETS_FRAMES:
        raise ValueError(f"multibeam.offsets_frame は {OFFSETS_FRAMES} のいずれかです")
    if mb.offsets_frame == "azel" and (mb.layout != "explicit" or mb.rotation.frame != "telescope"):
        raise ValueError("multibeam.offsets_frame = azel には layout = explicit と rotation.frame = telescope が必要です")
    if mb.rotation.mode not in ROTATION_MODES:
        raise ValueError(f"multibeam.rotation.mode は {ROTATION_MODES} のいずれかです")
    if not 0.0 <= mb.atmosphere_decorrelation <= 1.0:
        raise ValueError("multibeam.atmosphere_decorrelation は 0〜1 です")
    if mb.removal_mode not in MULTIBEAM_REMOVAL_MODES:
        raise ValueError(f"multibeam.removal_mode は {MULTIBEAM_REMOVAL_MODES} のいずれかです")
    t = cfg.trajectory
    if t.pattern not in TRAJECTORY_PATTERNS:
        raise ValueError(f"trajectory.pattern は {TRAJECTORY_PATTERNS} のいずれかです")
    is_raster = t.pattern in ("raster_x", "raster_y", "basket_weave")
    if t.frame not in TRAJECTORY_FRAMES:
        raise ValueError(f"trajectory.frame は {TRAJECTORY_FRAMES} のいずれかです")
    if t.frame == "azel" and not (is_raster and cfg.sky_motion.enabled):
        raise ValueError("trajectory.frame = azel はラスターと sky_motion.enabled = true のときだけ使えます")
    if t.row_spacing_arcsec is not None and not (is_raster and t.row_spacing_arcsec > 0):
        raise ValueError("trajectory.row_spacing_arcsec は正の値か null で、ラスターのときだけ使えます")
    if int(t.tiles_per_side) != t.tiles_per_side or t.tiles_per_side < 1 or not t.tile_overlap >= 1:
        raise ValueError("trajectory.tiles_per_side は 1 以上の整数、tile_overlap は 1 以上です")
    if t.tiles_per_side > 1 and (t.pattern not in ("raster_x", "raster_y") or t.row_spacing_arcsec is None):
        raise ValueError("trajectory.tiles_per_side > 1 は raster_x / raster_y と row_spacing_arcsec の指定が必要です")
    if cfg.removal.chunk_s is not None and not cfg.removal.chunk_s > 0:
        raise ValueError("removal.chunk_s は正の値か null です")
    if not (t.total_time_s > 0 and t.turnaround_s >= 0 and t.daisy_precession > 0
            and t.spiral_n_cycles >= 1 and t.max_speed_arcsec_s > 0 and t.max_accel_arcsec_s2 > 0):
        raise ValueError("trajectory の時間・比・回数・上限は正の値です(turnaround_s は 0 以上)")
    for key in ("lissajous_ratio", "lissajous_amplitude_arcsec", "daisy_radius_arcsec", "spiral_radius_arcsec"):
        v = getattr(t, key)
        if v is not None and not v > 0:
            raise ValueError(f"trajectory.{key} は正の値か null です")
    c = cfg.coverage
    if not (c.region_size_arcsec > 0 and c.fine_pixel_arcsec > 0 and c.n_direction_bins >= 2
            and c.visit_block_s > 0 and 0 < c.slow_speed_frac < 1):
        raise ValueError("coverage の値が不正です(正の値、n_direction_bins >= 2、0 < slow_speed_frac < 1)")


def validate_sky_motion(cfg: Config) -> None:
    """自転と位置の誤差の設定の検証"""
    sm, rot = cfg.sky_motion, cfg.multibeam.rotation
    if rot.frame not in ROTATION_FRAMES:
        raise ValueError(f"multibeam.rotation.frame は {ROTATION_FRAMES} のいずれかです")
    if not sm.enabled:
        # 効かない設定を黙って無視しない
        if rot.frame == "telescope":
            raise ValueError("multibeam.rotation.frame = telescope には sky_motion.enabled = true が必要です")
        if not sm.correct_field_rotation or sm.angle_error_deg or sm.clock_error_s or sm.sync_error_s:
            raise ValueError("sky_motion の位置の誤差は sky_motion.enabled = true のときだけ使えます")
        return
    if sm.focal_plane not in FOCAL_PLANES:
        raise ValueError(f"sky_motion.focal_plane は {FOCAL_PLANES} のいずれかです")
    if sm.nasmyth_sign not in (1, -1):
        raise ValueError("sky_motion.nasmyth_sign は 1 か -1 です")
    if not (-90 <= sm.site_lat_deg <= 90 and -90 < sm.source_dec_deg < 90):
        raise ValueError("sky_motion の緯度・赤緯の範囲が不正です")
    if not 0 <= sm.min_elevation_deg < sm.max_elevation_deg <= 90:
        raise ValueError("sky_motion は 0 <= min_elevation_deg < max_elevation_deg <= 90 が必要です")
    if sm.start_hour_angle_h is None:
        if sm.start_utc is None:
            raise ValueError("sky_motion には start_utc か start_hour_angle_h が必要です")
        from .sky_motion import parse_utc
        try:
            parse_utc(sm.start_utc)
        except ValueError:
            raise ValueError(f"sky_motion.start_utc を読めません: {sm.start_utc}(例 2026-12-22T14:00:00)")


def config_from_dict(data: dict, overrides: Optional[dict] = None) -> Config:
    """YAML を読んだ辞書(と上書き)から Config を作って検証する。data は変更しない"""
    data = copy.deepcopy(data)
    for key, value in (overrides or {}).items():
        _apply_override(data, key, value, schema=Config)
    cfg = _build(Config, data)
    validate(cfg)
    return cfg


def read_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} は辞書形式の YAML である必要があります")
    return data


def load_config(path=None, overrides: Optional[dict] = None) -> Config:
    """YAML を読み込んで Config を返す

    overrides: {'source.line_fwhm_kms': 100.0} のようなドット区切りキーの上書き
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    return config_from_dict(read_yaml(path), overrides)


# 乱数を使う成分の名前。順番を変えると既存成分の乱数列が変わるので、追加は末尾に行う
# (SeedSequence.spawn の i 番目の子は、全体の個数によらず同じになる)
RNG_NAMES = ("modulation", "thermal", "atmosphere", "instrument")

# スキャンの各パス(x_scan / y_scan)の乱数を、固定点観測(spawn_rngs(seed))と
# 重ならない系列から作るための spawn_key のオフセット
_PASS_KEY_OFFSET = 1000


def spawn_rngs(seed: int, pass_index: Optional[int] = None) -> dict:
    """シードから成分ごとに独立した乱数生成器を作る

    ある成分の設定を変えても、他の成分の乱数列は変わらない。
    pass_index を与えると、スキャンのパスごとに別の(互いに独立な)乱数列になる。
    """
    if pass_index is None:
        root = np.random.SeedSequence(seed)
    else:
        root = np.random.SeedSequence(seed, spawn_key=(_PASS_KEY_OFFSET + int(pass_index),))
    children = root.spawn(len(RNG_NAMES))
    return {name: np.random.default_rng(s) for name, s in zip(RNG_NAMES, children)}
