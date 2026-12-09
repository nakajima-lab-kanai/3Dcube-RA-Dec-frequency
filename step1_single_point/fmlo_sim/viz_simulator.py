"""一連のシミュレーター(run_simulator.py)の可視化

PNG(1 関数 1 図。軸ラベルに単位を付ける)と、ブラウザで操作できる HTML(plotly)を出す。
天球面のマップは論文と同じく RA を東が左(右に行くほど RA が小さい)に描く。
"""
from __future__ import annotations

import numpy as np

from .plotting import (BLUE, CMAP_DIV, INK, INK_SECONDARY, MUTED, ORANGE, AQUA, SERIES_COLORS, _map_extent,
                       _save, _signed_limits, _sky_axes, plt)

CMAP_MAP = "viridis"


def _channel_index(vel_kms, v):
    return int(np.argmin(np.abs(vel_kms - v)))


# ---------------------------------------------------------------------------
# 1. 正解キューブ
# ---------------------------------------------------------------------------

def plot_truth_cube(path, cube, ra, dec, vel_kms, line_mask, dv_kms, passes, channel_vels):
    """正解キューブ:積分強度・中心スペクトル・位置速度図・チャンネルマップ"""
    nc = len(channel_vels)
    top = ["mom0"] * nc + ["spec"] * nc + ["pv"] * nc            # 上段 3 枚・下段 nc 枚を同じ幅の格子に置く
    bottom = [f"c{i}" for i in range(nc) for _ in range(3)]
    # この図は自動レイアウト(constrained_layout)が収まらないので、余白を手で決める
    fig, axd = plt.subplot_mosaic([top, bottom], figsize=(4.4 * nc, 10.0), layout="none",
                                  gridspec_kw=dict(wspace=2.2, hspace=0.35, left=0.05, right=0.93,
                                                   top=0.95, bottom=0.07))
    ext = _map_extent(ra, dec)
    mom0 = cube[:, :, line_mask].sum(axis=2) * dv_kms
    ax = axd["mom0"]
    im = ax.imshow(mom0.T, origin="lower", cmap=CMAP_MAP, extent=ext)
    for p, c in zip(passes, ["white", ORANGE]):
        ra_p, dec_p = p.ra_arcsec, p.dec_arcsec
        ax.plot([ra_p.min(), ra_p.max(), ra_p.max(), ra_p.min(), ra_p.min()],
                [dec_p.min(), dec_p.min(), dec_p.max(), dec_p.max(), dec_p.min()], color=c, lw=1.0, ls="--")
    _sky_axes(ax, ra, dec)
    ax.set_title("Ground truth: integrated intensity (dashed = scanned area)")
    fig.colorbar(im, ax=ax, label="Integrated intensity (K km/s)")

    i0, j0 = int(np.argmin(np.abs(ra))), int(np.argmin(np.abs(dec)))
    ax = axd["spec"]
    ax.plot(vel_kms, cube[i0, j0], color=BLUE)
    ax.set_xlim(vel_kms[line_mask].min() * 2, vel_kms[line_mask].max() * 2)
    ax.set_xlabel("Velocity relative to line center (km/s)")
    ax.set_ylabel("Intensity (K)")
    ax.set_title("Spectrum at the map center (beam-convolved)")
    ax.grid(True)

    ax = axd["pv"]
    sel = (vel_kms >= vel_kms[line_mask].min() * 2) & (vel_kms <= vel_kms[line_mask].max() * 2)
    v = vel_kms[sel]
    im = ax.imshow(cube[:, j0, sel].T, origin="lower", aspect="auto", cmap=CMAP_MAP,
                   extent=[ra[0], ra[-1], v.min(), v.max()] if v[0] < v[-1] else [ra[0], ra[-1], v[-1], v[0]])
    ax.set_xlim(ra[-1], ra[0])
    ax.set_xlabel("Relative RA (arcsec)")
    ax.set_ylabel("Velocity (km/s)")
    ax.set_title("Position-velocity diagram (Dec = 0)")
    fig.colorbar(im, ax=ax, label="Intensity (K)")

    vmax = float(cube.max())
    for i, vv in enumerate(channel_vels):
        ax = axd[f"c{i}"]
        k = _channel_index(vel_kms, vv)
        im = ax.imshow(cube[:, :, k].T, origin="lower", cmap=CMAP_MAP, vmin=0, vmax=vmax, extent=ext)
        _sky_axes(ax, ra, dec)
        ax.set_title(f"Channel map: v = {vel_kms[k]:+.1f} km/s")
        if i:
            ax.set_ylabel("")
    cax = fig.add_axes([0.945, 0.07, 0.01, 0.36])
    fig.colorbar(im, cax=cax, label="Intensity (K)")
    _save(fig, path)


# ---------------------------------------------------------------------------
# 2. FMLO 観測
# ---------------------------------------------------------------------------

def plot_fmlo_observation(path, snap, channel_width_mhz):
    """シフトの並び・指向位置・変調後の天体信号(分光器チャンネル)と復調後(空の周波数)"""
    t, sh = snap["time_s"], snap["shifts_ch"]
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    ax = axs[0, 0]
    n = min(t.size, 30)
    ax.step(t[:n], sh[:n], where="mid", color=BLUE, marker="o", ms=3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("LO frequency shift (ch)")
    ax.set_title(f"FMLO shift pattern (first {n} samples)")
    ax.grid(True)
    sec = ax.secondary_yaxis("right", functions=(lambda x: x * channel_width_mhz,
                                                 lambda y: y / channel_width_mhz))
    sec.set_ylabel("LO frequency shift (MHz)")

    ax = axs[0, 1]
    ax.plot(snap["time_s"], snap["ra"], color=BLUE, label="RA offset")
    ax.plot(snap["time_s"], snap["dec"], color=ORANGE, label="Dec offset")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pointing offset (arcsec)")
    ax.set_title(f"{snap['name']}: pointing during the plotted window")
    ax.legend(loc="best")
    ax.grid(True)

    c0, c1 = snap["ch_range"]
    sig = snap["signal"][:, c0:c1]
    dt = t[1] - t[0]
    im = axs[1, 0].imshow(sig, aspect="auto", origin="lower", cmap=CMAP_MAP, interpolation="nearest",
                          extent=[c0 - 0.5, c1 - 0.5, t[0], t[-1] + dt], vmin=0)
    axs[1, 0].set_xlabel("Spectrometer channel (ch)")
    axs[1, 0].set_ylabel("Time (s)")
    axs[1, 0].set_title("Modulated source signal (spectrometer frame): the line jumps between 4 positions")
    fig.colorbar(im, ax=axs[1, 0], label="Intensity (K)")

    f0, f1 = snap["wide_range"]
    d = snap["signal_demod"][:, f0:f1]
    im = axs[1, 1].imshow(np.ma.masked_invalid(d), aspect="auto", origin="lower", cmap=CMAP_MAP,
                          interpolation="nearest", extent=[f0 - 0.5, f1 - 0.5, t[0], t[-1] + dt], vmin=0)
    axs[1, 1].set_xlabel("Sky-frequency channel (wide grid, ch)")
    axs[1, 1].set_ylabel("Time (s)")
    axs[1, 1].set_title("Same signal demodulated (sky frame): the line stays fixed")
    fig.colorbar(im, ax=axs[1, 1], label="Intensity (K)")
    _save(fig, path)


# ---------------------------------------------------------------------------
# 3. 雑音
# ---------------------------------------------------------------------------

def plot_noise(path, snap, full_common: dict, dt_s):
    """雑音成分の時間 × チャンネル図(窓)と、全チャンネル平均の時間変化(パス全体)"""
    names = [k for k in ("thermal", "atmosphere", "instrument") if k in snap["noise"]]
    panels = [(f"Noise: {k}", snap["noise"][k]) for k in names]
    panels.append(("Observed = signal + all noise", snap["observed"]))
    fig = plt.figure(figsize=(6 * len(panels), 10.5))
    gs = fig.add_gridspec(2, len(panels))
    t = snap["time_s"]
    dt = t[1] - t[0]
    for i, (title, tod) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        vmin, vmax = _signed_limits(tod)
        im = ax.imshow(tod, aspect="auto", origin="lower", cmap=CMAP_DIV if "thermal" in title else CMAP_MAP,
                       vmin=vmin, vmax=vmax, interpolation="nearest",
                       extent=[-0.5, tod.shape[1] - 0.5, t[0], t[-1] + dt])
        ax.set_title(title)
        ax.set_xlabel("Spectrometer channel (ch)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, label="Intensity (K)")
    ax = fig.add_subplot(gs[1, :])
    for (k, series), c in zip(full_common.items(), SERIES_COLORS):
        tt = np.arange(series.size) * dt_s
        ax.plot(tt, series - np.mean(series), color=c, lw=0.8, label=f"{k} (mean {np.mean(series):.2f} K removed)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Channel-averaged intensity − its mean (K)")
    ax.set_title(f"{snap['name']}: channel-averaged time series over the whole pass")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True)
    _save(fig, path)


# ---------------------------------------------------------------------------
# 4. 反復 PCA
# ---------------------------------------------------------------------------

def plot_iterative_pca(path, snap, iter_info: dict):
    """反復 PCA:収束の様子と、除去前・相関成分 C・輝線モデル A・除去後 X − C(窓)"""
    fig = plt.figure(figsize=(24, 10.5))
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, :2])
    for (name, info), c in zip(iter_info.items(), [BLUE, ORANGE]):
        rc = [np.nan if r is None else r for r in info["rel_change"]]
        ax.semilogy(np.arange(1, len(rc) + 1), rc, marker="o", color=c,
                    label=f"{name}: {info['n_iter']} iterations, converged = {info['converged']}")
        ax.axhline(info["tol"], color=MUTED, ls="--", lw=0.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative change of the line model |ΔA|/|A|")
    ax.set_title("Convergence of iterative PCA (dashed = tolerance)")
    ax.legend(loc="best")
    ax.grid(True, which="both")
    ax = fig.add_subplot(gs[0, 2:])
    for (name, info), c in zip(iter_info.items(), [BLUE, ORANGE]):
        ax.plot(np.arange(1, len(info["model_norm"]) + 1), info["model_norm"], marker="o", color=c, label=name)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Line model norm |A|_F (K)")
    ax.set_title("Size of the line model at each iteration")
    ax.legend(loc="best")
    ax.grid(True)
    t = snap["time_s"]
    dt = t[1] - t[0]
    panels = [("Observed X", snap["observed"], CMAP_MAP), ("Correlated part C (removed)", snap["removed"], CMAP_MAP),
              ("Line model A", snap["model"], CMAP_MAP), ("Cleaned X − C", snap["cleaned"], CMAP_DIV)]
    for i, (title, tod, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        vmin, vmax = _signed_limits(tod) if cmap is CMAP_DIV else (np.percentile(tod, 0.5), np.percentile(tod, 99.5))
        im = ax.imshow(tod, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                       extent=[-0.5, tod.shape[1] - 0.5, t[0], t[-1] + dt])
        ax.set_title(f"{snap['name']}: {title}")
        ax.set_xlabel("Spectrometer channel (ch)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, label="Intensity (K)")
    _save(fig, path)


# ---------------------------------------------------------------------------
# 5. 再構成キューブ
# ---------------------------------------------------------------------------

def plot_cube_comparison(path, cubes: dict, ra, dec, vel_kms, line_mask, dv_kms, channel_vels, residual_of):
    """行 = 正解(出力グリッド)/ 再構成 / 残差、列 = 積分強度とチャンネルマップ

    cubes : {'Ground truth (on map grid)': c, 'Reconstructed': c}
    residual_of : (a, b) の名前。残差 = cubes[a] − cubes[b]
    """
    a, b = residual_of
    rows = list(cubes) + [f"Residual: {a} − {b}"]
    data = dict(cubes)
    data[rows[-1]] = cubes[a] - cubes[b]
    ncol = 1 + len(channel_vels)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(4.2 * ncol, 4.0 * len(rows)), squeeze=False)
    ext = _map_extent(ra, dec)
    mom = {k: np.nansum(v[:, :, line_mask], axis=2) * dv_kms for k, v in data.items()}
    vmax_m = max(float(np.nanmax(mom[k])) for k in cubes)
    vmax_c = max(float(np.nanmax(v[:, :, line_mask])) for v in cubes.values())
    r_m = float(np.nanpercentile(np.abs(mom[rows[-1]]), 99.5)) or 1.0
    r_c = float(np.nanpercentile(np.abs(data[rows[-1]][:, :, line_mask]), 99.5)) or 1.0
    for i, r in enumerate(rows):
        resid = i == len(rows) - 1
        cmap = CMAP_DIV if resid else CMAP_MAP
        ax = axs[i, 0]
        im = ax.imshow(mom[r].T, origin="lower", cmap=cmap, extent=ext,
                       vmin=-r_m if resid else 0, vmax=r_m if resid else vmax_m)
        ax.set_title(f"{r}\nintegrated intensity")
        fig.colorbar(im, ax=ax, label="K km/s")
        for j, vv in enumerate(channel_vels, start=1):
            k = _channel_index(vel_kms, vv)
            ax = axs[i, j]
            im = ax.imshow(data[r][:, :, k].T, origin="lower", cmap=cmap, extent=ext,
                           vmin=-r_c if resid else 0, vmax=r_c if resid else vmax_c)
            ax.set_title(f"v = {vel_kms[k]:+.1f} km/s")
            fig.colorbar(im, ax=ax, label="K")
        for ax in axs[i]:
            _sky_axes(ax, ra, dec)
    _save(fig, path)


def plot_spectra(path, vel_kms, valid, spectra_by_pos: dict, vlim):
    """位置ごとの再構成スペクトルと正解"""
    n = len(spectra_by_pos)
    fig, axs = plt.subplots(1, n, figsize=(7.5 * n, 4.8), squeeze=False)
    styles = {"Ground truth (on map grid)": (INK, "-", 1.6), "Reference (noise-free, same gridding)": (INK_SECONDARY, "--", 1.2),
              "Reconstructed": (BLUE, "-", 0.9)}
    for ax, (pos, specs) in zip(axs[0], spectra_by_pos.items()):
        for k, s in specs.items():
            c, ls, lw = styles.get(k, (AQUA, "-", 0.9))
            ax.plot(vel_kms[valid], s[valid], color=c, ls=ls, lw=lw, label=k)
        ax.set_xlim(*vlim)
        ax.set_xlabel("Velocity relative to line center (km/s)")
        ax.set_ylabel("Intensity (K)")
        ax.set_title(f"Spectrum at {pos}")
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8)
    _save(fig, path)


# ---------------------------------------------------------------------------
# 対話 HTML(plotly)
# ---------------------------------------------------------------------------

def write_channel_viewer(path, cubes: dict, ra, dec, vel_kms, channels, title):
    """チャンネルのスライダーで動かせるマップ(正解・再構成・残差を横に並べる)"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    names = list(cubes)
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, horizontal_spacing=0.06)
    zmax = max(float(np.nanmax(cubes[n][:, :, channels])) for n in names if "Residual" not in n)
    rmax = max([float(np.nanpercentile(np.abs(cubes[n][:, :, channels]), 99.5)) for n in names if "Residual" in n]
               + [1e-6])

    def traces(k):
        out = []
        for i, n in enumerate(names):
            resid = "Residual" in n
            out.append(go.Heatmap(
                z=cubes[n][:, :, k].T, x=ra, y=dec, zmin=-rmax if resid else 0, zmax=rmax if resid else zmax,
                colorscale="RdBu_r" if resid else "Viridis",
                colorbar=dict(title="K", x=(i + 1) / len(names) - 0.02, len=0.8), hovertemplate=
                "RA %{x:.0f}\"<br>Dec %{y:.0f}\"<br>%{z:.3f} K<extra></extra>"))
        return out

    for i, tr in enumerate(traces(channels[len(channels) // 2])):
        fig.add_trace(tr, row=1, col=i + 1)
    frames = [go.Frame(data=traces(k), name=str(k), traces=list(range(len(names)))) for k in channels]
    fig.frames = frames
    steps = [dict(method="animate", label=f"{vel_kms[k]:+.1f}",
                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for k in channels]
    fig.update_layout(
        title=title, height=520, width=520 * len(names),
        sliders=[dict(active=len(channels) // 2, steps=steps, currentvalue=dict(prefix="Velocity (km/s): "),
                      pad=dict(t=40))],
        updatemenus=[dict(type="buttons", showactive=False, x=0, y=-0.15, buttons=[
            dict(label="Play", method="animate",
                 args=[None, dict(frame=dict(duration=120, redraw=True), fromcurrent=True)]),
            dict(label="Pause", method="animate",
                 args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])])
    for i in range(len(names)):
        fig.update_xaxes(title_text="Relative RA (arcsec)", autorange="reversed", row=1, col=i + 1)
        fig.update_yaxes(title_text="Relative Dec (arcsec)", scaleanchor=f"x{i + 1 if i else ''}", row=1, col=i + 1)
    fig.write_html(path, include_plotlyjs=True, auto_play=False)


def write_cube_3d(path, cubes: dict, ra, dec, vel_kms, channels, levels_frac=(0.1, 0.3, 0.6), title="", ncols=None):
    """等値面で描いた 3D キューブ(マウスで回転)。cubes の順にパネルを並べる(ncols 列で折り返す)。
    等値面の高さは最初のキューブ(正解)のピークに対する割合で、全パネル共通"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    names = list(cubes)
    ncols = ncols or len(names)
    nrows = -(-len(names) // ncols)
    fig = make_subplots(rows=nrows, cols=ncols, specs=[[{"type": "scene"}] * ncols] * nrows, subplot_titles=names,
                        vertical_spacing=0.06, horizontal_spacing=0.02)
    rr, dd, vv = np.meshgrid(ra, dec, vel_kms[channels], indexing="ij")
    peak = float(np.nanmax(cubes[names[0]][:, :, channels]))
    for i, n in enumerate(names):
        v = np.nan_to_num(cubes[n][:, :, channels], nan=0.0)
        fig.add_trace(go.Isosurface(
            x=rr.ravel(), y=dd.ravel(), z=vv.ravel(), value=v.ravel(),
            isomin=levels_frac[0] * peak, isomax=levels_frac[-1] * peak, surface_count=len(levels_frac),
            opacity=0.35, colorscale="Viridis", caps=dict(x_show=False, y_show=False, z_show=False),
            cmin=levels_frac[0] * peak, cmax=levels_frac[-1] * peak,
            showscale=i == len(names) - 1, colorbar=dict(title="K")), row=i // ncols + 1, col=i % ncols + 1)
    scene = dict(xaxis=dict(title="RA (arcsec)", autorange="reversed"), yaxis=dict(title="Dec (arcsec)"),
                 zaxis=dict(title="Velocity (km/s)"), aspectmode="cube")
    fig.update_layout(title=title, height=650 * nrows, width=650 * ncols,
                      **{f"scene{'' if i == 0 else i + 1}": scene for i in range(len(names))})
    fig.write_html(path, include_plotlyjs=True)
