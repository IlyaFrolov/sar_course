import math
from typing import Optional
import os

from numpy.fft import fftshift
import numpy as np
import matplotlib.pyplot as plt

from .sar_model import (
    PulseModel,
    MotionModel,
    AttitudeModel,
    SarParameters,
    Reflector
)
from .processing import SynthesisDebugData, DopplerCentroidEstimation
from .analysis import ResponseAnalysis, ResponseSlice, TheoreticalParameters


def draw_pulse(pulse: PulseModel) -> plt.Figure:
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))

    br = pulse.bandwidth
    tp = pulse.duration

    fs = 10 * br
    t = np.arange(-0.1 * tp, 1.1 * tp, 1 / fs)
    s = pulse.calculate_samples(t=t)

    funcs = (np.real, np.imag)
    titles = ("Действительная часть сигнала", "Мнимая часть сигнала")

    for ax, func, title in zip(axs, funcs, titles):
        ax.plot(1e6 * t, func(s))
        ax.grid()
        ax.set_xlabel("время, мкс")
        ax.set_title(title)

    fig.suptitle("модель зондирующего импульса")

    return fig


def draw_frame(
        origin: np.ndarray,
        ex: np.ndarray,
        ey: np.ndarray,
        ez: np.ndarray,
        labels: tuple[str, str, str],
        ax: plt.Axes):
    colors = ("r", "g", "b")
    vectors = (ex, ey, ez)
    for e, color, label in zip(vectors, colors, labels):
        ax.quiver([origin[0]], [origin[1]], [origin[2]], [e[0]], [e[1]], [e[2]], colors=color)
        r = origin + 1.05 * e
        ax.text(*r, s=label)


def draw_global_frame(
        scale: float,
        ax: plt.Axes):
    draw_frame(
        origin=np.array([0.0, 0.0, 0.0]),
        ex=scale * np.array([1.0, 0.0, 0.0]),
        ey=scale * np.array([0.0, 1.0, 0.0]),
        ez=scale * np.array([0.0, 0.0, 1.0]),
        labels=("X", "Y", "Z"),
        ax=ax)


def draw_motion_and_attitude(
        t: np.ndarray,
        motion: MotionModel,
        attitude: AttitudeModel) -> plt.Figure:
    r = np.zeros(shape=(t.size, 3), dtype=np.float64)
    v = np.zeros(shape=(t.size, 3), dtype=np.float64)

    for i in range(t.size):
        r[i, :], v[i, :] = motion.calculate_state(t=float(t[i]))

    dr = np.diff(r, axis=0)
    dr_mag = np.linalg.norm(dr, axis=1)
    l = np.min(dr_mag)
    L = max(np.sum(dr_mag), np.max(r))
    k = 0.9 * l / np.max(np.linalg.norm(v, axis=1))

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(projection="3d")
    draw_global_frame(ax=ax, scale=0.8 * L)
    ax.quiver(
        X=r[:, 0], Y=r[:, 1], Z=r[:, 2],
        U=k * v[:, 0], V=k * v[:, 1], W=k * v[:, 2],
    )

    for i in range(t.size):
        m_ant_to_global = attitude.calculate_attitude(t=float(t[i]))
        draw_frame(
            origin=r[i, :],
            ex=0.25 * l * m_ant_to_global[:, 0],
            ey=0.25 * l * m_ant_to_global[:, 1],
            ez=0.25 * l * m_ant_to_global[:, 2],
            labels=("", "", ""),
            ax=ax)

    ax.set_xlim([-L * 1.1, L * 1.1])
    ax.set_ylim([-L * 1.1, L * 1.1])
    ax.set_zlim([0.0, L])
    ax.set_aspect("equal")
    ax.set_title("модель движения и ориентации РСА")

    return fig


def draw_vector(
        origin: np.ndarray,
        vec: np.ndarray,
        ax: plt.Axes,
        **kwargs):
    ax.quiver(
        [origin[0]], [origin[1]], [origin[2]],
        [vec[0]], [vec[1]], [vec[2]],
        **kwargs)


def draw_attitude(
        t: float,
        attitude: AttitudeModel,
        motion: MotionModel) -> plt.Figure:
    r, v = motion.calculate_state(t=t)
    nv = 0.75 * v / np.linalg.norm(v)
    m_ant_to_global = attitude.calculate_attitude(t=t)

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    draw_global_frame(scale=1.0, ax=ax)

    origin = np.array([0.25, 0.25, 0.25])
    draw_vector(
        origin=origin,
        vec=nv,
        ax=ax)
    ax.text(*(origin + nv), s="v")
    draw_frame(
        origin=origin,
        ex=0.25 * m_ant_to_global[:, 0],
        ey=0.25 * m_ant_to_global[:, 1],
        ez=0.25 * m_ant_to_global[:, 2],
        labels=("ax", "ay", "az"),
        ax=ax)

    ax.set_xlim([-1.1, 1.0])
    ax.set_ylim([-1.0, 1.0])
    ax.set_zlim([-1.0, 1.0])
    ax.set_aspect("equal")

    ax.set_title("модель ориентации РСА")

    return fig


def draw_swath(
        t: float,
        motion: MotionModel,
        params: SarParameters,
        ax: plt.Axes):
    r, v = motion.calculate_state(t=t)
    h = r[2]

    tau_1 = params.swst
    tau_2 = tau_1 + params.swl - params.pulse_duration

    r_1 = tau_1 * params.speed_of_light / 2
    r_2 = tau_2 * params.speed_of_light / 2

    rho_1 = math.sqrt(r_1**2 - h**2)
    rho_2 = math.sqrt(r_2**2 - h**2)

    phi = np.linspace(0, 2*np.pi, 100)
    rho = np.linspace(rho_1, rho_2, 100)
    Phi, Rho = np.meshgrid(phi, rho)
    X = np.cos(Phi) * Rho
    Y = np.sin(Phi) * Rho
    Z = np.zeros(shape=X.shape)

    ax.plot_surface(
        X, Y, Z,
        color=(0.1, 0.2, 0.5, 0.3),
    )


def draw_scene(
        reflectors: list[Reflector],
        ax: plt.Axes):
    ax.scatter(
        xs=[v.x for v in reflectors],
        ys=[v.y for v in reflectors],
        zs=[v.z for v in reflectors])


def draw_dna(
        t: float,
        motion: MotionModel,
        attitude: AttitudeModel,
        params: SarParameters,
        azimuth_width_deg: float,
        elevation_width_deg: float,
        ax: plt.Axes):
    scale = params.speed_of_light * (params.swst + 0.5 * (params.swl - params.pulse_duration)) / 2
    bw_h, bw_v = azimuth_width_deg, elevation_width_deg
    r, v = motion.calculate_state(t=t)
    m_ant_to_global = attitude.calculate_attitude(t=t)

    n = 3
    theta_h = np.linspace(max(90 - n * bw_h, 0), min(90 + n * bw_h, 180), 3000)
    theta_v = np.linspace(max(90 - n * bw_v, 0), min(90 + n * bw_v, 180), 3000)

    Theta_h, Theta_v = np.meshgrid(theta_h, theta_v)

    G = np.sinc(0.884 * (Theta_h - 90) / bw_h) ** 2 * np.sinc(0.884 * (Theta_v - 90) / bw_v) ** 2
    G_db = 10 * np.log10(np.clip(G, a_min=1e-6, a_max=None))
    G_db = np.clip(G_db, a_min=np.max(G_db) - 40, a_max=None)
    G_db -= np.min(G_db)

    R_ant = np.zeros(shape=(theta_h.size, theta_v.size, 3), dtype=np.float32)

    R_ant[:, :, 0] = np.cos(np.deg2rad(Theta_h))
    R_ant[:, :, 1] = np.cos(np.deg2rad(Theta_v))
    R_ant[:, :, 2] = np.sqrt(np.clip(1 - R_ant[:, :, 0] ** 2 - R_ant[:, :, 1] ** 2, a_min=0.0, a_max=1.0))

    A = scale * G_db / 40.0

    R_global = np.tensordot(R_ant, m_ant_to_global, axes=((2,), (1,)))

    ax.plot_surface(
        R_global[:, :, 0] * A + r[0],
        R_global[:, :, 1] * A + r[1],
        R_global[:, :, 2] * A + r[2],
        color=(0.1, 0.2, 0.5, 0.3))


def draw_hologram(
        hologram: np.ndarray,
        only_mag: bool = False,
        v_min: float = 0.0,
        v_max: float = 1.0,
        save_folder: Optional[str] = None) -> plt.Figure:
    funcs = (np.abs,) if only_mag else (np.abs, np.real, np.imag)
    fig, axs = plt.subplots(nrows=1, ncols=len(funcs), figsize=(6, 6) if only_mag else (18, 6))
    if only_mag:
        axs = [axs,]
    titles = (
        "модуль отсчетов",
        "действительная часть отсчетов",
        "мнимая часть отсчетов")
    for ax, func, title in zip(axs, funcs, titles):
        a = func(hologram)
        if func == np.abs:
            a_max = np.max(a)
            vmin = v_min * a_max
            vmax = v_max * a_max
        else:
            vmin = None
            vmax = None
        ax.imshow(a, vmin=vmin, vmax=vmax)
        ax.set_xlabel("дальность (быстрое время)")
        ax.set_ylabel("азимут\n(медленное время)")
        ax.set_title(title)
        ax.set_aspect(hologram.shape[1] / hologram.shape[0])
    fig.suptitle("голограмма")
    fig.tight_layout()

    if save_folder:
        os.makedirs(save_folder, exist_ok=True)
        fig.savefig(os.path.join(save_folder, "hologram.png"), dpi=300)

    return fig


def draw_hologram_lines(
        lines: list[int],
        hologram: np.ndarray,
        save_folder: Optional[str] = None) -> plt.Figure:
    num_lines, num_cols = hologram.shape
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(12, 6))

    funcs = (np.abs, np.real, np.imag)
    titles = ("Модуль", "Действительная часть", "Мнимая часть")
    for ax, func, title in zip(axs, funcs, titles):
        for line in lines:
            s = hologram[line, :]
            ax.plot(func(s), label=f"строка {line} / {num_lines}")
        ax.grid()
        ax.set_xlabel("номер отсчета")
        ax.set_title(title)
        ax.legend()

    fig.suptitle("строки голограммы")
    fig.tight_layout()

    if save_folder:
        os.makedirs(save_folder, exist_ok=True)
        fig.savefig(os.path.join(save_folder, "hologram_lines.png"), dpi=300)

    return fig


def draw_rli(
        rli: np.ndarray, 
        v_min: float = 0.0, 
        v_max: float = 1.0,
        save_folder: Optional[str] = None) -> plt.Figure:
    a = np.abs(rli)
    a /= np.max(a)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(a, vmin=v_min, vmax=v_max)
    ax.set_xlabel("дальность (быстрое время)")
    ax.set_ylabel("азимут\n(медленное время)")
    ax.set_title("РЛИ (амплитуда)")
    ax.set_aspect('auto')
    fig.tight_layout()
    if save_folder:
        fig.savefig(os.path.join(save_folder, "rli.png"), dpi=300)

    return fig


def draw_response_analysis(
        res: ResponseAnalysis,
        theor: Optional[TheoreticalParameters] = None,
        save_folder: Optional[str] = None) -> plt.Figure:
    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(18, 10))

    ax = axs[0][0]
    pos = ax.imshow(20 * np.log10(res.fragment), vmin=-40, vmax=0, cmap="gray")
    ax.set_xlabel("дальность (отсчеты)")
    ax.set_ylabel("азимут (отсчеты)")
    ax.set_title("фрагмент РЛИ")
    ax.set_aspect('auto')
    fig.colorbar(pos, ax=ax)

    ax = axs[1][0]
    pos = ax.imshow(20 * np.log10(res.interpolated_fragment), vmin=-40, vmax=0, cmap="gray")
    ax.set_xlabel("дальность (отсчеты)")
    ax.set_ylabel("азимут (отсчеты)")
    ax.set_title("фрагмент РЛИ\n(после интерполяции)")
    ax.set_aspect('auto')
    fig.colorbar(pos, ax=ax)

    ax = axs[0][1]
    slice_ = res.azimuth_slice
    if slice_:
        ax.plot(slice_.x, 20 * np.log10(slice_.y))
        ax.plot([slice_.x[0], slice_.x[-1]], [-3, -3], color="red", ls="--")

        if theor is not None:
            xc = slice_.x[slice_.y.argmax()]
            dx = theor.azimuth_resolution
            ax.plot([xc - dx / 2, xc - dx / 2], [-40, 0], color="green", ls="--", label="теоретическая ширина")
            ax.plot([xc + dx / 2, xc + dx / 2], [-40, 0], color="green", ls="--")

        if slice_.irw is not None:
            ax.plot([slice_.x_1, slice_.x_1], [-40, 0], color="red", ls="--", label="измеренная ширина")
            ax.plot([slice_.x_2, slice_.x_2], [-40, 0], color="red", ls="--")
            ax.set_title(
                "сечение по азимуту\n"
                f"irw = {slice_.irw:0.2f} м "
                f"(теория: {theor.azimuth_resolution:0.2f} м)")
        else:
            ax.set_title(f"сечение по азимуту")
        ax.set_xlabel("азимут, м")
        ax.set_ylabel("дБ")
        ax.set_ylim([-40, 3])
        ax.grid()

    ax = axs[1][1]
    slice_ = res.range_slice
    if slice_:
        ax.plot(slice_.x, 20 * np.log10(slice_.y))
        ax.plot([slice_.x[0], slice_.x[-1]], [-3, -3], color="red", ls="--")
        if theor is not None:
            xc = slice_.x[slice_.y.argmax()]
            dx = theor.range_resolution
            ax.plot([xc - dx / 2, xc - dx / 2], [-40, 0], color="green", ls="--", label="теоретическая ширина")
            ax.plot([xc + dx / 2, xc + dx / 2], [-40, 0], color="green", ls="--")

        if slice_.irw is not None:
            ax.plot([slice_.x_1, slice_.x_1], [-40, 0], color="red", ls="--", label="измеренная ширина")
            ax.plot([slice_.x_2, slice_.x_2], [-40, 0], color="red", ls="--")
            ax.set_title(
                "сечение по дальности\n"
                f"irw = {slice_.irw:0.2f} м "
                f"(теория: {theor.range_resolution:0.2f} м)")
        else:
            ax.set_title(f"сечение по дальности")
        ax.set_xlabel("дальность, м")
        ax.set_ylabel("дБ")
        ax.set_ylim([-40, 3])
        ax.legend()
        ax.grid()

    if res.name:
        fig.suptitle(res.name)

    fig.tight_layout()
    if res.name and save_folder:
        name = (
            res.name
            .replace(' ', '_')
            .replace('=', '_')
            .replace('(', '')
            .replace(')', '')
            .replace(',', '_')
            .replace('__', '_')
            .replace('__', '_')
        )
        os.makedirs(save_folder, exist_ok=True)
        fig.savefig(os.path.join(save_folder, f"{name}.png"), dpi=300)

    return fig


def get_time_domain_extent(
        params: SarParameters,
        col_1: int,
        col_2: int,
        num_lines: int) -> list[float]:
    return [
        (params.min_range_delay + col_1 / params.samp_rate) * params.speed_of_light / 2,
        (params.min_range_delay + col_2 / params.samp_rate) * params.speed_of_light / 2,
        num_lines / params.prf,
        0]


def get_range_dopler_domain_extent(
        params: SarParameters,
        col_1: int,
        col_2: int) -> list[float]:
    return [
        (params.min_range_delay + col_1 / params.samp_rate) * params.speed_of_light / 2,
        (params.min_range_delay + col_2 / params.samp_rate) * params.speed_of_light / 2,
        params.prf / 2,
        -params.prf / 2]


def draw_time_domain_matrix(
        data: np.ndarray,
        col_1: int = 0,
        col_2: int = -1,
        v_min: float = 0.0,
        v_max: float = 1.0,
        params: Optional[SarParameters] = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 6))
    col_2_ = col_2 if col_2 > 0 else col_2 + data.shape[1]
    extent = get_time_domain_extent(
        params=params, col_1=col_1, col_2=col_2_, num_lines=data.shape[0]
    ) if params else None
    a = np.abs(data[:, col_1:col_2])
    a_max = np.max(a)
    ax.imshow(a, extent=extent, vmin=v_min * a_max, vmax=v_max * a_max)
    if extent is not None:
        ax.set_xlabel("дальность, м")
        ax.set_ylabel("азимут\n(медленное время), c")
    else:
        ax.set_xlabel("дальность, отсчеты")
        ax.set_ylabel("азимут\n(медленное время), отсчеты")
    ax.set_aspect("auto")

    return fig


def draw_range_doppler_matrix(
        data: np.ndarray,
        col_1: int = 0,
        col_2: int = -1,
        v_min: float = 0.0,
        v_max: float = 1.0,
        params: Optional[SarParameters] = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 6))
    col_2_ = col_2 if col_2 > 0 else col_2 + data.shape[1]
    extent = get_range_dopler_domain_extent(
        params=params, col_1=col_1, col_2=col_2_
    ) if params else None
    a = np.abs(fftshift(data[:, col_1:col_2], axes=(0,)))
    a_max = np.max(a)
    ax.imshow(a, extent=extent, vmin=v_min * a_max, vmax=v_max * a_max)
    if extent is not None:
        ax.set_xlabel("дальность, м")
        ax.set_ylabel("азимут (частота), Гц")
    else:
        ax.set_xlabel("дальность, отсчеты")
        ax.set_ylabel("азимут (частота), отсчеты")

    ax.set_aspect("auto")

    return fig


def draw_debug_data(
        debug_data: SynthesisDebugData,
        col_1: int = 0,
        col_2: int = -1,
        v_min: float = 0.0,
        v_max: float = 1.0,
        save_folder: Optional[str] = None,
        params: Optional[SarParameters] = None):
    figures = list()
    names: list[str] = list()

    if debug_data.after_range_compression is not None:
        fig = draw_time_domain_matrix(
            data=debug_data.after_range_compression,
            col_1=col_1,
            col_2=col_2,
            v_min=v_min,
            v_max=v_max,
            params=params)
        figures.append(fig)
        names.append("1. после сжатия по дальности")
    if debug_data.after_azimuth_fft is not None:
        fig = draw_range_doppler_matrix(
            data=debug_data.after_azimuth_fft,
            col_1=col_1,
            col_2=col_2,
            v_min=v_min,
            v_max=v_max,
            params=params)
        figures.append(fig)
        names.append("2. после перехода в Range-Dopler")
    if debug_data.after_src is not None:
        fig = draw_range_doppler_matrix(
            data=debug_data.after_src,
            col_1=col_1,
            col_2=col_2,
            v_min=v_min,
            v_max=v_max,
            params=params)
        figures.append(fig)
        names.append("3. после SRC")
    if debug_data.after_rcmc is not None:
        fig = draw_range_doppler_matrix(
            data=debug_data.after_rcmc,
            col_1=col_1,
            col_2=col_2,
            v_min=v_min,
            v_max=v_max,
            params=params)
        figures.append(fig)
        names.append("4. после RCMC")
    if debug_data.after_azimuth_compression is not None:
        fig = draw_range_doppler_matrix(
            data=debug_data.after_azimuth_compression,
            col_1=col_1,
            col_2=col_2,
            v_min=v_min,
            v_max=v_max,
            params=params)
        figures.append(fig)
        names.append("5. после фильтра по азимуту")
    if save_folder:
        os.makedirs(save_folder, exist_ok=True)
    for fig, name in zip(figures, names):
        file_name = (
            name
            .replace(" ", "_")
            .replace(".", "_")
            .replace("__", "_")
        )
        fig.suptitle(name)
        fig.tight_layout()
        if save_folder:
            fig.savefig(os.path.join(save_folder, f"{file_name}.png"), dpi=300)


def draw_doppler_centroid_estimations(
        estimations: list[DopplerCentroidEstimation],
        close_figures: bool = False,
        save_folder: Optional[str] = None):
    figures = list()

    def moving_average(x, w):
        return np.convolve(x, np.ones(w), 'valid') / w

    for i, estimation in enumerate(estimations):
        fa = estimation.azimuth_frequency
        f_dc = estimation.doppler_centroid
        averaged_power = estimation.averaged_power
        averaged_power_smoothed = moving_average(averaged_power, 20)
        approximation = estimation.approximation
        averaged_power_db = 10 * np.log10(averaged_power)
        approximation_db = 10 * np.log10(approximation)

        averaged_power_db_smoothed = 10 * np.log10(averaged_power_smoothed)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot()
        mean_level_db = np.median(averaged_power_db_smoothed)
        max_level_db = np.max(averaged_power_db_smoothed)
        min_level_db = np.min(averaged_power_db_smoothed)

        p = ax.plot(fa, averaged_power_db)

        ax.plot(
            fa, 
            approximation_db, 
            "--", 
            color="black",
            label=f"аппроксимация (f_dc = {f_dc:0.1f})")
        ax.plot([f_dc, f_dc], [min_level_db, max_level_db], color="red", linestyle="--")
        # ax.plot([fa[0], fa[-1]], [main_lobe_level_db, main_lobe_level_db], color="red", linestyle="--")
        # ax.plot([f_grid[0], f_grid[-1]], [noise_level_db, noise_level_db], color="red", linestyle="--")
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("дБ")
        ax.set_ylim([min_level_db - 0.1, max(max_level_db, np.max(approximation_db)) + 0.1])
        ax.grid()
        ax.legend()
        ax.set_title(f"Усредненный квадрат амплитуды спектра\nстолбцов (блок ({i})): f_dc = {f_dc:0.1f} Гц")
        fig.tight_layout()

        figures.append(fig)

    if save_folder is not None:
        output_folder = os.path.join(save_folder, "dc_estimations")
        os.makedirs(output_folder, exist_ok=True)
        for i, fig in enumerate(figures):
            fig.savefig(os.path.join(output_folder, f"{i}.png"), dpi=300)

    if close_figures:
        for fig in figures:
            plt.close(fig)
