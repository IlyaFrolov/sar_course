import math
import traceback
from typing import Optional
from dataclasses import dataclass

import numpy as np
from numpy.fft import fft2, ifft2

from .processing import ProcessingParameters
from .sar_model import SarParameters


@dataclass
class AnalysisParams:
    velocity: float
    prf: float
    samp_rate: float
    speed_of_light: float
    window_size_i: int = 64
    window_size_j: int = 64


@dataclass
class ResponseSlice:
    x: np.ndarray
    y: np.ndarray
    irw: Optional[float]
    x_1: Optional[float]
    x_2: Optional[float]


@dataclass
class ResponseAnalysis:
    fragment: np.ndarray
    interpolated_fragment: np.ndarray
    azimuth_slice: ResponseSlice
    range_slice: ResponseSlice
    name: Optional[str] = None


@dataclass
class TheoreticalParameters:
    azimuth_resolution: float
    range_resolution: float


def calculate_theoretical_parameters(
        proc_params: ProcessingParameters,
        sar_params: SarParameters):
    return TheoreticalParameters(
        azimuth_resolution=0.884 * 1.11 * proc_params.effective_velocity / proc_params.azimuth_filter_bandwidth,
        range_resolution=0.884 * sar_params.speed_of_light / (2 * sar_params.pulse_bandwidth))


def interpolate_fragment(
        fragment: np.ndarray,
        k_az: int,
        k_rng: int) -> np.ndarray:
    s_f = fft2(fragment)
    mag_s_f = np.abs(s_f)
    m, n = fragment.shape

    s_f_padded_1 = np.zeros(shape=(m, k_rng * n), dtype=np.complex64)
    for i in range(m):
        j = mag_s_f[i, :].argmin()
        s_f_padded_1[i, 0:j] = s_f[i, 0:j]
        s_f_padded_1[i, -(n - j):] = s_f[i, -(n - j):]

    mag_s_f_padded_1 = np.abs(s_f_padded_1)

    mean_for_lines = np.mean(mag_s_f_padded_1, axis=1)
    i = mean_for_lines.argmin()

    s_f_padded_2 = np.zeros(shape=(k_az * m, k_rng * n), dtype=np.complex64)
    s_f_padded_2[0:i, :] = s_f_padded_1[0:i, :]
    s_f_padded_2[-(m - i):, :] = s_f_padded_1[-(m - i):, :]

    return ifft2(s_f_padded_2)


def center_fragment(fragment: np.ndarray) -> tuple[int, int, np.ndarray]:
    a = np.abs(fragment)
    m, n = a.shape
    ic, jc = np.unravel_index(a.argmax(), a.shape)
    ni = min(ic, m - ic - 1)
    nj = min(jc, n - jc - 1)
    return ni, nj, fragment[ic - ni:ic + ni + 1, jc - nj:jc + nj + 1]


def calculate_irw(x: np.ndarray, a: np.ndarray, level: float) -> tuple[float, float, float]:
    idx = np.where(a > level)[0]

    i1, i2 = idx[0] - 1, idx[0]
    x1, x2 = x[i1], x[i2]
    a1, a2 = a[i1], a[i2]
    x_left = x1 + (x2 - x1) * (level - a1) / (a2 - a1)

    i1, i2 = idx[-1], idx[-1] + 1
    x1, x2 = x[i1], x[i2]
    a1, a2 = a[i1], a[i2]
    x_right = x1 + (x2 - x1) * (level - a1) / (a2 - a1)

    return x_left, x_right, x_right - x_left


def build_slice(x: np.ndarray, y: np.ndarray) -> ResponseSlice:
    xc = x[y.argmax()]
    try:
        x_1, x_2, irw = calculate_irw(x=x, a=y, level=math.sqrt(0.5))
        x_1 -= xc
        x_2 -= xc
    except:
        irw, x_1, x_2 = None, None, None
    return ResponseSlice(x=x - xc, y=y, irw=irw, x_1=x_1, x_2=x_2)


def analyze_single_response(
        fragment: np.ndarray,
        params: AnalysisParams,
        name: Optional[str] = None) -> ResponseAnalysis:
    ic, jc, s_cent = center_fragment(fragment=fragment)
    k_az = 10
    k_rng = 10
    s_interp = interpolate_fragment(fragment=s_cent, k_az=k_az, k_rng=k_rng)
    ic_interp, jc_interp, s_cent_interp = center_fragment(fragment=s_interp)

    a_cent = np.abs(s_cent)
    a_cent /= np.max(a_cent)

    a_cent_interp = np.abs(s_cent_interp)
    a_cent_interp /= np.max(a_cent_interp)

    azimuth_step = params.velocity / params.prf / k_az
    range_step = params.speed_of_light / (2 * params.samp_rate) / k_rng

    m, n = a_cent_interp.shape
    az_slice = build_slice(
        x=np.arange(0, m, 1) * azimuth_step,
        y=a_cent_interp[:, jc_interp])
    rng_slice = build_slice(
        x=np.arange(0, n, 1) * range_step,
        y=a_cent_interp[ic_interp, :])

    return ResponseAnalysis(
        fragment=a_cent,
        interpolated_fragment=a_cent_interp,
        azimuth_slice=az_slice,
        range_slice=rng_slice,
        name=name)


def find_responses(
        image: np.ndarray,
        window_size_i: int = 64,
        window_size_j: int = 64,
        min_db_level: Optional[float] = None) -> list[tuple[int, int]]:
    if min_db_level is None:
        k = 1.0 / 10.0
    else:
        k = min(10**(min_db_level / 20), 1.0)
    image_mag = np.abs(image)
    a_max = np.max(image_mag)
    a_min = a_max * k

    responses = []

    for i in range(0, image.shape[0], window_size_i):
        for j in range(0, image.shape[1], window_size_j):
            fragment = image_mag[i:i + window_size_i, j:j + window_size_j]
            idx_max = fragment.argmax()
            i_max = idx_max // fragment.shape[1]
            j_max = idx_max - i_max * fragment.shape[1]
            if fragment[i_max, j_max]**2 >= k * np.mean(fragment**2):
                responses.append((i + i_max, j + j_max))

    responses_ = []

    for i in range(window_size_i // 2, image.shape[0], window_size_i):
        for j in range(window_size_j // 2, image.shape[1], window_size_j):
            fragment = image_mag[i:i + window_size_i, j:j + window_size_j]
            idx_max = fragment.argmax()
            i_max = idx_max // fragment.shape[1]
            j_max = idx_max - i_max * fragment.shape[1]
            if fragment[i_max, j_max] >= a_min:
                responses_.append((i + i_max, j + j_max))

    return list(set(responses) & set(responses_))


def analyze_responses(
        image: np.ndarray,
        locations: list[tuple[int, int]],
        params: AnalysisParams) -> list[ResponseAnalysis]:
    results = list()
    ni = params.window_size_i
    nj = params.window_size_j
    for targetI, (i, j) in enumerate(locations):
        fragment = image[i - ni//2:i + ni//2, j - nj//2:j + nj//2]
        res = analyze_single_response(
            fragment=fragment,
            params=params,
            name=f"цель №{targetI} (i = {i}, j = {j})")
        results.append(res)
    return results
