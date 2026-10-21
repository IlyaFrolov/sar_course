import math
from dataclasses import dataclass
from typing import Optional

from tqdm import tqdm
import numpy as np
from scipy.fft import fft, ifft

from .sar_model import SarParameters, PulseModel


@dataclass
class ProcessingParameters:
    """Параметры для синтеза РЛИ"""
    # эффективная скорость РСА [м/с]
    effective_velocity: float
    # ширина фильтра по азимуту [Гц]
    azimuth_filter_bandwidth: float


@dataclass
class SynthesisDebugOptions:
    """Параметры для настройки сохранения промежуточных шагов синтеза РЛИ"""
    # флаг для сохранения голограммы после сжатия по дальности
    save_after_range_compression: bool = True
    # флаг для сохранения голограммы после перехода в Range-Doppler
    save_after_azimuth_fft: bool = True
    # флаг для сохранения голограммы после вторичного сжатия по дальности (SRC)
    save_after_src: bool = True
    # флаг для сохранения голограммы после коррекции миграции дальности (RCMC)
    save_after_rcmc: bool = True


@dataclass
class SynthesisRuntimeOptions:
    """Параметры работы алгоритма синтеза РЛИ"""
    # количество используемых ядер / потоков
    num_workers: int = 4
    # флаг для отключения вторичного сжатия по дальности (SRC)
    skip_src: bool = False
    # флаг для отключения коррекции миграции дальности (RCMC)
    skip_rcmc: bool = False


@dataclass
class SynthesisDebugData:
    """Структура, в которую сохраняется голограмма на промежуточных этапах обработки"""
    # голограмма после сжатия по дальности
    after_range_compression: Optional[np.ndarray] = None
    # голограмма после перехода в Range-Doppler
    after_azimuth_fft: Optional[np.ndarray] = None
    # голограмма после вторичного сжатия по дальности (SRC)
    after_src: Optional[np.ndarray] = None
    # голограмма после коррекции миграции дальности (RCMC)
    after_rcmc: Optional[np.ndarray] = None


def range_compression(
        hologram: np.ndarray,
        reference_signal: np.ndarray) -> np.ndarray:
    """Сжатие по дальности
    :param hologram: матрица голограммы, dtype = np.complex64
    :param reference_signal: отсчеты зондирующего импульса
    :return: матрица голограммы после сжатия по дальности в области Range-Doppler,
             dtype = np.complex64
    """
    # размеры голограммы
    m, n = hologram.shape
    # размер зондирующего импульса
    n_ref = reference_signal.size
    # длина сигналов входных при вычислении свертки после добавления нулей в конец
    # (выбираем так, чтобы не было наложения при циклической свертке)
    n_padded = n + n_ref
    # s_padded - массив с отсчетами зондирующего импульса после добавления нулей в конец
    s_padded = np.zeros(shape=(n_padded,), dtype=np.complex64)
    s_padded[0:n_ref] = reference_signal
    # заранее делаем fft и сопряжение отсчетов зондирующего сигнала
    h = np.conj(fft(s_padded))

    # сжатие по дальности выполняется для каждой строки:
    # 1. FFT для строки
    # 2. Умножение h
    # 3. IFFT

    # выполняем FFT (см. пункт 1 выше) сразу для всех строк для ускорения
    # (если вызывать FFT отдельно для каждой строки, то будет работать медленнее)
    hologram_rc = fft(x=hologram, axis=1)
    # умножаем каждую строку на h (см. пункт 2 выше)
    buffer = np.zeros(shape=(n_padded,), dtype=np.complex64)
    for line_i in tqdm(range(m), desc="сжатие по дальности"):
        buffer[0:n] = hologram[line_i, :]
        hologram_rc[line_i, :] = ifft(fft(buffer) * h)[0:n]

    # IFFT (см. пункт 3 выше) НЕ делаем,
    # так как следующие шаги в RDA выполняются в области Range-Doppler
    # (то есть в частотной области по азимуту)

    return hologram_rc


def build_sinc_kernels(
        kernels_step: float = 0.01,
        kernel_size: int = 33,
        normalize: bool = True) -> np.ndarray:
    """Построение отсчетов функции Sinc (для использования в Sinc-интерполяции).
    Генерируется матрица M. Строка матрицы №i содержит отсчеты смещенного sinc:
    M[i, j] = sinc(j - kernel_size/2 + kernels_step)

    Для чего это нужно: при выполнении sinc-интерполяции нужно вычислять значения
    функции sinc(x + dx) (x - часть, dx - дробная часть).
    Мы можем заранее вычислить отсчеты sinc для различных значений dx:
    dx = 0.00, 0.01, dx = 0.02, ..., dx = 0.99, dx = 1.00
    Далее для произвольного значения dx выбираем наиболее близкий вариант

    Более подробно см. раздел 2.7.1 "Sinc Interpolation" в книге
    "Cumming, I. G., & Wong, F. H. (2005). Digital processing of synthetic aperture radar data : algorithms and implementation"

    :param kernels_step: шаг (смещение), с которым нужно сформировать ядра.
                         Чем меньше шаг, тем больше ядер будет сформировано
    :param kernel_size: длина (размер) ядра.
                        Чем больше длина ядра, тем точнее процесс интерполяции
    :param normalize: если True, то будет выполнена нормировка ядер для сохранения энергии после интерполяции
    :return: матрица с отсчетами ядер, shape = (m, n), dtype = np.float32
             m - количество ядер
             n - размер ядер
             в каждой строке отсчеты ядра
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    num_kernels = int(1 / kernels_step) + 1
    kernels = np.zeros(shape=(num_kernels, kernel_size), dtype="float32", order="C")
    x = np.arange(-int(kernel_size / 2), int(kernel_size / 2) + 1, 1.0)
    shifts = np.linspace(0.0, 1.0, num_kernels)
    for i in range(num_kernels):
        dx = shifts[i]
        kernels[i, :] = np.sinc(x + dx)
        if normalize:
            kernels[i, :] /= np.linalg.norm(kernels[i, :])

    return kernels


def sinc_interpolation(
        signal: np.ndarray,
        indexes: np.ndarray,
        kernel_size: int = 33):
    """Sunc-интерполяция сигнала
    На вход задается сигнал signal (количество отсчетов равно n).
    Данный сигнал задан на сетке:
    i = (0, 1, 2, ..., n-1)
    Также на вход задаются узлы indexes, в которых нужно вычислить значения сигнала.
    Например, если мы хотим сдвинуть весь сигнал на половину отсчета влево:
    indexes = (0.5, 1.5, 2.5, ..., n - 1 + 0.5)

    В общем случае можно задавать любые узлы. Например:
    indexes = (0.5, 1.6, 2.7, ...)

    :param signal: отсчеты сигнала, shape = (n,), dtype = np.complex64
    :param indexes: узлы, в которых нужно вычислить значения сигнала
    :param kernel_size: размер ядер при интерполяции
                        Чем больше длина ядра, тем точнее процесс интерполяции
    :return: отсчеты сигнала для заданных узлов, shape = (n,), dtype = np.complex64
    """
    kernels_step = 0.01
    signal_size = signal.size
    # формирование ядер для интерполяции
    kernels = build_sinc_kernels(kernel_size=kernel_size, kernels_step=kernels_step)
    # длина ядер
    kernel_length = kernels.shape[1]
    # половина от длины ядер
    kernel_semi_length = kernel_length // 2
    # массив для отсчетов сигнала после интерполяции
    result = np.zeros(shape=(signal.size,), dtype=signal.dtype)
    # целая компонента узлов (например: index = [1.5, 2.6] -> X = [1, 2])
    X = np.floor(indexes).astype(int)
    # дробная компонента узлов (например: index = [1.5, 2.6] -> dX = [0.5, 0.6])
    dX = indexes - X
    # для каждого узла выбираем ядро с наиболее близким смещением
    kernel_i = np.round(dX / kernels_step).astype(int)
    # для каждого узла суммируем вклад от ближайших слева и справа отсчетов
    for i in range(indexes.size):
        # отсчеты ядра
        kernel = kernels[kernel_i[i]]
        # целая компонента узла - номер ближайшего отсчета в исходном сигнале
        x = X[i]
        # если узел расположен близко к краю сигнала, то не интерполируем, оставляя нулевое значение
        if x <= kernel_semi_length or (x + kernel_semi_length) >= signal_size:
            continue
        # суммируем вклад от ближайших слева и справа отсчетов
        result[i] = np.sum(signal[x - kernel_semi_length:x + kernel_semi_length + 1] * kernel[::-1])

    return result


def range_cell_migration_correction(
        hologram_rd: np.ndarray,
        sar_params: SarParameters,
        effective_velocity: float) -> None:
    """Коррекция миграции дальности.
    Вычисления выполняются In-place
    (результат перезаписывается в исходную голограмму hologram_rd)

    :param hologram_rd: голограмма после в области Range-Doppler (частотная область по азимуту)
    :param sar_params: параметры съемки
    :param effective_velocity: эффективная скорость
    """
    num_lines, num_cols = hologram_rd.shape
    # частота повторения импульсов
    prf = sar_params.prf
    # длина волны несущей
    wavelength = sar_params.wavelength
    # значения частоты, соответствующие каждой строке
    # (отсчеты частоты после FFT по азимуту)
    fa_grid = np.arange(0, num_lines, 1) / num_lines * prf
    fa_grid[fa_grid >= prf / 2] -= prf
    # значения задержки (Zero-Doppler Delay),
    # соответствующие каждому столбцу
    tau_grid = (
        sar_params.min_range_delay
        + np.arange(0, num_cols, 1) / sar_params.samp_rate)
    # значения дальности (Zero-Doppler Range),
    # соответствующие каждому столбцу
    R0 = tau_grid * sar_params.speed_of_light / 2
    # номера столбцов
    indexes = np.arange(0, num_cols, 1)
    # для каждой строки выполняется коррекция миграции
    for line_i in tqdm(range(num_lines), desc="коррекция миграции дальности"):
        # значение азимутальной частоты для текущей строки
        fa = fa_grid[line_i]
        # вспомогательная величина
        v = (wavelength * fa / (2 * effective_velocity))**2
        if v >= 1.0:
            continue
        # вычисление коэффициента D
        D = math.sqrt(1.0 - v)
        # вычисление миграции, которая соответствует каждой дальности
        rng_migration = R0 / D - R0
        # пересчет миграции дальности в смещение по быстрому времени
        fast_time_shift = 2 * rng_migration / sar_params.speed_of_light
        # пересчет смещения по быстрому времени в смещение в отсчетах
        index_shift = fast_time_shift * sar_params.samp_rate
        # sinc-интерполяция для сдвига сигнала в текущей строке
        # !!!: сдвиг зависит от номера столбца,
        #      так что учитывается зависимость миграции от дальности
        hologram_rd[line_i, :] = sinc_interpolation(
            signal=hologram_rd[line_i, :],
            indexes=indexes + index_shift)


def secondary_range_compression(
        hologram_rd: np.ndarray,
        sar_params: SarParameters,
        effective_velocity: float,
        workers: int = 1) -> None:
    """Вторичное сжатие по дальности.
    Вычисления выполняются In-place
    (результат перезаписывается в исходную голограмму hologram_rd)

    :param hologram_rd: голограмма в области Range-Doppler (частотная область по азимуту)
    :param sar_params: параметры съемки
    :param effective_velocity: эффективная скорость
    :param workers: количество ядер, которое будет использоваться при вычислениях
    """
    m, n = hologram_rd.shape
    # частота дискретизации по дальности
    fs = sar_params.samp_rate
    # частота повторения импульсов
    prf = sar_params.prf
    # скорость света
    c = sar_params.speed_of_light
    # эффективная скорость
    vr = effective_velocity
    # частота несущей
    f0 = sar_params.carrier_freq
    # задержка для центра кадра
    ref_delay = sar_params.min_range_delay + 0.5 * n / fs
    # дальность для центра кадра
    ref_range = c * ref_delay / 2

    # значения частоты после, которые будут соответствовать каждому столбцу после
    # FFT по дальности
    fr = np.arange(0, n, 1) / n * fs
    fr[fr > fs / 2] -= fs
    # значения частоты, соответствующие каждой строке
    # (отсчеты частоты после FFT по азимуту)
    fa = np.arange(0, m, 1) / m * prf
    fa[fa > prf / 2] -= prf

    # вторичное сжатие по дальности выполняется для каждой строки:
    # 1. FFT для строки
    # 2. Умножение на некоторый фильтр h
    # 3. IFFT

    # выполняем FFT (см. пункт 1 выше) сразу для всех строк для ускорения
    # (если вызывать FFT отдельно для каждой строки, то будет работать медленнее)
    fft(x=hologram_rd, axis=1, overwrite_x=True, workers=workers)

    # умножаем каждую строку на фильтр h (см. пункт 2 выше)
    for line_i in tqdm(range(m), desc="вторичное сжатие по дальности"):
        D = np.sqrt(1 - (c ** 2 * fa[line_i] ** 2) / (4 * vr ** 2 * f0 ** 2))
        Z = (c * ref_range * fa[line_i]**2) / (2 * vr**2 * f0**3 * D**3)
        h = np.exp(1j * np.pi * fr**2 * Z)
        hologram_rd[line_i, :] *= h

    # выполняем IFFT (см. пункт 3 выше) сразу для всех строк для ускорения
    # (если вызывать IFFT отдельно для каждой строки, то будет работать медленнее)
    ifft(x=hologram_rd, axis=1, overwrite_x=True, workers=workers)


def azimuth_compression(
        hologram_rd: np.ndarray,
        proc_params: ProcessingParameters,
        sar_params: SarParameters) -> None:
    """Сжатие по азимуту.
    Вычисления выполняются In-place
    (результат перезаписывается в исходную голограмму hologram_rd)
    :param hologram_rd: голограмма в области Range-Doppler (частотная область по азимуту)
    :param proc_params: параметры обработки
    :param sar_params: параметры съемки
    """
    m, n = hologram_rd.shape
    # эффективная скорость
    vr = proc_params.effective_velocity
    # частота дискретизации по дальности
    fs = sar_params.samp_rate
    # частота повторения импульсов
    prf = sar_params.prf
    # длина волны несущей
    lam = sar_params.wavelength
    # скорость света
    c = sar_params.speed_of_light
    # задержка для первого отсчета в строке (для первого столбца)
    tau_min = sar_params.min_range_delay
    # значения частоты, соответствующие каждой строке
    # (отсчеты частоты после FFT по азимуту)
    fa = np.arange(0, m, 1) / m * prf
    fa[fa > prf / 2] -= prf
    # каждый столбец умножается на фильтр
    for col_i in tqdm(range(n), desc="сжатие по азимуту"):
        # задержка для текущего столбца (Zero-Doppler delay)
        tau = tau_min + col_i / fs
        # минимальная дальность (Zero-Doppler Range) для каждого столбца
        r0 = tau * c / 2
        # вспомогательная величина
        v = (lam * fa / (2 * vr))**2
        v = np.clip(v, a_min=None, a_max=1.0)
        # коэффициент D
        D = np.sqrt(1.0 - v)
        # фаза фильтра
        phase = 2 * r0 * (D - 1.0) / lam
        # отсчеты фильтра
        h_f = np.exp(2j * np.pi * phase)
        # умножение столбца на фильтр
        hologram_rd[:, col_i] = hologram_rd[:, col_i] * h_f


def rda(
        hologram: np.ndarray,
        pulse: PulseModel,
        sar_params: SarParameters,
        proc_params: ProcessingParameters,
        runtime_opt: Optional[SynthesisRuntimeOptions] = None,
        debug_opt: Optional[SynthesisDebugOptions] = None) -> tuple[np.ndarray, SynthesisDebugData]:
    """алгоритм RDA (упрощенная версия, для строго бокового обзора)
    :param hologram: голограмма, shape = (m, n), dtype = np.complex64
    :param pulse: модель зондирующего импульса
    :param sar_params: параметры съемки
    :param proc_params: параметры обработки
    :param runtime_opt: параметры работы алгоритма
    :param debug_opt: параметры сохранения промежуточной информации
    :return: радиолокационное изображение, shape = (m, n), dtype = np.complex64
    """
    if runtime_opt is None:
        runtime_opt = SynthesisRuntimeOptions()

    debug_data = SynthesisDebugData()
    num_lines, num_cols = hologram.shape
    # быстрое время для строки
    tau = np.arange(0, num_cols, 1) / sar_params.samp_rate
    # вычисление отсчетов зондирующего сигнала
    reference_signal = pulse.calculate_samples(t=tau)

    # 1. сжатие по дальности
    hologram_rc = range_compression(
        hologram=hologram,
        reference_signal=reference_signal)
    if debug_opt and debug_opt.save_after_range_compression:
        debug_data.after_range_compression = hologram_rc.copy()

    # 2. переход в область Range-Dopler
    #    (FFT по азимуту)
    fft(x=hologram_rc, axis=0, overwrite_x=True, workers=runtime_opt.num_workers)
    hologram_rd = hologram_rc

    if debug_opt and debug_opt.save_after_azimuth_fft:
        debug_data.after_azimuth_fft = hologram_rd.copy()

    # 3. вторичное сжатие по дальности
    if runtime_opt and not runtime_opt.skip_src:
        secondary_range_compression(
            hologram_rd=hologram_rd,
            sar_params=sar_params,
            effective_velocity=proc_params.effective_velocity,
            workers=runtime_opt.num_workers)
        if debug_opt and debug_opt.save_after_src:
            debug_data.after_src = hologram_rd.copy()

    # 4. коррекция миграции дальности
    if runtime_opt and not runtime_opt.skip_rcmc:
        range_cell_migration_correction(
            hologram_rd=hologram_rd,
            sar_params=sar_params,
            effective_velocity=proc_params.effective_velocity)
        if debug_opt and debug_opt.save_after_rcmc:
            debug_data.after_rcmc = hologram_rd.copy()
    # 5. сжатие по азимуту
    azimuth_compression(
        hologram_rd=hologram_rd,
        proc_params=proc_params,
        sar_params=sar_params)

    # 6. переход из Range-Dopler в Range-Time
    #    (IFFT по азимуту)
    ifft(x=hologram_rd, axis=0, overwrite_x=True, workers=runtime_opt.num_workers)

    return hologram_rd, debug_data
