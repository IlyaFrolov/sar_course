import math
from dataclasses import dataclass
from typing import Optional
from numbers import Number

from tqdm import tqdm
import numpy as np
from scipy.fft import fft, ifft, fftshift
from scipy.interpolate import interp1d

from .sar_model import SarParameters, PulseModel


@dataclass
class DopplerCentroidTable:
    """Таблица со значениями центральной частоты Доплера для разных дальностей"""
    #: задержки (быстрое время), которые соответствуют значениям [с]
    #: (массив из N элементов)
    range_delays: list[float]
    #: значения центральной частоты Доплера [Гц]
    #: (массив из N элементов)
    doppler_centroid: list[float]



@dataclass
class ProcessingParameters:
    """Параметры для синтеза РЛИ"""

    #: эффективная скорость РСА [м/с]
    effective_velocity: float
    #: ширина фильтра по азимуту [Гц]
    azimuth_filter_bandwidth: float
    #: центральная частота Доплера или
    #: таблица со значениями центральной частоты Доплера
    #: по умолчанию - None. В этом случае при синтезе предполагается,
    #: что частота Доплера - нулевая
    doppler_centroid: Optional[float | DopplerCentroidTable] = None


@dataclass
class SynthesisDebugOptions:
    """Параметры для настройки сохранения промежуточных шагов синтеза РЛИ"""
    #: флаг для сохранения голограммы после сжатия по дальности
    save_after_range_compression: bool = True
    #: флаг для сохранения голограммы после перехода в Range-Doppler
    save_after_azimuth_fft: bool = True
    #: флаг для сохранения голограммы после вторичного сжатия по дальности (SRC)
    save_after_src: bool = True
    #: флаг для сохранения голограммы после коррекции миграции дальности (RCMC)
    save_after_rcmc: bool = True
    #: флаг для сохранения голограммы после применения фильтра по азимуту (сжатие по азимуту)
    save_after_azimuth_compression: bool = True


@dataclass
class SynthesisRuntimeOptions:
    """Параметры работы алгоритма синтеза РЛИ"""
    #: количество используемых ядер / потоков
    num_workers: int = 4
    #: флаг для отключения вторичного сжатия по дальности (SRC)
    skip_src: bool = False
    #: флаг для отключения коррекции миграции дальности (RCMC)
    skip_rcmc: bool = False


@dataclass
class SynthesisDebugData:
    """Структура, в которую сохраняется голограмма на промежуточных этапах обработки"""
    #: голограмма после сжатия по дальности
    after_range_compression: Optional[np.ndarray] = None
    #: голограмма после перехода в Range-Doppler
    after_azimuth_fft: Optional[np.ndarray] = None
    #: голограмма после вторичного сжатия по дальности (SRC)
    after_src: Optional[np.ndarray] = None
    #: голограмма после коррекции миграции дальности (RCMC)
    after_rcmc: Optional[np.ndarray] = None
    #: голограмма после применения фильтра по азимуту (сжатие по азимуту)
    after_azimuth_compression: Optional[np.ndarray] = None


@dataclass
class DopplerCentroidEstimation:
    #: результат оценки [Гц]
    doppler_centroid: float
    #: оценка отношения сигнал-шум [дБ]
    snr: float
    #: значения частоты по азимуту [Гц]
    azimuth_frequency: np.ndarray
    #: усредненная спектральная плотность мощности
    averaged_power: np.ndarray
    #: аппроксимация спектральная плотность мощности,
    #: по которой вычислено положение максимума
    approximation: Optional[np.ndarray]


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


def estimate_doppler_centroid(
        hologram_rc: np.ndarray, 
        sar_params: SarParameters,
        num_blocks: int = 1) -> tuple[float | DopplerCentroidTable, list[DopplerCentroidEstimation]]:
    """Функция для оценки центральной частоты Доплера по голограмме.
       Предполагается, что голограмма сжата по дальности

    TODO: сейчас реализовано только разделение на блоки по дальности. 
          Нужно добавить также разделение на блоки по азимуту

    :param hologram_rc: голограмма или блок голограммы
    :param sar_params: параметры РСА
    :param num_blocks: кол-во блоков по дальности (оценка выполняется в каждом блоке отдельно)
    :return: 2 объекта:
             - центральная частота Доплера (если num_blocks = 1) 
               или таблица с оценками (если num_blocks > 1)
             - подробные результаты оценки для каждого блока (для визуализации и отладки)
    """
    num_lines, num_cols = hologram_rc.shape
    block_size = math.floor(num_cols / num_blocks)

    table = DopplerCentroidTable(
        range_delays=list(),
        doppler_centroid=list()
    )
    estimations = list()

    # частота дискретизации по дальности
    fs = sar_params.samp_rate
    # частота повторения импульсов
    prf = sar_params.prf
    # задержка для первого отсчета в строке (для первого столбца)
    tau_min = sar_params.min_range_delay

    for block_i in tqdm(range(num_blocks), desc="оценка центральной частоты Доплера"):
        # значения частоты после FFT по азимуту и FFTSHIFT
        fa = (np.arange(0, num_lines, 1) / num_lines - 0.5) * prf
        # выбор блока голограммы по дальности
        j1 = block_i * block_size
        j2 = j1 + block_size
        # задержка для центра блока (Zero-Doppler delay)
        tau = tau_min + 0.5 * (j1 + j2) / fs
        hologram_block = hologram_rc[:, j1:j2]
        # вычисление спектра по азимуту и усреднение (по мощности) 
        mean_spectrum = np.zeros(shape=(num_lines,), dtype=np.float32)
        for col_i in range(hologram_block.shape[1]):
            mean_spectrum += np.abs(fft(hologram_block[:, col_i], axis=0)) ** 2
        mean_spectrum /= num_cols

        # если спектральная плотность мощности нулевая, то пропускаем оценку
        # и устанавливаем значение по умолчанию 0 Гц
        if np.max(mean_spectrum) == 0.0:
            table.range_delays[block_i] = tau
            table.doppler_centroid[block_i] = 0.0
            estimations.append(
                DopplerCentroidEstimation(
                    doppler_centroid=0.0, 
                    snr=0.0, 
                    azimuth_frequency=fa, 
                    averaged_power=mean_spectrum,
                    approximation=None
                )
            )
            continue

        # ниже реализован алгоритм поиска максимума
        # описание алгоритма приведено в книге: 
        # Cumming, I. G., & Wong, F. H. (2005). Digital processing of synthetic aperture radar data: algorithms and implementation
        #
        # Идея алгоритма - аппроксимировать спектр функцией вида "cos(f)" и найти положение максимума аппроксимации

        mean_spectrum[0] = 0.0
        mean_spectrum /= np.max(mean_spectrum)
        mean_spectrum = fftshift(mean_spectrum)

        spec = fft(mean_spectrum) / num_lines
        harmonic_0 = spec[0]
        harmonic_1 = spec[1]
        angle = np.angle(np.conj(harmonic_1))

        phi = angle - np.pi
        if phi < -np.pi:
            phi += 2 * np.pi

        f_dc = prf * phi / (2 * np.pi)
        f_dc_idx = np.abs(fa - f_dc).argmin()
        main_lobe_level = np.mean(
            mean_spectrum[max(f_dc_idx - 10, 0):min(f_dc_idx + 10, mean_spectrum.size)]
        )
        main_lobe_level_db = 10 * np.log10(main_lobe_level)
        noise_level = np.median(mean_spectrum)
        noise_level_db = 10 * np.log10(noise_level)

        snr_db = main_lobe_level_db - noise_level_db
        approximation = np.real(harmonic_0) * np.cos(2 * np.pi * (fa - f_dc) / prf) + np.abs(harmonic_0)

        table.range_delays.append(tau)
        table.doppler_centroid.append(f_dc)
        estimations.append(
            DopplerCentroidEstimation(
                doppler_centroid=f_dc,
                azimuth_frequency=fa,
                snr=snr_db,
                averaged_power=mean_spectrum,
                approximation=approximation
            )
        )

    return table, estimations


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
        sinc_kernels: np.ndarray):
    """Sinc-интерполяция сигнала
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
    :param sinc_kernels: Ядра для интерполяцииразмер ядер при интерполяции
                        Чем больше длина ядра, тем точнее процесс интерполяции
    :return: отсчеты сигнала для заданных узлов, shape = (n,), dtype = np.complex64
    """
    signal_size = signal.size
    kernels_step = 1 / (sinc_kernels.shape[0] - 1)
    # длина ядер
    kernel_length = sinc_kernels.shape[1]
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
    # если узел расположен близко к краю сигнала, то не интерполируем, оставляя нулевое значение
    valid = (X > kernel_semi_length) & (X + kernel_semi_length < signal_size)
    # номера отсчетов исходного сигнала, ближайших к каждому узлу слева и справа:
    # строка k матрицы содержит x - kernel_semi_length, ..., x + kernel_semi_length для k-го узла
    neighbours = X[valid][:, np.newaxis] + np.arange(-kernel_semi_length, kernel_semi_length + 1)
    # суммируем вклад от ближайших слева и справа отсчетов сразу для всех узлов
    # (векторная запись цикла по узлам: результат тот же, но без цикла Python)
    result[valid] = np.sum(signal[neighbours] * sinc_kernels[kernel_i[valid], ::-1], axis=1)

    return result


def calculate_azimuth_frequency(f_dc: float, prf: float, line: int, m: int) -> float:
    """Вычисление значения частоты (по азимуту), которая соответствует строке голограммы
       после перехода в область Range-Doppler (после преобразования Фурье по азимуту)

    :param f_dc: центральная частота Доплера [Гц]
    :param prf: частота повторения импульсов [Гц]
    :param line: номер строки голограммы
    :param m: количество строк в голограмме
    :return: значение частоты [Гц]
    """
    f_az = prf * (line / m + np.round(f_dc / prf))
    f_az = f_az - prf * np.round((f_az - f_dc) / prf)
    return f_az


def interpolate_doppler_centroid_for_all_ranges(
        doppler_centroid: Optional[float | DopplerCentroidTable],
        sar_params: SarParameters,
        num_cols: int) -> np.ndarray:
    """Вычисление центральной частоты Доплера для каждого столбца.
    Если на вход задана оценка в виде таблицы, то выполняется интерполяция. 

    :param doppler_centroid: оценка центральной частоты Доплера (константа или таблица)
    :param sar_params: параметры съемки
    :param num_cols: количество столбцов в голограмме
    :return: значения центральной частоты Доплера для каждого столбца
    """
    # частота дискретизации по дальности
    fs = sar_params.samp_rate
    # скорость света
    c = sar_params.speed_of_light
    # задержка для первого отсчета в строке (для первого столбца)
    tau_min = sar_params.min_range_delay
    # номера столбцов
    columns = np.arange(0, num_cols, 1)
    # задержка для столбцов (Zero-Doppler delay)
    tau = tau_min + columns / fs
    # минимальная дальность (Zero-Doppler Range) для столбцов
    r0 = tau * c / 2

    if doppler_centroid is None:
        # если центральная частота Доплера не задана, то
        # считаем, что она равна нулю
        f_dc = np.zeros(shape=tau.shape, dtype=np.float32)
    elif isinstance(doppler_centroid, Number):
        # если центральная частота Доплера задана в виде одного числа,
        # то используем это число для всех дальностей
        f_dc = np.full(shape=tau.shape, fill_value=doppler_centroid)
    else:
        # если есть таблица, то интерполируем по ней
        f_dc_interp = interp1d(
            x=doppler_centroid.range_delays,
            y=doppler_centroid.doppler_centroid,
            bounds_error=False,
            fill_value=(
                doppler_centroid.doppler_centroid[0],
                doppler_centroid.doppler_centroid[-1],
            )
        )
        f_dc = f_dc_interp(tau)
    return f_dc


def range_cell_migration_correction(
        hologram_rd: np.ndarray,
        sar_params: SarParameters,
        proc_params: ProcessingParameters) -> None:
    """Коррекция миграции дальности. Вычисления выполняются In-place
    (результат перезаписывается в исходную голограмму hologram_rd)

    :param hologram_rd: голограмма после в области Range-Doppler (частотная область по азимуту)
    :param sar_params: параметры съемки
    :param effective_velocity: эффективная скорость
    """
    # формирование ядер для интерполяции
    sinc_kernels = build_sinc_kernels(kernel_size=17, kernels_step=0.01)

    num_lines, num_cols = hologram_rd.shape
    # частота повторения импульсов
    prf = sar_params.prf
    # длина волны несущей
    wavelength = sar_params.wavelength
    # эффективная скорость
    effective_velocity = proc_params.effective_velocity
    # вычисление центральной частоты Доплера для каждой дальности (для каждого столбца)
    f_dc = interpolate_doppler_centroid_for_all_ranges(
        doppler_centroid=proc_params.doppler_centroid,
        sar_params=sar_params,
        num_cols=num_cols)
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
        # значения азимутальной частоты для каждого столбца в текущей строке
        # результат - массив длины num_cols
        # !!!
        #   таким образом, учитываем изменение центральной частоты Доплера от дальности,
        #   так как для каждого столбца используется свое значение центральной частоты Доплера
        fa = calculate_azimuth_frequency(f_dc=f_dc, prf=prf, line=line_i, m=num_lines)
        # вспомогательная величина
        v = (wavelength * fa / (2 * effective_velocity))**2
        if np.any(v >= 1.0):
            raise RuntimeError(f"значение коэффициента v >= 1.0")
        # вычисление коэффициента D
        D = np.sqrt(1.0 - v)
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
            indexes=indexes + index_shift,
            sinc_kernels=sinc_kernels)


def secondary_range_compression(
        hologram_rd: np.ndarray,
        sar_params: SarParameters,
        proc_params: ProcessingParameters,
        workers: int = 1) -> None:
    """Вторичное сжатие по дальности. Вычисления выполняются In-place
    (результат перезаписывается в исходную голограмму hologram_rd)

    :param hologram_rd: голограмма в области Range-Doppler (частотная область по азимуту)
    :param sar_params: параметры съемки
    :param proc_params: параметры обработки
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
    vr = proc_params.effective_velocity
    # частота несущей
    f0 = sar_params.carrier_freq
    # задержка для центра кадра
    ref_delay = sar_params.min_range_delay + 0.5 * n / fs
    # дальность для центра кадра
    ref_range = c * ref_delay / 2
    # номера строк
    lines = np.arange(0, m, 1)

    # значения частоты после, которые будут соответствовать каждому столбцу после
    # FFT по дальности
    fr = np.arange(0, n, 1) / n * fs
    fr[fr > fs / 2] -= fs

    # вычисление центральной частоты Доплера для каждой дальности (для каждого столбца)
    f_dc = interpolate_doppler_centroid_for_all_ranges(
        doppler_centroid=proc_params.doppler_centroid,
        sar_params=sar_params,
        num_cols=n)

    # значения частоты, соответствующие каждой строке
    # TODO:
    # Используется значение центральной частоты для центральной дальности.
    # На практике для учета зависимости центральной частоты Доплера от дальности
    # нужно каждую строку разделать на блоки и подставлять значение центральной частоты Доплера,
    # соответствующее центру блока
    fa = calculate_azimuth_frequency(
        f_dc=f_dc[n // 2],
        prf=prf,
        line=lines,
        m=m)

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
    """Сжатие по азимуту. Вычисления выполняются In-place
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
    # номера столбцов
    columns = np.arange(0, n, 1)
    # номера строк
    lines = np.arange(0, m, 1)
    # задержка для столбцов (Zero-Doppler delay)
    tau = tau_min + columns / fs
    # минимальная дальность (Zero-Doppler Range) для столбцов
    r0 = tau * c / 2

    # вычисление центральной частоты Доплера для каждой дальности (для каждого столбца)
    f_dc = interpolate_doppler_centroid_for_all_ranges(
        doppler_centroid=proc_params.doppler_centroid,
        sar_params=sar_params,
        num_cols=n)

    # каждый столбец умножается на фильтр
    for col_i in tqdm(range(n), desc="сжатие по азимуту"):
        # значения частоты, соответствующие каждой строке в текущем столбце
        fa = calculate_azimuth_frequency(
            f_dc=f_dc[col_i],
            prf=prf,
            line=lines,
            m=m)
        # вспомогательная величина
        v = (lam * fa / (2 * vr))**2
        v = np.clip(v, a_min=None, a_max=1.0)
        # коэффициент D
        D = np.sqrt(1.0 - v)
        # фаза фильтра
        phase = 2 * r0[col_i] * (D - 1.0) / lam
        # отсчеты фильтра
        h_f = np.exp(2j * np.pi * phase)
        # ограничиваем ширину фильтра:
        # зануляем все отсчеты, которые лежат вне интервала частота [f_dc - Ba/2, f_dc + Ba/2]
        h_f *= np.where(np.abs(fa - f_dc[col_i]) <= proc_params.azimuth_filter_bandwidth, 1, 0)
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
            proc_params=proc_params,
            workers=runtime_opt.num_workers)
        if debug_opt and debug_opt.save_after_src:
            debug_data.after_src = hologram_rd.copy()

    # 4. коррекция миграции дальности
    if runtime_opt and not runtime_opt.skip_rcmc:
        range_cell_migration_correction(
            hologram_rd=hologram_rd,
            sar_params=sar_params,
            proc_params=proc_params)
        if debug_opt and debug_opt.save_after_rcmc:
            debug_data.after_rcmc = hologram_rd.copy()
    # 5. сжатие по азимуту
    azimuth_compression(
        hologram_rd=hologram_rd,
        proc_params=proc_params,
        sar_params=sar_params)
    if debug_opt and debug_opt.save_after_azimuth_compression:
        debug_data.after_azimuth_compression = hologram_rd.copy()
    # 6. переход из Range-Dopler в Range-Time
    #    (IFFT по азимуту)
    ifft(x=hologram_rd, axis=0, overwrite_x=True, workers=runtime_opt.num_workers)

    return hologram_rd, debug_data
