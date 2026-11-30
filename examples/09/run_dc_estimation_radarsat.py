import os

import numpy as np
from scipy.fft import fft
import matplotlib.pyplot as plt
import matplotlib

from sar_course.sar_model import (
    LfmPulseModel,
    SarParameters)

from sar_course.visualization import (
    draw_debug_data,
    draw_doppler_centroid_estimations)

from sar_course.processing import (
    range_compression,
    estimate_doppler_centroid,
    SynthesisDebugData)



if __name__ == "__main__":
    matplotlib.rc("font", size=14)
    current_folder = os.path.dirname(os.path.abspath(__file__))
    save_folder = os.path.join(current_folder, "results", "radarsat")
    os.makedirs(save_folder, exist_ok=True)
    # модель зондирующего импульса
    # (параметры импульса - из метаданных продукта Sentinel)
    pulse = LfmPulseModel(duration=42e-06, bandwidth=30.2967e6, positive=False)

    # Параметры съемки (из метаданных продукта Sentinel)
    # примечание: к swst добавлена поправка,
    #             так как синтезируем фрагмент голограммы, не с нулевого столбца
    params = SarParameters(
        pulse_duration=pulse.duration,
        pulse_bandwidth=pulse.bandwidth,
        swst=0.00028022282666666665,
        swl=229.2e-6,
        pri=1 / 1295.012679628064,
        rank=8,
        samp_rate=32320620.55591467,
        carrier_freq=5.300432425742575e9,
        peak_radiated_power=2e3)
    # фрагмент голограммы Radarsat-1
    hologram = np.load(os.path.join(current_folder, "../data/09_R1_25461_FN1_L0_F87.npy"))
    m, n = hologram.shape

    # быстрое время для строки
    tau = np.arange(0, n, 1) / params.samp_rate
    # вычисление отсчетов зондирующего сигнала
    reference_signal = pulse.calculate_samples(t=tau)
    # сжатие по дальности
    hologram_rc = range_compression(
        hologram=hologram,
        reference_signal=reference_signal)

    table, estimations = estimate_doppler_centroid(
        hologram_rc=hologram_rc,
        sar_params=params,
        num_blocks=3)

    draw_doppler_centroid_estimations(estimations=estimations, save_folder=save_folder)

    # Для отрисовки сжатой по дальности голограммы 
    # и голограммы после перехода в область Range-Dopler
    # раскомментировать строки ниже 
    # (однако отрисовка занимает много времени и памяти)
    # hologram_rd = fft(x=hologram_rc, axis=0, workers=8)
    # debug_data = SynthesisDebugData(
    #     after_range_compression=hologram_rc,
    #     after_azimuth_fft=hologram_rd)
    # draw_debug_data(debug_data=debug_data, params=params, v_max=0.1, save_folder=save_folder)

    plt.show()
