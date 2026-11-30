import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from sar_course.sar_model import (
    LfmPulseModel,
    SarParameters)

from sar_course.visualization import (
    draw_hologram,
    draw_rli,
    draw_response_analysis,
    draw_debug_data)

from sar_course.processing import (
    rda,
    ProcessingParameters,
    SynthesisRuntimeOptions,
    SynthesisDebugOptions)

from sar_course.analysis import (
    find_responses,
    analyze_responses,
    AnalysisParams,
    calculate_theoretical_parameters)


if __name__ == "__main__":
    matplotlib.rc("font", size=14)
    current_folder = os.path.dirname(os.path.abspath(__file__))
    save_folder = os.path.join(current_folder, "results", "sentinel")
    os.makedirs(save_folder, exist_ok=True)
    # модель зондирующего импульса
    # (параметры импульса - из метаданных продукта Sentinel)
    pulse = LfmPulseModel(duration=45.451248822135946e-6, bandwidth=87.60176825036591e6)

    # Параметры съемки (из метаданных продукта Sentinel)
    # примечание: к swst добавлена поправка,
    #             так как синтезируем фрагмент голограммы, не с нулевого столбца
    params = SarParameters(
        pulse_duration=pulse.duration,
        pulse_bandwidth=pulse.bandwidth,
        swst=189.8705331943242e-06,
        swl=99.9074930146599e-06,
        pri=1 / 1870.6564784450536,
        rank=9,
        samp_rate=100092592.64,
        carrier_freq=5.405e9,
        peak_radiated_power=4e3)
    # фрагмент голограммы Sentinel
    # (выбраны строки с 23750 по 27250, столбцы с 7000 по 14000)
    hologram = np.load(os.path.join(current_folder, "../data/06__23750-27250_7000-14000__s1a-s1-raw-s-vv-20180728t014205-20180728t014237-022988-027eb4.npy"))
    m, n = hologram.shape

    # параметры обработки
    # (вычисляются из геометрии съемки. Алгоритм расчета пока не рассматривается)
    proc_params = ProcessingParameters(
        effective_velocity=7195.0,
        azimuth_filter_bandwidth=1392.0,
        doppler_centroid=0.0)
    # запуск RDA
    rli, debug_data = rda(
        hologram=hologram,
        pulse=pulse,
        proc_params=proc_params,
        sar_params=params,
        runtime_opt=SynthesisRuntimeOptions(skip_src=False, skip_rcmc=False),
        debug_opt=SynthesisDebugOptions()
    )
    # теоретические характеристики РЛИ
    theor_params = calculate_theoretical_parameters(
        proc_params=proc_params,
        sar_params=params)
    # положение откликов, которые будем анализировать
    # (выбрали вручную отклик в строке 2020, столбце 1838)
    responses_locations = [(2020, 1838)]
    # запуск анализа откликов
    resp_analysis = analyze_responses(
        image=rli,
        locations=responses_locations,
        params=AnalysisParams(
            velocity=proc_params.effective_velocity,
            prf=params.prf,
            samp_rate=params.samp_rate,
            speed_of_light=params.speed_of_light))

    # визуализация голограммы
    draw_hologram(hologram=hologram, v_max=0.5, save_folder=save_folder)

    # для сохранения и последующего отображения
    # промежуточных шагов - раскомментировать "debug_opt=SynthesisDebugOptions()"
    # при вызове rda(...)
    draw_debug_data(debug_data=debug_data, params=params, v_max=0.1, save_folder=save_folder)

    # отображение результатов анализа для каждого отклика
    for resp in resp_analysis:
        draw_response_analysis(res=resp, theor=theor_params, save_folder=save_folder)
    # отображение РЛИ
    draw_rli(rli=rli, v_min=0.0, v_max=0.005, save_folder=save_folder)

    plt.show()
