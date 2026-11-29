import math
import os.path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from sar_course.sar_model import (
    LfmPulseModel,
    LinearMotionModel,
    SimpleAttitudeModel,
    SincAntennaModel,
    SarParameters,
    SarModel,
    generate_scene)

from sar_course.visualization import (
    draw_pulse,
    draw_motion_and_attitude,
    draw_swath,
    draw_dna,
    draw_scene,
    draw_hologram,
    draw_rli,
    draw_hologram_lines,
    draw_response_analysis,
    draw_debug_data)

from sar_course.processing import (
    range_compression,
    azimuth_compression,
    ProcessingParameters,
    rda,
    SynthesisRuntimeOptions,
    SynthesisDebugOptions)

from sar_course.analysis import (
    find_responses,
    analyze_responses,
    AnalysisParams,
    calculate_theoretical_parameters)


if __name__ == "__main__":
    matplotlib.rc("font", size=14)
    script_folder = os.path.dirname(os.path.abspath(__file__))
    # модель зондирующего импульса
    pulse = LfmPulseModel(duration=3e-6, bandwidth=120e6)

    # модель движения:
    # прямолинейное равномерное движение на высоте 500 м со скоростью 50 м/с
    motion = LinearMotionModel(
        reference_time=0.0,
        reference_position=np.array([0.0, 0.0, 500.0]),
        velocity=np.array([0.0, 50.0, 0.0]))

    # модель ориентации антенны:
    # строго боковой обзор, угол между вертикалью и осью антенны 60 градусов
    attitude = SimpleAttitudeModel(
        view_angle_deg=60.0,
        squint_angle_deg=-4.0,
        motion_model=motion)

    folder = os.path.join(script_folder, "results", f"{attitude.squint_angle_deg:0.1f}".replace(".", "_"))

    # модель диаграммы направленности антенны:
    # sinc, ширина по азимуту 8 градусов, по углу места 40 градусов,
    # коэффициент усиления 20 дБ
    antenna = SincAntennaModel(
        azimuth_width_deg=8.0,
        elevation_width_deg=40.0,
        max_gain_db=20.0)

    # параметры съемки
    params = SarParameters(
        pulse_duration=pulse.duration,
        pulse_bandwidth=pulse.bandwidth,
        swst=4e-6,
        swl=6e-6,
        pri=1 / 1000.0,
        samp_rate=150e6,
        carrier_freq=9.6e9,
        peak_radiated_power=1e3)

    # вычисяем ширину спектра по азимуту
    # (определяется шириной ДНА по азимуту)
    azimuth_bw = 2 * np.linalg.norm(motion.velocity) * math.radians(antenna.azimuth_width_deg) / params.wavelength

    assert azimuth_bw * 1.2 < params.prf, f"маленькая частота повторения: azimuth_bw ({azimuth_bw:0.1f}), prf ({params.prf:0.1f})"
    assert pulse.bandwidth * 1.2 < params.samp_rate, f"маленькая частота дискретизации: bandwidth ({pulse.bandwidth:0.1f}), samp_rate ({params.samp_rate:0.1f})"

    scene = generate_scene(params=params, motion=motion, num_points=2)

    model = SarModel(
        motion=motion,
        attitude=attitude,
        pulse=pulse,
        antenna=antenna,
        params=params
    )

    # раскомментировать для визуализации импульса
    # draw_pulse(pulse=pulse)

    # раскомментировать для визуализации траектории, ориентации и ДНА
    # fig = draw_motion_and_attitude(
    #     t=np.linspace(-5.0, 5.0, 5),
    #     attitude=attitude,
    #     motion=motion)
    # draw_scene(reflectors=scene, ax=fig.gca())
    # draw_swath(t=0.0, motion=motion, params=params, ax=fig.gca())
    # draw_dna(
    #     t=0.0,
    #     motion=motion,
    #     attitude=attitude,
    #     params=params,
    #     azimuth_width_deg=antenna.azimuth_width_deg,
    #     elevation_width_deg=antenna.elevation_width_deg,
    #     ax=fig.gca())
    # plt.show()

    # формируем модельную голограмму
    hologram = model.run_simulation(t_start=-4.0, t_end=4.0, scene=scene)
    num_lines, num_cols = hologram.shape

    # параметры обработки
    # (обрабатываем всю полосу и не учитываем центральную частоту Доплера)
    proc_params = ProcessingParameters(
        effective_velocity=50.0,
        azimuth_filter_bandwidth=params.prf,
        doppler_centroid=0)
    # параметры обработки
    # (обрабатываем только "полезную" полосу и учитываем центральную частоту Доплера)
    # proc_params = ProcessingParameters(
    #     effective_velocity=50.0,
    #     azimuth_filter_bandwidth=azimuth_bw,
    #     doppler_centroid=-200)
    # запускаем алгоритм RDA
    rli, debug_data = rda(
        hologram=hologram,
        pulse=pulse,
        proc_params=proc_params,
        sar_params=params,
        runtime_opt=SynthesisRuntimeOptions(skip_src=False, skip_rcmc=False),
        debug_opt=SynthesisDebugOptions(),
    )
    # теоретические характеристики РЛИ
    theor_params = calculate_theoretical_parameters(
        proc_params=proc_params,
        sar_params=params)
    # поиск откликов от целей на РЛИ
    responses_locations = find_responses(image=rli)
    # запуск анализа откликов
    resp_analysis = analyze_responses(
        image=rli,
        locations=responses_locations,
        params=AnalysisParams(
            velocity=proc_params.effective_velocity,
            prf=params.prf,
            samp_rate=params.samp_rate,
            speed_of_light=params.speed_of_light))
    # визуализация голограммы на различных этапах обработки
    # (выбрали столбцы с 400 по 415, чтобы посмотреть сигнал от цели в увеличенном масштабе)
    draw_debug_data(debug_data=debug_data, col_1=400, col_2=435, save_folder=folder, params=params)
    # визуализация РЛИ
    draw_rli(rli=rli, v_min=0, v_max=0.1)
    # отображение результатов анализа для каждого отклика
    for resp in resp_analysis:
        draw_response_analysis(res=resp, theor=theor_params, save_folder=folder)

    plt.show()
