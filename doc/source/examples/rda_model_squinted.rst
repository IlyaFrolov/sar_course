Синтез РЛИ из модельной голограммы (скошенный обзор)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Описание
~~~~~~~~

| Код примера расположен в репозитории в файле:
| **examples/07/run_rda_model_squinted.py**.
| Листинг с кодом также приведен ниже в конце раздела.

В данном примере выполняется **формирование модельной голограммы** и **синтез РЛИ**.
Параметры моделирования:

* прямолинейное равномерное движение РСА
* 2 отражателя
* излучается ЛЧМ-импульс
* угол скоса 6 градусов
* ширина ДНА по азимуту 8 градусов

После завершения моделирования съемки и синтеза РЛИ выводятся следующие графики:

1. **Результаты моделирования съемки**

  1.1 Голограмма (модуль, действительная и мнимая части)

  .. image:: /../../examples/07/results/hologram.png
     :width: 100%

  1.2 Центральная строка голограммы

  .. image:: /../../examples/07/results/hologram_lines.png
     :width: 100%

3. **Промежуточные этапы синтеза РЛИ**

.. only:: latex

   .. list-table::
      :widths: 50 50
      :class: borderless

      * - .. image:: /../../examples/07/results/1_после_сжатия_по_дальности.png
             :width: 100%
        - .. image:: /../../examples/07/results/2_после_перехода_в_Range-Dopler.png
             :width: 100%
      * - .. image:: /../../examples/07/results/3_после_SRC.png
             :width: 100%
        - .. image:: /../../examples/07/results/4_после_RCMC.png
             :width: 100%

.. only:: html

   .. grid:: 2
      :gutter: 2
   
      .. grid-item::
         .. image:: /../../examples/07/results/1_после_сжатия_по_дальности.png
            :width: 100%

         .. image:: /../../examples/07/results/3_после_SRC.png
            :width: 100%
   
      .. grid-item::
         .. image:: /../../examples/07/results/2_после_перехода_в_Range-Dopler.png
            :width: 100%
   
         .. image:: /../../examples/07/results/4_после_RCMC.png
            :width: 100%

4. **Результаты синтеза**

  4.1 РЛИ (2 небольшие точки, на изображении могут быть не видны)

  .. image:: /../../examples/07/results/rli.png
     :width: 190mm

  4.2  Результаты анализа откликов для двух отражателей

  .. image:: /../../examples/07/results/цель_№0_i_4000_j_45.png
     :width: 190mm

  .. image:: /../../examples/07/results/цель_№1_i_4000_j_405.png
     :width: 190mm

Ниже приведен код примера:

.. literalinclude:: /../../examples/07/run_rda_model_squinted.py
   :linenos:
   :emphasize-lines: 63,70,131

Задание
~~~~~~~

Обратим внимание на параметры обработки:

.. literalinclude:: /../../examples/07/run_rda_model_squinted.py
   :linenos:
   :emphasize-lines: 4
   :lineno-start: 128
   :lines: 128-131

Здесь задана центральная частота Доплера 200 Гц. 
Это соответствует середине спектра голограммы по азимуту (см. графики для голограммы в области Range-Dopler).


**Задачи и вопросы:**

1. Запустить синтез РЛИ с неправильной частотой Доплера (0 Гц вместо 200 Гц) и оценить результат (см. результаты анализа откликов):

.. code-block:: python
   :emphasize-lines: 4

    proc_params = ProcessingParameters(
        effective_velocity=50.0,
        azimuth_filter_bandwidth=azimuth_bw,
        doppler_centroid=0)

2. Запустить синтез РЛИ с уменьшенной шириной фильтра по азимуту и оценить результат (см. результаты анализа откликов):

.. code-block:: python
   :emphasize-lines: 3

    proc_params = ProcessingParameters(
        effective_velocity=50.0,
        azimuth_filter_bandwidth=azimuth_bw / 2,
        doppler_centroid=200)
