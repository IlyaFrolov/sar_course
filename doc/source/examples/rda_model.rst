Синтез РЛИ из модельной голограммы
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Описание
~~~~~~~~

| Код примера расположен в репозитории в файле:
| **examples/06/run_rda_model.py**.
| Листинг с кодом также приведен ниже в конце раздела.

В данном примере выполняется **формирование модельной голограммы** и **синтез РЛИ**.
Параметры моделирования:

* прямолинейное равномерное движение РСА
* 2 отражателя
* излучается ЛЧМ-импульс

После завершения моделирования съемки и синтеза РЛИ выводятся следующие графики:

1. **Результаты моделирования съемки**

  1.1 Голограмма (модуль, действительная и мнимая части)

  .. image:: /../../examples/06/results/model/hologram.png
     :width: 100%

  1.2 Центральная строка голограммы

  .. image:: /../../examples/06/results/model/hologram_lines.png
     :width: 100%

3. **Промежуточные этапы синтеза РЛИ**

.. only:: latex

   .. list-table::
      :widths: 50 50
      :class: borderless

      * - .. image:: /../../examples/06/results/model/1_после_сжатия_по_дальности.png
             :width: 100%
        - .. image:: /../../examples/06/results/model/2_после_перехода_в_Range-Dopler.png
             :width: 100%
      * - .. image:: /../../examples/06/results/model/3_после_SRC.png
             :width: 100%
        - .. image:: /../../examples/06/results/model/4_после_RCMC.png
             :width: 100%

.. only:: html

   .. grid:: 2
      :gutter: 2
   
      .. grid-item::
         .. image:: /../../examples/06/results/model/1_после_сжатия_по_дальности.png
            :width: 100%

         .. image:: /../../examples/06/results/model/3_после_SRC.png
            :width: 100%
   
      .. grid-item::
         .. image:: /../../examples/06/results/model/2_после_перехода_в_Range-Dopler.png
            :width: 100%
   
         .. image:: /../../examples/06/results/model/4_после_RCMC.png
            :width: 100%

4. **Результаты синтеза**

  4.1 РЛИ (2 небольшие точки, на изображении могут быть не видны)

  .. image:: /../../examples/06/results/model/rli.png
     :width: 100%

  4.2  Результаты анализа откликов для двух отражателей

  .. image:: /../../examples/06/results/model/цель_№0_i_1400_j_45.png
     :width: 100%

  .. image:: /../../examples/06/results/model/цель_№1_i_1400_j_405.png
     :width: 100%

Ниже приведен код примера:

.. literalinclude:: /../../examples/06/run_rda_model.py
   :linenos:
   :emphasize-lines: 136

Задание
~~~~~~~

Обратим внимание на настройки алгоритма RDA:

.. literalinclude:: /../../examples/06/run_rda_model.py
   :linenos:
   :emphasize-lines: 6
   :lineno-start: 131
   :lines: 131-138

Предусмотрена возможность отключения некоторых шагов RDA:

* Можно отключить вторичное сжатие по дальности:

.. code-block:: python
   :emphasize-lines: 6

    rli, debug_data = rda(
        hologram=hologram,
        pulse=pulse,
        proc_params=proc_params,
        sar_params=params,
        runtime_opt=SynthesisRuntimeOptions(skip_src=True, skip_rcmc=False),
        debug_opt=SynthesisDebugOptions(),
    )
   
* Можно отключить коррекцию миграции дальности:

.. code-block:: python
   :emphasize-lines: 6

    rli, debug_data = rda(
        hologram=hologram,
        pulse=pulse,
        proc_params=proc_params,
        sar_params=params,
        runtime_opt=SynthesisRuntimeOptions(skip_src=False, skip_rcmc=True),
        debug_opt=SynthesisDebugOptions(),
    )

**Задачи и вопросы:**

#. Запустить синтез РЛИ без SRC
#. Запустить синтез РЛИ без RCMC
#. Посмотреть, как изменится РЛИ (см. результаты анализа откликов)
#. Вопрос: почему отключение SRC не оказало существенного влияния на результат?

