Синтез РЛИ из реальной голограммы (Sentinel-1)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Описание
~~~~~~~~

| Код примера расположен в репозитории в файле:
| **examples/06/run_rda_sentinel.py**.
| Листинг с кодом также приведен ниже в конце раздела.

В данном примере выполняется **чтение фрагмента голограммы Sentinel-1** и **синтез РЛИ**.


.. warning:: 
   | Для выполнения данного примера нужен файл с фрагментом голограммы:
   | **06__23750-27250_7000-14000__s1a-s1-raw-s-vv-20180728t014205-20180728t014237-022988-027eb4.npy**
   | 
   | Файл можно загрузить из папки на яндекс-диске: 
   | `<https://disk.360.yandex.ru/d/zB_-BoJ4oU5gAA>`_
   |
   | **Не забудьте поменять в скрипте путь к этому файлу**
         
После синтеза РЛИ выводятся следующие графики:

1. **Фрагмент голограммы Sentinel-1**

.. image:: /../../examples/06/results/sentinel/hologram.png
   :width: 100%

2. **Промежуточные этапы синтеза РЛИ**

.. only:: latex

   .. list-table::
      :widths: 50 50
      :class: borderless

      * - .. image:: /../../examples/06/results/sentinel/1_после_сжатия_по_дальности.png
             :width: 100%
        - .. image:: /../../examples/06/results/sentinel/2_после_перехода_в_Range-Dopler.png
             :width: 100%
      * - .. image:: /../../examples/06/results/sentinel/3_после_SRC.png
             :width: 100%
        - .. image:: /../../examples/06/results/sentinel/4_после_RCMC.png
             :width: 100%

.. only:: html

   .. grid:: 2
      :gutter: 2
   
      .. grid-item::
         .. image:: /../../examples/06/results/sentinel/1_после_сжатия_по_дальности.png
            :width: 100%

         .. image:: /../../examples/06/results/sentinel/3_после_SRC.png
            :width: 100%
   
      .. grid-item::
         .. image:: /../../examples/06/results/sentinel/2_после_перехода_в_Range-Dopler.png
            :width: 100%
   
         .. image:: /../../examples/06/results/sentinel/4_после_RCMC.png
            :width: 100%

4. **Результаты синтеза**

  4.1 РЛИ

  .. image:: /../../examples/06/results/sentinel/rli.png
     :width: 100%

  4.2  Результаты анализа откликов для яркого отклика

  .. image:: /../../examples/06/results/sentinel/цель_№0_i_2020_j_1838.png
     :width: 100%


Ниже приведен код примера:

.. literalinclude:: /../../examples/06/run_rda_sentinel.py
   :linenos:
   :emphasize-lines: 54


Задание
~~~~~~~

Обратим внимание на настройки алгоритма RDA:

.. literalinclude:: /../../examples/06/run_rda_sentinel.py
   :linenos:
   :emphasize-lines: 6
   :lineno-start: 64
   :lines: 64-71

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