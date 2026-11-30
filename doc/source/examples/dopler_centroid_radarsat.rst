Оценка центральной частоты Доплера (Radarsat-1)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Описание
~~~~~~~~

| Код примера расположен в репозитории в файле:
| **examples/09/run_dc_estimation_radarsat.py**.
| Листинг с кодом также приведен ниже в конце раздела.

В данном примере выполняется **чтение голограммы Radarsat-1** и **оценка центральной частоты Доплера**.
Оценка выполняется с разделением голограммы на блоки.

.. warning:: 
   | Для выполнения данного примера нужен файл с фрагментом голограммы:
   | **09_R1_25461_FN1_L0_F87.npy**
   |
   | Файл можно загрузить из папки на яндекс-диске: 
   | `<https://disk.360.yandex.ru/d/zB_-BoJ4oU5gAA>`_
   |
   | **Не забудьте поменять в скрипте путь к этому файлу**

.. note::
   | Изначально строки для отрисовки голограммы закомментированы (для экономии памяти и ускорения).
   | В листинге в конце раздела выделены строки, которые нужно раскомментировать для включения отрисовки.
         
После выполнения скрипта выводятся следующие графики:

1. **Голограмма Radarsat-1 (после сжатия по дальности)**

.. image:: /../../examples/09/results/radarsat/1_после_сжатия_по_дальности.png
   :width: 100%

2. **Голограмма Radarsat-1 (в области Range-Dopler)**

.. image:: /../../examples/09/results/radarsat/2_после_перехода_в_Range-Dopler.png
   :width: 100%

3. **Результат оценки центральной частоты Доплера** (3 блока по дальности)

.. only:: latex

   .. list-table::
      :widths: 33 33 33
      :class: borderless

      * - .. image:: /../../examples/09/results/radarsat/dc_estimations/0.png
             :width: 100%
        - .. image:: /../../examples/09/results/radarsat/dc_estimations/1.png
             :width: 100%
        - .. image:: /../../examples/09/results/radarsat/dc_estimations/2.png
             :width: 100%

.. only:: html

   .. grid:: 3
      :gutter: 2
   
      .. grid-item::
         .. image:: /../../examples/09/results/radarsat/dc_estimations/0.png
            :width: 100%

      .. grid-item::
         .. image:: /../../examples/09/results/radarsat/dc_estimations/1.png
            :width: 100%

      .. grid-item::
         .. image:: /../../examples/09/results/radarsat/dc_estimations/2.png
            :width: 100%


Ниже приведен код примера (выделены строки, которые нужно раскомментировать для отрисовки голограммы):

.. literalinclude:: /../../examples/09/run_dc_estimation_radarsat.py
   :linenos:
   :emphasize-lines: 68-73

Задание
~~~~~~~

Еще раз посмотрите на голограмму в области Range-Dopler.
Как из вида голограммы можно понять, что центральная частота Доплера зависит от дальности?