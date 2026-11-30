import abc
import math
from dataclasses import dataclass

from tqdm import tqdm
import numpy as np


@dataclass
class PulseModel(abc.ABC):
    """Базовый класс для моделей зондирующих импульсов"""
    # длительность импульса [с]
    duration: float
    # полоса сигнала [Гц]
    bandwidth: float

    @abc.abstractmethod
    def calculate_samples(self, t: np.ndarray) -> np.ndarray:
        """Вычисляет комплексные отсчеты зондирующего импульса
        для заданных моментов времени
        :param t: моменты времени (0 - начало импульса)
        :return: комплексные отсчеты
        """
        pass


class LfmPulseModel(PulseModel):
    """Модель ЛЧМ-импульса"""

    positive: bool 

    def __init__(self, duration: float, bandwidth: float, positive: bool = True):
        super().__init__(duration=duration, bandwidth=bandwidth)
        self.positive = positive

    def calculate_samples(self, t: np.ndarray) -> np.ndarray:
        # производная частота по времени (ramp-rate)
        kr = self.bandwidth / self.duration
        if not self.positive:
            kr = -kr
        # длительность импульса
        tp = self.duration
        # массив для отсчетов сигнала
        s = np.zeros(shape=t.shape, dtype=np.complex64)
        #
        s[:] = np.exp(1j * np.pi * kr * (t - tp / 2)**2)
        # учитываем, что импульс не равен нулю только на интервале [0, tp]
        s *= np.where((t >= 0.0) & (t <= tp), 1.0, 0.0)

        return s


@dataclass
class Reflector:
    """Параметры отражателя"""
    # координата x [м]
    x: float
    # координата y [м]
    y: float
    # координата z [м]
    z: float
    # ЭПР [м^2]
    sigma: float = 1.0

    @property
    def r(self) -> np.ndarray:
        """радиус-вектор отражателя"""
        return np.array([self.x, self.y, self.z])


class MotionModel(abc.ABC):
    """Базовый класс для моделей движения РСА"""
    @abc.abstractmethod
    def calculate_state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Вычисляет положение и скорость РСА в заданный момент времени
        :param t: момент времени
        :return: (r, v):
                 - r: координаты РСА в момент времени t, shape = (3,)
                 - v: вектор скорости РСА в момент времени t, shape = (3,)
        """
        pass


@dataclass
class LinearMotionModel(MotionModel):
    """Модель прямолинейного равномерного движения РСА"""
    reference_time: float
    reference_position: np.ndarray
    velocity: np.ndarray

    def calculate_state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        r0 = self.reference_position
        v = self.velocity
        t0 = self.reference_time
        r = r0 + (t - t0) * v
        return r, v


class AntennaModel(abc.ABC):
    """Базовый класс для моделей ДНА (диаграмма направленности антенны)"""

    def calculate_gain(self, direction: np.ndarray) -> float:
        """Вычисляет коэффициент усиления антенны для заданного направления
        :param direction: направляющий вектор (в системе координат антенны),
                          shape = (3,)
        :return: коэффициент усиления
        """
        pass


@dataclass
class SincAntennaModel(AntennaModel):
    """Модель антенны sinc"""
    # ширина по уровню -3 дБ по азимуту [град]
    azimuth_width_deg: float
    # ширина по уровню -3 дБ по углу места [град]
    elevation_width_deg: float
    # коэффициент усиления в максимуме [дБ]
    max_gain_db: float

    def calculate_gain(self, direction: np.ndarray) -> float:
        # нормируем направляющий вектор
        n = direction / np.linalg.norm(direction)
        # угол между n и осью X
        theta_h = np.rad2deg(np.arccos(n[0]))
        # угол между n и осью Y
        theta_v = np.rad2deg(np.arccos(n[1]))
        # коэффициент усиления в максимуме
        g0_db = self.max_gain_db
        # переводим дБ в разы
        g0 = 10**(g0_db / 10.0)
        # ширина по уровню -3 дБ по азимуту
        bw_h = self.azimuth_width_deg
        # ширина по уровню -3 дБ по углу места
        bw_v = self.elevation_width_deg
        # формула из учебников
        g = (
            g0
            * np.sinc(0.884 * (theta_h - 90.0) / bw_h)**2
            * np.sinc(0.884 * (theta_v - 90.0) / bw_v)**2
        )
        return g


class AttitudeModel(abc.ABC):
    """Базовый класс для моделей ориентации антенны"""

    def calculate_attitude(self, t: float) -> np.ndarray:
        """Вычисляет матрицу ориентации системы координат антенны
        в заданный момент времени.

        Размеры матрицы: (3, 3)
        Каждый столбец матрицы - координаты базисного вектора:
         - M[:, 0]: координаты оси X антенны
         - M[:, 1]: координаты оси Y антенны
         - M[:, 2]: координаты оси Z антенны
        :param t: момент времени
        :return:
        """
        pass


@dataclass
class SimpleAttitudeModel(AttitudeModel):
    """Простейшая модель ориентации"""
    # угол визирования [град]
    view_angle_deg: float
    # угол скоса [град]
    squint_angle_deg: float
    # модель движения РСА
    motion_model: MotionModel

    def calculate_attitude(self, t: float) -> np.ndarray:
        # положение и скорость в момент времени t
        r, v = self.motion_model.calculate_state(t=t)
        # 1. путевая система координат
        #    (координаты - относительно глобальной СК)
        # ey - вдоль проекции вектора на горизонтальную плоскость XY
        ey = np.array([v[0], v[1], 0.0])
        ey /= np.linalg.norm(ey)
        # ez - вдоль вертикали вверх
        ez = np.array([0.0, 0.0, 1.0])
        # ey - дополняет базис до правой тройки векторов
        ex = np.cross(ey, ez)
        # матрица перехода из путевой в глобальную СК
        m_vel_to_global = np.vstack((ex, ey, ez)).T
        # 2. система координат антенны
        #    (координаты - относительно путевой СК)
        gamma = np.deg2rad(self.view_angle_deg)
        psi = np.deg2rad(self.squint_angle_deg)
        ax = np.array([
            -np.sin(psi),
            np.cos(psi),
            0.0
        ])
        ay = np.array([
            np.cos(gamma) * np.cos(psi),
            np.cos(gamma) * np.sin(psi),
            np.sin(gamma)
        ])
        az = np.cross(ax, ay)
        m_ant_to_vel = np.vstack((ax, ay, az)).T

        m_ant_to_global = np.dot(m_vel_to_global, m_ant_to_vel)
        return m_ant_to_global


@dataclass
class SarParameters:
    #: длительность зондирующего импульса [с]
    pulse_duration: float
    #: ширина спектра зондирующего импульса [Гц]
    pulse_bandwidth: float
    #: задержка строба приема [с] (Sampling Window Start Time)
    swst: float
    #: длительность строба приема [с] (Sampling Window Length)
    swl: float
    #: период повторения импульсов [с] (Pulse Repetition Interval)
    pri: float
    #: частота дискретизации АЦП [Гц]
    samp_rate: float
    #: частота несущей [Гц]
    carrier_freq: float
    #: импульсная излучаемая мощность [Вт]
    peak_radiated_power: float
    #: скорость света [м/с]
    speed_of_light: float = 2.99792458e8
    #: ранг (количество периодов между излучением сигнала и приемом отраженного сигнала)
    rank: int = 0

    @property
    def wavelength(self) -> float:
        """длина волны несущей [м]"""
        return self.speed_of_light / self.carrier_freq

    @property
    def prf(self) -> float:
        """частота повторения импульсов [Гц]
           (Pulse Repetition Frequency)
        """
        return 1.0 / self.pri

    @property
    def min_range_delay(self) -> float:
        return self.rank * self.pri + self.swst


@dataclass
class SarModel:
    # модель движения РСА
    motion: MotionModel
    # модель ориентации антенны
    attitude: AttitudeModel
    # модель зондирующего импульса
    pulse: PulseModel
    # модель ДНА (диаграмма направленности антенны)
    antenna: AntennaModel
    # параметры работы РСА
    params: SarParameters

    def run_simulation(
            self,
            t_start: float,
            t_end: float,
            scene: list[Reflector]
    ) -> np.ndarray:
        """Формирует модельную голограмму

        :param t_start: время начала съемки
        :param t_end: время конца съемки
        :param scene: сцена (набор отражателей)
        :return: комплексные отсчеты для одного строба приема
        """
        # распаковываем параметры
        p_imp = self.params.peak_radiated_power
        wavelength = self.params.wavelength
        c = self.params.speed_of_light
        swst = self.params.swst
        swl = self.params.swl
        fs = self.params.samp_rate
        fc = self.params.carrier_freq
        pri = self.params.pri
        # инициализируем массивы
        ## медленное время: моменты начала излучения
        t_slow = np.arange(t_start, t_end, pri)
        # быстрое время: моменты, соответствующие отсчетам АЦП
        # (относительно начала текущего строба излучения)
        t_fast = np.arange(swst, swst + swl, 1 / fs)
        ## голограмма
        hologram = np.zeros(shape=(t_slow.size, t_fast.size), dtype=np.complex64)

        # цикл по всем периодам
        for i in tqdm(range(t_slow.size)):
            t = float(t_slow[i])
            # 1. вычисляем положение и скорость РСА
            rs, vs = self.motion.calculate_state(t=t)
            # 2. вычисляем ориентацию антенны
            ## матрица ориентации СК антенны относительно глобальной СК
            m_ant_to_global = self.attitude.calculate_attitude(t=t)
            ## матрица перехода из глобальной СК в СК антенны
            m_global_to_ant = np.linalg.inv(m_ant_to_global)

            # цикл по всем отражателям
            for j, reflector in enumerate(scene):
                sigma = reflector.sigma
                # 4. расстояние между РСА и отражателем в момент начала излучения
                r1 = np.linalg.norm(rs - reflector.r)
                # 5. расстояние между РСА и отражателем в момент отражения
                #    (пока пренебрегаем смещением РСА за время распространения)
                r2 = r1
                # 6. вектор, проведенный от антенны дл цели
                #    (координаты в глобальной СК)
                n_global = reflector.r - rs
                # 7. переход в СК антенны
                n_ant = np.dot(m_global_to_ant, n_global)
                # 8. вычисление коэффициента усиления для направления на цель
                g = self.antenna.calculate_gain(direction=n_ant)
                # считаем, что коэффициенты усиления
                # передающей и принимающей антенны - одинаковые
                ge = gr = g

                # 9. вычисление задержки
                dt = (r1 + r2) / c
                # 10. вычисление амплитуды отраженного сигнала
                #    (формула из лекции для коэффициента "A")
                A = np.sqrt(
                    (p_imp * ge * gr * sigma * wavelength**2)
                    / ((4 * np.pi)**3 * r1**2 * r2**2)
                )
                # 11. вычисление отсчетов сигнала
                #     (формула из лекции)
                g = (
                    A
                    * self.pulse.calculate_samples(t_fast - dt)
                    * np.exp(-2j * np.pi * fc * dt)
                )
                # 12. отраженный от цели сигнал добавляется к общему результату
                #     (модель РСА - линейная)
                hologram[i, :] += g

        return hologram


def generate_scene(
        params: SarParameters,
        motion: MotionModel,
        num_points: int) -> list[Reflector]:
    """Вспомогательная функция для генерации точек сцены.
    Расставляет точки равномерно в полосе захвата вдоль линии по дальности

    :param params: параметры модели РСА
    :param motion: модель движения
    :param num_points: количество точек
    :return: набор точек (отражателей)
    """
    r, v = motion.calculate_state(t=0.0)
    h = r[2]
    r_near = params.swst * params.speed_of_light / 2
    r_far = (params.swst + params.swl - params.pulse_duration) * params.speed_of_light / 2
    dr = r_far - r_near
    range_grid = np.linspace(r_near + 0.1 * dr, r_far - 0.1 * dr, num_points)

    res = list()
    for rng in range_grid:
        res.append(
            Reflector(
                x=math.sqrt(rng**2 - h**2),
                y=0.0,
                z=0.0)
        )

    return res
