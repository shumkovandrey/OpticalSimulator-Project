from typing import Optional

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation as R

from core.materials import Material
from core.rays import Ray
from surfaces.base import BaseSurface


class SphereSurface(BaseSurface):

    def __init__(
        self,
        radius,
        rotation_degrees=(0, 0, 0),
        material=None,
        edge_radius=None,
        thickness=0.0,
        lens_origin=None,
        lens_axis=None,

    ):
        if lens_origin is None:
            self.lens_origin = np.array([0.0, 0.0, 0.0])
        else:
            self.lens_origin = np.array(lens_origin, dtype=float)

        self.radius = radius

        if lens_axis is not None:
            self.lens_axis = np.array(lens_axis, dtype=float) / np.linalg.norm(lens_axis)
        else:
            base_axis = np.array([1.0, 0.0, 0.0])
            rot = R.from_euler("xyz", rotation_degrees, degrees=True).as_matrix()
            self.lens_axis = rot @ base_axis
            self.lens_axis /= np.linalg.norm(self.lens_axis)
        self.center = self.lens_origin - self.radius * self.lens_axis

        self.material = material if material is not None else Material(n=1.0)
        self.edge_radius = edge_radius if edge_radius is not None else 0.0
        self.thickness = thickness

    def rotate(self, angles_deg):
        rot = R.from_euler("xyz", angles_deg, degrees=True).as_matrix()
        v = self.center - self.lens_origin  # вектор от вершины к центру
        self.center = self.lens_origin + rot @ v
        self.lens_axis = rot @ self.lens_axis

    def translate(self, vec):
        self.center += np.asarray(vec)
        self.lens_origin += np.asarray(vec)

    def intersect(self, ray: Ray) -> Optional[float]:
        # Вектор от центра базовой сферы до начала луча
        oc = ray.origin - self.center

        # Вычисление коэффициентов квадратного уравнения для пересечения луча со сферой
        a = np.dot(ray.direction, ray.direction)
        b = 2.0 * np.dot(oc, ray.direction)
        c = np.dot(oc, oc) - self.radius**2

        # Дискриминант квадратного уравнения
        disc = b**2 - 4 * a * c
        if disc < 0:
            # Дискриминант отрицательный: луч проходит мимо сферы
            return None

        # Нахождение двух возможных точек пересечения
        t1 = (-b - np.sqrt(disc)) / (2.0 * a)
        t2 = (-b + np.sqrt(disc)) / (2.0 * a)

        valid_ts = []
        # Фильтрация и проверка найденных точек
        for t in (t1, t2):
            if t <= 1e-6:
                # Исключаем пересечения позади луча или на его старте
                continue

            # Вычисляем 3D-координаты потенциальной точки пересечения
            hit_p = ray.origin + ray.direction * t

            # Проверка по радиусу апертуры
            # Находим вектор от центра объекта до точки пересечения
            vec_to_hit = hit_p - self.lens_origin

            # Проекция этого вектора на оптическую ось линзы (смещение по глубине)
            projection = np.dot(vec_to_hit, self.lens_axis)

            # Вычисляем кратчайшее расстояние от точки пересечения до оси направления объекта
            dist_to_axis = np.linalg.norm(vec_to_hit - projection * self.lens_axis)

            r_max = float(self.edge_radius)

            # Проверяем, входит ли точка в радиальные границы линзы
            if dist_to_axis <= r_max + 1e-5:
                # Проверка на принадлежность точки правильной полусфере
                # Т.к. сферическая поверхность это сегмент, а не полная сфера, точка должна лежать на нужной части, а не на её противоположной половине.
                # Вычисляем максимальную толщину сегмента линзы
                sagitta = abs(self.radius) - np.sqrt(max(0.0, abs(self.radius) ** 2 - r_max**2))

                # Проверяем, что смещение точки пересечения вдоль оси не превышает толщину нужной части
                if abs(projection) <= (sagitta + 1e-4):
                    valid_ts.append(t)  # Точка прошла обе проверки, добавляем в список валидных

        # Возвращаем ближайшее корректное пересечение, если такое есть
        return min(valid_ts) if valid_ts else None

    def get_normal(self, point: np.ndarray) -> np.ndarray:
        normal = (point - self.center) / self.radius
        return normal / np.linalg.norm(normal)

    def get_mesh(self, quality=1.0):
        if self.edge_radius <= 0:
            return pv.PolyData()

        n_radial = max(0, int(16 * quality))
        n_azimuth = max(0, int(32 * quality))

        rs = np.linspace(0, self.edge_radius, n_radial)
        phis = np.linspace(0, 2 * np.pi, n_azimuth)
        r_grid, phi_grid = np.meshgrid(rs, phis)

        y_loc = r_grid * np.cos(phi_grid)
        z_loc = r_grid * np.sin(phi_grid)
        r = np.sqrt(y_loc ** 2 + z_loc ** 2)

        abs_R = abs(self.radius)
        discr = abs_R ** 2 - r ** 2
        discr = np.maximum(discr, 0.0)
        sag = abs_R - np.sqrt(discr)

        if self.radius > 0:
            x_loc = -sag
        else:
            x_loc = sag

        grid = pv.StructuredGrid(x_loc, y_loc, z_loc)
        return grid.extract_surface(algorithm="dataset_surface")

    def apply_transform(self, mat):
        R_mat = mat[:3, :3]
        t_mat = mat[:3, 3]
        self.lens_origin = R_mat @ self.lens_origin + t_mat
        self.lens_axis = R_mat @ self.lens_axis
        self.center = self.lens_origin - self.radius * self.lens_axis
