from core.materials import Material
from core.rays import DispersiveRay, Ray


def get_dispersion_n(material: "Material", ray: Ray) -> float:
    if not isinstance(ray, DispersiveRay) or ray.wavelength is None:
        return material.n
    lambda_mkm = ray.wavelength / 1000.0
    A = material.n - material.a_offset
    B = material.empirical_coeff
    return A + B / (lambda_mkm ** 2)
