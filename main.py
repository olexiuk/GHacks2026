from posClasses import *
import math
import numpy as np

# constants for the GRS80 Ellipsoid
A = 6378137
F = 1.0 / 298.57222101
E2 = F * (2 - F)


def cartesian_to_geodetic(car: Cartesian, precision: float = 0.0000001) -> Geodetic:
    long = math.degrees(math.atan2(car.y, car.x))
    p = math.sqrt(car.x ** 2 + car.y ** 2)
    prev_lat = math.atan2(car.z, p * (1 - E2))
    lat = None
    h = None
    for _ in range(100):
        n = A / math.sqrt(1 - E2 * (math.sin(prev_lat) ** 2))
        h = p / math.cos(prev_lat) - n
        lat = math.atan2(car.z, (1 - E2 * n / (n + h)) * p)
        if abs(lat - prev_lat) < precision:
            break
        prev_lat = lat
    return Geodetic(long, math.degrees(lat), h)


def geodetic_to_cartesian(geo: Geodetic) -> Cartesian:
    long = math.radians(geo.longitude)
    lat = math.radians(geo.latitude)
    n = A / math.sqrt(1 - E2 * (math.sin(lat) ** 2))
    x = (n + geo.height) * math.cos(lat) * math.cos(long)
    y = (n + geo.height) * math.cos(lat) * math.sin(long)
    z = ((1 - E2) * n + geo.height) * math.sin(lat)
    return Cartesian(x, y, z)


def cartesian_to_enu_transformation(geo: Geodetic):
    long = math.radians(geo.longitude)
    lat = math.radians(geo.latitude)
    return np.array([
        [-math.sin(long), math.cos(long), 0],
        [-math.sin(lat) * math.cos(long), -math.sin(lat) * math.sin(long), math.cos(lat)],
        [math.cos(lat) * math.cos(long), math.cos(lat) * math.sin(long), math.sin(lat)]
    ])


def convert_from_itrf_to_nad(cartesian):
    transform = np.array([0.99503, -1.90141, -0.52285])
    mas_to_rad = np.pi / (180 * 3600 * 1000)
    rx = -25.91467 * mas_to_rad
    ry = -9.42645 * mas_to_rad
    rz = -11.59935 * mas_to_rad
    matrix = np.array([
        [1, -rz, ry],
        [rz, 1, -rx],
        [-ry, rx, 1]
    ])
    return Cartesian(*((transform + (1 + (1.30504 * (10 ** -6))) * matrix @ cartesian.value).tolist()))


if __name__ == '__main__':
    # starting position measured using the GNSS-850 Antenna in PPP mode
    point_a_geo_wgs84 = Geodetic(-114.12300526834, 51.07739271454, 1111.7562)
    print(f"Point A in wgs84: {point_a_geo_wgs84}")

    # PPP mode gives us our values in ITRF2014 and the clues are in NAD83
    # we will have to convert our point a to the NAD83 datum
    point_a_car_wgs84 = geodetic_to_cartesian(point_a_geo_wgs84)
    point_a_car = convert_from_itrf_to_nad(point_a_car_wgs84)
    point_a_geo = cartesian_to_geodetic(point_a_car)
    print(f"Point A: {point_a_geo}")

    # from clue 1 we get an enu value relative to point a
    # we compute the rotation matrix which can be used to convert enu coordinates to and from cartesian
    enu_transformation_matrix_a = cartesian_to_enu_transformation(point_a_geo)

    # values from clue 1 after converting bearing and distance to east and north values
    point_b_enu = ENU(-145.6389505, -4.820335879, -4.1337)
    # the cartesian form of enu is an offset from point a so b will be point a plus the offset
    point_b_car_offset = Cartesian.from_nparray(enu_transformation_matrix_a.T @ point_b_enu.value)
    point_b_car = point_a_car + point_b_car_offset
    point_b_geo = cartesian_to_geodetic(point_b_car)
    print(f"Point B: {point_b_geo}")

    # from clue 2 we get a cartesian offset from point b so all we must do is add the offset to b
    point_c_car_offset = Cartesian(-31.3159, 109.0370, 72.3824)
    point_c_car = point_b_car + point_c_car_offset
    point_c_geo = cartesian_to_geodetic(point_c_car)
    print(f"Point C: {point_c_geo}")

    # from clue 3 we get enu values relative to point c, so we compute a new rotation matrix
    # with point c as the orign and calculate our point d
    point_d_enu = ENU(-103.3032, 72.1143, 1.0570)
    enu_transformation_matrix_c = cartesian_to_enu_transformation(point_c_geo)
    point_d_car_offset = Cartesian.from_nparray(enu_transformation_matrix_c.T @ point_d_enu.value)
    point_d_car = point_c_car + point_d_car_offset
    point_d_geo = cartesian_to_geodetic(point_d_car)
    print(f"Point D: {point_d_geo}")

    # to solve clue 4 we need the enu coordinates of d in reference to a
    point_d_enu_a = ENU.from_nparray(enu_transformation_matrix_a @ (point_d_car - point_a_car).value)
    print(f"Point D ENU to A: {point_d_enu_a}")

    # from clue 4 we calculated point e in enu using a system of equations, to get e we just needed to get convert
    # the enu coordinates to a cartesian offset and add it to point a
    point_e_enu_a = ENU(-304.49551, 281.57833, point_d_enu_a.u - 2.1718)
    point_e_car_offset = Cartesian.from_nparray(enu_transformation_matrix_a.T @ point_e_enu_a.value)
    point_e_car = point_a_car + point_e_car_offset
    point_e_geo = cartesian_to_geodetic(point_e_car)
    print(f"Point E: {point_e_geo}")

    # from clue 5 we use the info given to us to calculate the similarity transformation matrix
    station1_old = np.array([100, 200])
    station1_new = np.array([90.2782, 431.0722])
    station2_old = np.array([300, 450])
    station2_new = np.array([121.4894, 813.9897])

    old = station2_old - station1_old
    new = station2_new - station1_new
    old_mag = np.linalg.norm(old)
    new_mag = np.linalg.norm(new)

    scale = new_mag / old_mag
    cos = np.dot(old, new) / (old_mag * new_mag)
    sin = (old[0] * new[1] - old[1] * new[0]) / (old_mag * new_mag)

    rotation_matrix = np.array([
        [cos, -sin],
        [sin, cos]
    ])

    # from clue 5 we have the legacy coordinates which we can convert to new coordinates using the previously
    # calculated similarity transformation matrix
    point_f_enu_old = ENU(-95.2378, 129.2901, 5.1496)
    point_f_enu = ENU(*(scale * rotation_matrix @ np.array([point_f_enu_old.e, point_f_enu_old.n])), point_f_enu_old.u)
    enu_transformation_matrix_e = cartesian_to_enu_transformation(point_e_geo)
    point_f_car_offset = Cartesian.from_nparray(enu_transformation_matrix_e.T @ point_f_enu.value)
    point_f_car = point_e_car + point_f_car_offset
    point_f_geo = cartesian_to_geodetic(point_f_car)
    print(f"Point F: {point_f_geo}")

    # to solve for clue 6 we need point f's enu coordinate relative to a
    point_f_enu_a = ENU.from_nparray(enu_transformation_matrix_a @ (point_f_car - point_a_car).value)
    print(f"Point F ENU to A: {point_f_enu_a}")

    # using clue 6 we solved for the intersection of two circles, one of the intersections shown below
    point_g_enu = ENU(-554.50845, 241.81843, point_f_enu_a.u + 0.9332)
    point_g_car_offset = Cartesian.from_nparray(enu_transformation_matrix_a.T @ point_g_enu.value)
    point_g_car = point_a_car + point_g_car_offset
    point_g_geo = cartesian_to_geodetic(point_g_car)

    print(f"Point G: {point_g_geo}")
