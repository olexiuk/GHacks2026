from __future__ import annotations
from numpy.typing import NDArray
import numpy as np

# wrappers for ndarrays to help keep track of different coordinates


class Geodetic:
    def __init__(self, longitude: float, latitude: float, height: float):
        self._value: NDArray = np.array([longitude, latitude, height])

    @property
    def longitude(self):
        return self._value[0]

    @property
    def latitude(self):
        return self._value[1]

    @property
    def height(self):
        return self._value[2]

    @property
    def value(self):
        return self._value.copy()

    def __str__(self) -> str:
        return f"long: {self._value[0]}, lat: {self._value[1]}, height: {self._value[2]}"


class Cartesian:
    def __init__(self, x: float, y: float, z: float):
        self._value: NDArray = np.array([x, y, z])

    @classmethod
    def from_nparray(cls, nparray):
        return cls(*nparray)

    @property
    def x(self):
        return self._value[0]

    @property
    def y(self):
        return self._value[1]

    @property
    def z(self):
        return self._value[2]

    @property
    def value(self):
        return self._value.copy()

    def __str__(self) -> str:
        return f"x: {self._value[0]}, y: {self._value[1]}, z: {self._value[2]}"

    def __add__(self, other) -> Cartesian:
        if not isinstance(other, Cartesian):
            raise TypeError(f"{type(other)} cannot be added to Cartesian")
        return Cartesian(*(self._value + other.value))

    def __sub__(self, other) -> Cartesian:
        if not isinstance(other, Cartesian):
            raise TypeError(f"{type(other)} cannot be added to Cartesian")
        return Cartesian(*(self._value - other.value))


class ENU:
    def __init__(self, easting: float, northing: float, up: float):
        self._value: NDArray = np.array([easting, northing, up])

    @classmethod
    def from_nparray(cls, nparray):
        return cls(*nparray)

    @property
    def e(self):
        return self._value[0]

    @property
    def n(self):
        return self._value[1]

    @property
    def u(self):
        return self._value[2]

    @property
    def value(self):
        return self._value.copy()

    def __str__(self) -> str:
        return f"easting: {self._value[0]}, northing: {self._value[1]}, up: {self._value[2]}"
