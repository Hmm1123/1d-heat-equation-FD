#  Copyright (c) 2026. Konstantin Klar
#  All rights reserved.

# The initial functions
from typing import Callable

import numpy as np
from numpy.typing import NDArray

type FloatOrArray = float | NDArray[np.float64]
type initial_function = Callable[[FloatOrArray, float], float]


def gaussian_initial_function(x: FloatOrArray, L: float):
    return np.exp(-5 * (x - L / 2) ** 2)


def step_initial_function(x: FloatOrArray, L: float):
    u = np.zeros_like(x)
    mask = (L / 2 - 1 <= x) & (x <= L / 2 + 1)
    u[mask] = 1
    return u


def sin_initial_function(x: FloatOrArray, L: float):
    return np.sin(np.pi * x / L)
