#  Copyright (c) 2026. Konstantin Klar
#  All rights reserved.

import numpy as np
from numpy.typing import NDArray

from .initial_functions import initial_function

FloatArray = NDArray[np.float64]


def scheme_explicit(
        u0: initial_function,
        Nx: int,
        Nt: int,
        L: float,
        T: float,
        nu: float
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """
    explicit schema for the 1d heat equation
    :param u0: initial function
    :param Nx: number of spatial intervals on [0, L]
    :param Nt: number of temporal intervals on [0, T]
    :param L: right boundary in space
    :param T: end-time
    :param nu: thermal diffusivity coefficient of the heat-equation
    :return: tuple(u, x, t, CFL) where u is of shape (Nx+1, Nt+1), x of shape (Nx+1), t of shape (Nt+1), CFL is a float
    """

    h = L / Nx
    dt = T / Nt
    CFL = dt * nu / (h ** 2)
    x = np.linspace(0, L, Nx + 1)
    t = np.linspace(0, T, Nt + 1)

    u = np.zeros((Nx + 1, Nt + 1))
    # initial state
    u[:, 0] = u0(x, L)
    # homogenous dirichlet boundary conditions
    u[0, :] = u[-1, :] = 0

    # FD-Matrice
    lam = nu * dt / h ** 2
    A = (1 - 2 * lam) * np.eye(Nx - 1) + lam * np.diag(np.ones(Nx - 2), k=1) + lam * np.diag(np.ones(Nx - 2), k=-1)

    for n in range(1, Nt + 1):
        u[1:Nx, n] = A @ u[1:Nx, n - 1]

    return u, x, t, CFL
