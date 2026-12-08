#  Copyright (c) 2026. Konstantin Klar
#  All rights reserved.


import numpy as np
import pytest

from heat1d import scheme_implicit, scheme_explicit, scheme_crank_nicolson
from heat1d.initial_functions import (
    gaussian_initial_function,
    sin_initial_function,
    step_initial_function,
)

INITIAL_FUNCTIONS = [
    gaussian_initial_function,
    sin_initial_function,
    step_initial_function,
]
SCHEMES = [
    scheme_explicit,
    scheme_implicit,
    scheme_crank_nicolson,
]

@pytest.mark.parametrize("u0", INITIAL_FUNCTIONS)
def test_initial_functions_shape(u0):
    x = np.linspace(0, 1, 100)
    L = 10

    u = u0(x, L)
    assert u.shape == x.shape


@pytest.mark.parametrize("u0", INITIAL_FUNCTIONS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_scheme_shapes_and_boundary_condition_and_initial_function(u0, scheme):
    L = 10
    T = 4
    nu = 3.2
    Nx = 100
    Nt = 100

    u, x, t, _ = scheme(u0, Nx, Nt, L, T, nu)
    assert u.shape == (Nx + 1, Nt + 1)
    assert x.shape == (Nx + 1,)
    assert t.shape == (Nt + 1,)
    assert np.all(u[[0, -1], :] == 0)
    assert np.allclose(u[1:Nx, 0], u0(x[1:Nx], L))


@pytest.mark.parametrize("u0", INITIAL_FUNCTIONS)
def test_maximum_principle_explicit(u0):
    L = 10
    T = 4
    nu = 3.2
    Nx = 100
    # explicit scheme is stable only if CFL <= 0.5
    CFL = 0.5
    # CFL = nu * (T / Nt) / (L / Nx) ** 2
    # <=> Nt = nu * T / CFL / (L / Nx) ** 2
    Nt = int(nu * T / CFL / (L / Nx) ** 2)
    u, x, t, _ = scheme_explicit(u0, Nx, Nt, L, T, nu)
    # Maximum Principle
    assert np.all(np.max(np.abs(u[:, 1:]), axis=0) <= np.max(np.abs(u[:, 0])))
    # solution should be decreasing
    assert np.all(np.linalg.norm(u[:, 1:], axis=0) - np.linalg.norm(u[:, :-1], axis=0) < 0)


@pytest.mark.parametrize("u0", INITIAL_FUNCTIONS)
@pytest.mark.parametrize("scheme", [scheme_implicit, scheme_crank_nicolson])
def test_maximum_principle_implicit_cn(u0, scheme):
    L = 10
    T = 4
    nu = 3.2
    Nx = 100
    # implicit and CN should be unconditionally stable (even for CFL = 5)
    CFL = 5
    # CFL = nu * (T / Nt) / (L / Nx) ** 2
    # <=> Nt = nu * T / CFL / (L / Nx) ** 2
    Nt = int(nu * T / CFL / (L / Nx) ** 2)

    u, x, t, _ = scheme(u0, Nx, Nt, L, T, nu)
    # Maximum Principle
    assert np.all(np.max(np.abs(u[:, 1:]), axis=0) <= np.max(np.abs(u[:, 0])))
    # solution should be decreasing
    assert np.all(np.linalg.norm(u[:, 1:], axis=0) - np.linalg.norm(u[:, :-1], axis=0) < 0)
