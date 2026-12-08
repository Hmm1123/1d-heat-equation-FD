#  Copyright (c) 2026. Konstantin Klar
#  All rights reserved.
from typing import  Literal

from heat1d import scheme_crank_nicolson, scheme_implicit, scheme_explicit
from heat1d.initial_functions import initial_function

type SchemeTaskArgs = tuple[
    Literal[scheme_explicit, scheme_implicit, scheme_crank_nicolson], initial_function, int, int, float, float, float]


def run_scheme(args: SchemeTaskArgs):
    scheme, u0, Nx, Nt, L, T, v = args
    u, x, t, CFL = scheme(u0, Nx, Nt, L, T, v)
    return u, x, t, Nt, scheme
