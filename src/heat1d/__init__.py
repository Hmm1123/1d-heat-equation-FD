#  Copyright (c) 2026. Konstantin Klar
#  All rights reserved.


from .initial_functions import (
    gaussian_initial_function,
    sin_initial_function,
    step_initial_function,
)


from .crank_nicolson import scheme_crank_nicolson
from .explicit_scheme import scheme_explicit
from .implicit_scheme import scheme_implicit