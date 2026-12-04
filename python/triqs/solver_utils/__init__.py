# Copyright (c) 2024-2026 Simons Foundation
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You may obtain a copy of the License at
#     https://www.gnu.org/licenses/gpl-3.0.txt
#
# Authors: Nils Wentzell

"""
Shared utilities for quantum impurity solvers.

Provides:
- SolverResults: Unified container for solver output
- tail_fit: High-frequency tail fitting for self-energy BlockGf
- make_gf_dlr_imfreq: Convert ImFreq Green's function to DLR ImFreq representation
- dlr_inputs: Delta(iw) and D0(iw) on MeshDLRImFreq, the one input form of the solve_generic functions
- fit_gf_dlr_moments: the DLR fit of a measured G(tau) or F(tau) with its known moments held
- charges, density_interaction, charge_susceptibility, polarization: the charge channel of a retarded
  density-density interaction
"""

from .results import SolverResults
from .tail_fit import tail_fit
from .gf_utils import make_gf_dlr_imfreq, dlr_inputs, fit_gf_dlr_moments
from .bosonic import (orbitals, charges, static_density_interaction, density_interaction, charge_susceptibility,
                      polarization)

__all__ = ['SolverResults', 'tail_fit', 'make_gf_dlr_imfreq', 'dlr_inputs', 'fit_gf_dlr_moments', 'orbitals', 'charges',
           'static_density_interaction', 'density_interaction', 'charge_susceptibility', 'polarization']
