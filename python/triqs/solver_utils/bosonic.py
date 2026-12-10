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

"""
The charge channel of an impurity with a retarded density-density interaction, shared by the solve_generic
functions: the interaction U'(i nu) between the orbital charges N_a = n_a,up + n_a,dn, their connected correlator
chi, and the polarization Pi = chi [U' chi - 1]^-1, at the nodes of D0's DLR mesh.
"""

import numpy as np

from triqs.gfs import Gf
from triqs.operators import n
from triqs.operators.util.extractors import extract_U_dict2


def orbitals(gf_struct):
    """((up block, index), (down block, index)) of each orbital: the up blocks in order give the orbitals, the down
    blocks the same ones (``up`` / ``down``, or ModEST's ``up_0``, ``up_1``, ... / ``down_0``, ...)."""
    up = [(bl, i) for bl, size in gf_struct if bl.startswith("up") for i in range(size)]
    dn = [(bl, i) for bl, size in gf_struct if not bl.startswith("up") for i in range(size)]
    if len(up) != len(dn):
        raise ValueError(f"orbitals: {len(up)} up and {len(dn)} down operators in gf_struct {gf_struct}")
    return list(zip(up, dn))


def charges(gf_struct):
    """The orbital charges N_a = n_a,up + n_a,dn, in the order of ``orbitals``."""
    return [n(*up) + n(*dn) for up, dn in orbitals(gf_struct)]


def static_density_interaction(h_int, gf_struct):
    """U'_ab of h_int: the coefficient of n_a,up n_b,dn, as an (n_orb, n_orb) array."""
    U = extract_U_dict2(h_int, ignore_irrelevant=True)
    orb = orbitals(gf_struct)
    return np.array([[U.get((up, dn), 0.0) for _, dn in orb] for up, _ in orb]).real


def density_interaction(h_int, D0_iw, gf_struct):
    r"""
    The interaction between the orbital charges, :math:`U'_{ab}(i\nu) = U'_{ab} + D0^{\uparrow\downarrow}_{ab}(i\nu)`:
    the coefficient of :math:`n_{a\uparrow} n_{b\downarrow}` in h_int plus the opposite-spin block of D0, on D0's mesh.
    """
    orb = orbitals(gf_struct)
    up0, dn0 = orb[0]
    U = Gf(mesh=D0_iw[up0[0], dn0[0]].mesh, target_shape=(len(orb), len(orb)))
    U.data[:] = static_density_interaction(h_int, gf_struct)
    for a, (up, _) in enumerate(orb):
        for b, (_, dn) in enumerate(orb):
            U.data[:, a, b] += D0_iw[up[0], dn[0]].data[:, up[1], dn[1]].real
    return U


def charge_susceptibility(nn):
    r"""The connected correlator :math:`\chi_{ab}(i\nu) = M_{ab}(i\nu) - M_{a1}(i\nu) M_{1b}(0) / M_{11}(0)`, real
    and symmetrized, of nn = M, the measured correlator of the charges (``charges``) and, last, the identity (Gf of
    target (n_orb + 1, n_orb + 1) on a bosonic mesh): :math:`\langle N_a N_b\rangle(i\nu) - \beta \langle N_a\rangle
    \langle N_b\rangle \delta_{\nu 0}` with the means taken from the samples of the pairs, where the noise of the
    beta <N_a><N_b> that cancels at nu = 0 cancels with it."""
    M = nn.data.real
    w0 = [w.index for w in nn.mesh].index(0)
    c = M[:, :-1, :-1] - M[:, :-1, -1:] * M[w0, -1, :-1] / M[w0, -1, -1]
    chi = Gf(mesh=nn.mesh, target_shape=c.shape[1:])
    chi.data[:] = 0.5 * (c + c.transpose(0, 2, 1))
    return chi


def polarization(chi, U):
    r"""
    :math:`\Pi(i\nu) = \chi(i\nu)\,[U'(i\nu)\chi(i\nu) - 1]^{-1}` at each node, the irreducible polarization of the
    connected charge correlator chi (``charge_susceptibility``) screened by U' (``density_interaction``), both of target
    (n_orb, n_orb) on one mesh. Raises where U' chi - 1 is singular: the Dyson equation of Pi has a pole there.
    """
    X = U.data @ chi.data - np.eye(chi.target_shape[0])
    Pi = chi.copy()
    Pi.data[:] = np.linalg.solve(X.transpose(0, 2, 1), chi.data.transpose(0, 2, 1)).transpose(0, 2, 1).real
    return Pi
