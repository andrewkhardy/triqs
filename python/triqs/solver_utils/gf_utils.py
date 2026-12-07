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

import numpy as np

import triqs.utility.mpi as mpi

from triqs.gfs import (
    Gf, BlockGf, Block2Gf, MeshImFreq, MeshImTime, MeshDLRImFreq, MeshDLRImTime, MeshDLR,
    make_gf_dlr, make_gf_imfreq, make_gf_imtime, fit_gf_dlr,
)
from triqs.gfs import make_gf_dlr_imfreq as _dlr_imfreq


def make_gf_dlr_imfreq(g_iw, w_max=None, eps=1e-10, w_max_init=1.0, w_max_max=200.0):
    """Sample a Green's function from MeshImFreq onto a MeshDLRImFreq.

    Parameters
    ----------
    g_iw : Gf or BlockGf
        Input Green's function on MeshImFreq.
    w_max : float, optional
        DLR frequency cutoff. If provided, used directly: g_iw is sampled at its nodes without a check, as a measured
        (noisy) result is resampled. A solver input goes through dlr_inputs, which checks.
        If None, automatically determined by increasing w_max until the
        DLR round-trip reproduces the input within eps.
    eps : float, optional
        DLR precision parameter. Default: 1e-10.
    w_max_init : float, optional
        Starting w_max for automatic search. Only used when w_max is None. Default: 1.0.
    w_max_max : float, optional
        Upper bound for automatic w_max search. Only used when w_max is None. Default: 200.0.

    Returns
    -------
    g_dlr_iw : Gf or BlockGf
        Green's function on MeshDLRImFreq. The w_max used is available
        as ``g_dlr_iw.mesh.w_max``.
    """
    if isinstance(g_iw, BlockGf):
        return _make_blockgf_dlr_imfreq(g_iw, w_max, eps, w_max_init, w_max_max)
    elif isinstance(g_iw, Gf):
        return _make_gf_dlr_imfreq(g_iw, w_max, eps, w_max_init, w_max_max)
    else:
        raise TypeError(f"Expected Gf or BlockGf, got {type(g_iw)}")


def _sample_on_dlr_mesh(g_iw, dlr_mesh):
    """Sample a single Gf onto a DLR ImFreq mesh."""
    g_dlr_iw = Gf(mesh=dlr_mesh, target_shape=g_iw.target_shape)
    for w in dlr_mesh:
        g_dlr_iw[w] = g_iw(w)
    return g_dlr_iw


def _round_trip_error(g_iw, dlr_mesh):
    """Compute the max error of a DLR round-trip on a single Gf."""
    g_dlr_iw = _sample_on_dlr_mesh(g_iw, dlr_mesh)
    g_dlr = make_gf_dlr(g_dlr_iw)
    n_iw = g_iw.mesh.n_iw  # len // 2 is one short for a bosonic mesh (2 n_iw - 1 points)
    g_rec = make_gf_imfreq(g_dlr, n_iw)
    return np.max(np.abs(g_rec.data - g_iw.data))


def _check_round_trip(g_iw, dlr_mesh):
    """Raise unless the DLR built from g_iw at the nodes of dlr_mesh gives back g_iw on its whole mesh to dlr_mesh.eps."""
    _validate_dlr_mesh(g_iw.mesh, dlr_mesh)
    if isinstance(g_iw, BlockGf):
        err = max(_round_trip_error(g_bl, dlr_mesh) for _, g_bl in g_iw)
    else:
        err = _round_trip_error(g_iw, dlr_mesh)
    if not err < dlr_mesh.eps:
        raise ValueError(
            f"dlr_inputs: the DLR grid of w_max = {dlr_mesh.w_max} misses g_iw by {err:.2e} > eps = "
            f"{dlr_mesh.eps}: g_iw is not representable there. Raise w_max (and n_iw), or pass w_max=None to search; "
            f"a function without a finite spectral width (e.g. a flat band without edges) has no DLR grid at all."
        )


def _find_w_max(g_iw, eps, w_max_init, w_max_max):
    """Find the smallest w_max such that DLR round-trip error < eps."""
    mesh = g_iw.mesh
    beta = mesh.beta
    statistic = str(mesh.statistic)

    w_max = w_max_init
    max_err = float('inf')
    while w_max <= w_max_max:
        dlr_mesh = MeshDLRImFreq(beta, statistic, w_max, eps, True)

        if isinstance(g_iw, BlockGf):
            max_err = max(_round_trip_error(g_bl, dlr_mesh) for _, g_bl in g_iw)
        else:
            max_err = _round_trip_error(g_iw, dlr_mesh)

        if max_err < eps:
            return w_max, dlr_mesh

        w_max *= 1.5

    raise RuntimeError(
        f"make_gf_dlr_imfreq: could not find suitable w_max <= {w_max_max} "
        f"for eps={eps} (last error: {max_err:.2e})"
    )


def _validate_dlr_mesh(g_iw_mesh, dlr_mesh):
    """Check that all DLR mesh indices fit within the ImFreq mesh."""
    dlr_idx = np.array([iw.index for iw in dlr_mesh])
    max_dlr_idx = max(abs(dlr_idx[0]), abs(dlr_idx[-1]))
    n_iw = g_iw_mesh.n_iw
    if max_dlr_idx > n_iw:
        raise ValueError(
            f"make_gf_dlr_imfreq: g_iw.mesh.n_iw = {n_iw} < "
            f"maximum DLR ImFreq index ({max_dlr_idx}). "
            f"Increase n_iw or reduce w_max."
        )


def _make_gf_dlr_imfreq(g_iw, w_max, eps, w_max_init, w_max_max):
    """Implementation for a single Gf."""
    assert isinstance(g_iw.mesh, MeshImFreq), \
        "make_gf_dlr_imfreq: input must be on MeshImFreq."

    if w_max is None:
        w_max, dlr_mesh = _find_w_max(g_iw, eps, w_max_init, w_max_max)
    else:
        dlr_mesh = MeshDLRImFreq(g_iw.mesh.beta, str(g_iw.mesh.statistic), w_max, eps, True)

    _validate_dlr_mesh(g_iw.mesh, dlr_mesh)
    return _sample_on_dlr_mesh(g_iw, dlr_mesh)


def _make_blockgf_dlr_imfreq(g_iw, w_max, eps, w_max_init, w_max_max):
    """Implementation for a BlockGf."""
    mesh = g_iw.mesh
    assert isinstance(mesh, MeshImFreq), \
        "make_gf_dlr_imfreq: input must be on MeshImFreq."

    if w_max is None:
        w_max, dlr_mesh = _find_w_max(g_iw, eps, w_max_init, w_max_max)
    else:
        dlr_mesh = MeshDLRImFreq(mesh.beta, str(mesh.statistic), w_max, eps, True)

    _validate_dlr_mesh(mesh, dlr_mesh)

    names, blocks = [], []
    for bl, g_bl in g_iw:
        names.append(bl)
        blocks.append(_sample_on_dlr_mesh(g_bl, dlr_mesh))
    return BlockGf(name_list=names, block_list=blocks)


def _from_tau(g, w_max, eps, w_max_init=1.0, w_max_max=200.0):
    """A Gf or BlockGf on MeshImTime on MeshDLRImFreq: its DLR fit, raising unless it gives the tau values back to eps
    (w_max None: the smallest of make_gf_dlr_imfreq's search sequence that does, one for every block)."""
    blocks = [b for _, b in g] if isinstance(g, BlockGf) else [g]
    w, err = w_max or w_max_init, float('inf')
    while w <= (w_max or w_max_max):
        fits = [fit_gf_dlr(b, w, eps) for b in blocks]
        err = max(np.max(np.abs(make_gf_imtime(f, len(b.mesh)).data - b.data)) for f, b in zip(fits, blocks))
        if err < eps:
            fits = [_dlr_imfreq(f) for f in fits]
            return BlockGf(name_list=list(g.indices), block_list=fits) if isinstance(g, BlockGf) else fits[0]
        w *= 1.5
    raise ValueError(f"dlr_inputs: no DLR of w_max <= {w_max or w_max_max} gives g(tau) back to eps = {eps} "
                     f"(last error {err:.2e})")


def dlr_inputs(Delta_iw, D0_iw=None, w_max=None, eps=1e-10):
    """Delta(iw) and the bosonic D0(iw) on MeshDLRImFreq: the one form the solve_generic functions hand a solver.

    Every impurity solver then sees the same hybridization: CT-HYB and CT-SEG sample Delta(tau) from this DLR, CT-INT
    builds G0 on its mesh. An input on MeshDLRImFreq is returned as it is, one on MeshDLR or MeshDLRImTime evaluated
    at its nodes; one on MeshImFreq or MeshImTime goes through a DLR of w_max, raising when it does not give the input
    back to eps (w_max=None: the smallest w_max that does, raising when none up to the search's bound does).

    Parameters
    ----------
    Delta_iw : BlockGf
        On MeshImFreq, MeshImTime or a DLR mesh.
    D0_iw : Block2Gf, optional
        Bosonic, on the same kinds of mesh; each block converted on its own.
    w_max, eps : float
        DLR cutoff and precision for the inputs on MeshImFreq or MeshImTime (w_max=None: the smallest that reproduces
        each).

    Returns
    -------
    (BlockGf, Block2Gf or None)
    """
    def to_dlr(g):
        if isinstance(g, BlockGf) and isinstance(g.mesh, (MeshDLRImTime, MeshDLR)):
            return BlockGf(name_list=list(g.indices), block_list=[to_dlr(b) for _, b in g])
        if isinstance(g.mesh, MeshDLRImFreq):
            return g
        if isinstance(g.mesh, MeshDLRImTime):
            return _dlr_imfreq(make_gf_dlr(g))
        if isinstance(g.mesh, MeshDLR):
            return _dlr_imfreq(g)
        if isinstance(g.mesh, MeshImTime):
            return _from_tau(g, w_max, eps)
        if isinstance(g.mesh, MeshImFreq):
            if w_max is not None:
                _check_round_trip(g, MeshDLRImFreq(g.mesh.beta, str(g.mesh.statistic), w_max, eps, True))
            return make_gf_dlr_imfreq(g, w_max=w_max, eps=eps)
        raise NotImplementedError(f"dlr_inputs: unsupported mesh type {type(g.mesh)}")

    if D0_iw is None:
        return to_dlr(Delta_iw), None
    D0 = {(b1, b2): to_dlr(d0) for (b1, b2), d0 in D0_iw}
    return to_dlr(Delta_iw), Block2Gf(list(D0_iw.indices1), list(D0_iw.indices2), lambda b1, b2: D0[b1, b2])


def fit_gf_dlr_moments(g_tau, mesh, moments, eps):
    """The least-squares fit of a measured BlockGf g_tau (MeshImTime) onto the DLR of (mesh.w_max, eps), holding its
    known high-frequency moments: moments[bl] = [M1] (the 1/iw moment) or [M1, M2] (and the 1/iw^2 one), as many in
    every block; None: a free fit. A free fit misses the moments through the noisy ends of g(tau), and a self-energy
    F G^-1 or G0^-1 - G^-1 at the high nodes inherits that error times w. eps is the accuracy the data supports, about
    its noise: a finer basis fits the noise into cancelling coefficients (eps 1e-9 on CT-SEG's G(tau): sum |c| 2e5,
    G0 m0 off by 7e-6, TBG 2528601). Returns the BlockGf of DLR coefficients on mesh (MeshDLR), from the fit evaluated
    at mesh's nodes, which gives it back to mesh.eps. Reports how eps suits the data: the noise of g(tau) (the residual
    of a fit on mesh's own basis), the residual the fit gives up per pole it drops over the noise squared (an F
    statistic, ~1 when they carry noise only; >> 1: eps too coarse, signal missed) and sum |c| / 2 max |g(tau)| of the
    diagonal (<= 1 for a sum of positive poles; >> 1: eps too fine, noise fitted)."""
    def kernel(dlr):  # column l: g(tau) of the DLR coefficient l alone
        unit = Gf(mesh=dlr, target_shape=[len(dlr)])
        unit.data[:] = np.eye(len(dlr))
        return make_gf_imtime(unit, n_tau).data.real

    dlr = MeshDLR(MeshDLRImFreq(mesh.beta, str(mesh.statistic), mesh.w_max, eps, True))
    r = len(dlr)
    n_tau = len(next(iter(g_tau))[1].mesh)
    K, K_mesh = kernel(dlr), kernel(MeshDLR(mesh))
    K_mesh_pinv = np.linalg.pinv(K_mesh, rcond=mesh.eps)
    n_mom = 0 if moments is None else len(next(iter(moments.values())))
    # -(g(0) + g(beta)) is the 1/iw moment, g'(0) + g'(beta) the 1/iw^2 one; g' = -w g for the coefficient at w
    M1 = -(K[0] + K[-1])
    A = np.array([M1, np.real(dlr.values()) / mesh.beta * M1])[:n_mom]
    # c = c_p + N z with A c_p = moments and A N = 0, z by least squares
    N = np.linalg.svd(A)[2][n_mom:].T if n_mom else np.eye(r)
    KN_pinv = np.linalg.pinv(K @ N, rcond=eps)

    gf_struct = [(bl, g.target_shape[0]) for bl, g in g_tau]
    g_dlr, g_iw = BlockGf(mesh=dlr, gf_struct=gf_struct), BlockGf(mesh=mesh, gf_struct=gf_struct)
    noise, f_stat, cancel, g_max = [], [], [], 0.0
    for bl, g in g_tau:
        G = g.data.reshape(n_tau, -1)
        c_p = (np.linalg.lstsq(A, np.reshape(moments[bl], (n_mom, -1)), rcond=None)[0] if n_mom
               else np.zeros((r, G.shape[1])))
        c = c_p + N @ (KN_pinv @ (G - K @ c_p))  # N last: A c = moments exactly
        g_dlr[bl].data[:] = c.reshape(g_dlr[bl].data.shape)
        for w in mesh:
            g_iw[bl][w] = g_dlr[bl](w.value)
        n = g.target_shape[0]
        diag = np.arange(n) * (n + 1)
        ssr_mesh = np.sum(np.abs(G - K_mesh @ (K_mesh_pinv @ G))**2, axis=0)
        sigma2 = ssr_mesh / (n_tau - len(K_mesh_pinv))
        noise.append(np.sqrt(sigma2.max()))
        if len(K_mesh_pinv) > r:
            f_stat.append(np.max((np.sum(np.abs(G - K @ c)**2, axis=0) - ssr_mesh) / (len(K_mesh_pinv) - r) / sigma2))
        cancel.append(np.max(np.abs(c[:, diag]).sum(0) / (2 * np.abs(G[:, diag]).max(0))))
        g_max = max(g_max, np.abs(G).max())
    mpi.report(f"fit_gf_dlr_moments: eps {eps:.0e} ({r} of {len(K_mesh_pinv)} poles): noise of g(tau) {max(noise):.1e} "
               f"({max(noise) / g_max:.1e} of max |g|); residual per dropped pole / noise^2 "
               f"{max(f_stat) if f_stat else float('nan'):.2f} (~1; >> 1: eps too coarse); "
               f"sum |c| / 2 max |g| {max(cancel):.2f} (<= 1 for positive poles; >> 1: eps too fine)")
    return make_gf_dlr(g_iw)
