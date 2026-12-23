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
    Gf, BlockGf, Block2Gf, MeshImFreq, MeshDLRImFreq, MeshDLR,
    make_gf_dlr, make_gf_imfreq, make_gf_imtime,
)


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


def dlr_inputs(Delta_iw, D0_iw=None, w_max=None, eps=1e-10):
    """Delta(iw) and the bosonic D0(iw) on MeshDLRImFreq: the one form the solve_generic functions hand a solver.

    Every impurity solver then sees the same hybridization: CT-HYB and CT-SEG sample Delta(tau) from this DLR, CT-INT
    builds G0 on its mesh. An input already on a DLR mesh is returned as it is; one on MeshImFreq goes through
    a DLR of w_max, raising when it does not give the input back to eps (w_max=None: make_gf_dlr_imfreq's search,
    which raises when no w_max up to its bound does).

    Parameters
    ----------
    Delta_iw : BlockGf
        On MeshImFreq or MeshDLRImFreq.
    D0_iw : Block2Gf, optional
        Bosonic, on MeshImFreq or MeshDLRImFreq; each block converted on its own.
    w_max, eps : float
        DLR cutoff and precision for the inputs on MeshImFreq (w_max=None: the smallest that reproduces each).

    Returns
    -------
    (BlockGf, Block2Gf or None)
    """
    def to_dlr(g):
        if isinstance(g.mesh, MeshDLRImFreq):
            return g
        if isinstance(g.mesh, MeshImFreq):
            if w_max is not None:
                _check_round_trip(g, MeshDLRImFreq(g.mesh.beta, str(g.mesh.statistic), w_max, eps, True))
            return make_gf_dlr_imfreq(g, w_max=w_max, eps=eps)
        raise NotImplementedError(f"dlr_inputs: unsupported mesh type {type(g.mesh)}")

    if D0_iw is None:
        return to_dlr(Delta_iw), None
    D0 = {(b1, b2): to_dlr(d0) for (b1, b2), d0 in D0_iw}
    return to_dlr(Delta_iw), Block2Gf(list(D0_iw.indices1), list(D0_iw.indices2), lambda b1, b2: D0[b1, b2])


def fit_gf_dlr_moments(g_tau, mesh, moments, jackknife):
    """The least-squares fit of a measured BlockGf g_tau (MeshImTime) onto the DLR basis of mesh, holding its known
    high-frequency moments: moments[bl] = [M1] (the 1/iw moment) or [M1, M2] (and the 1/iw^2 one), as many in every
    block; None: a free fit. A free fit misses the moments through the noisy ends of g(tau), and a self-energy F G^-1
    or G0^-1 - G^-1 at the high nodes inherits that error times w. Collective over mpi.world: jackknife is this rank's
    estimate of g_tau without its own measurements (the solver's G_tau_jack / F_tau_jack). The ranks sample
    independently, so the jackknife variance of the fit's singular directions is their measured noise, correlations
    between tau bins included. The fit keeps the leading k directions, k the smallest estimated error of g on the bins
    (unbiased risk: a kept direction costs its variance, a dropped one its squared coefficient less its variance, but at
    most (s_j B)^2, the most a g with sum |c| <= B puts on direction j of singular value s_j; B = 2.5 max |g(tau)| on
    the diagonal, as positive spectral weight gives sum |c| <= 2 max |g| and noise-free DLR fits of it reach 1.25 times
    that, and sqrt(B_ii B_jj) off it), summed over the measured elements: one k, so one linear map keeps the
    symmetries between them, and a small element (a decayed anomalous part) does not set the noise of the others. On one rank the noise is not measured and the whole basis is kept. An element
    the estimator never reaches (zero off-diagonal Delta) is its held moments alone. Derivation: quantum_espresso Materials/notes/dlr_fit.tex. Returns
    the BlockGf of DLR coefficients on MeshDLR(mesh). Reports the rank, the measured noise of the kept directions
    against the residual outside the basis (equal for noise uncorrelated between bins) and sum |c| / 2 max |g(tau)| of
    the diagonal (~1 for positive spectral weight; >> 1: noise in the coefficients)."""
    dlr = MeshDLR(mesh)
    r = len(dlr)
    n_tau = len(next(iter(g_tau))[1].mesh)
    unit = Gf(mesh=dlr, target_shape=[r])  # column l: g(tau) of the DLR coefficient l alone
    unit.data[:] = np.eye(r)
    K = make_gf_imtime(unit, n_tau).data.real
    n_mom = 0 if moments is None else len(next(iter(moments.values())))
    # -(g(0) + g(beta)) is the 1/iw moment, g'(0) + g'(beta) the 1/iw^2 one; g' = -w g for the coefficient at w
    M1 = -(K[0] + K[-1])
    # the end points of a binned g(tau) (cthyb, ctseg) average a half bin, off by g'(0) dtau / 4: left out of the fit
    K = K[1:-1]
    n = len(K)
    A = np.array([M1, np.real(dlr.values()) / mesh.beta * M1])[:n_mom]
    # c = c_p + N z with A c_p = moments and A N = 0, z on the singular directions of K N
    N = np.linalg.svd(A)[2][n_mom:].T if n_mom else np.eye(r)
    U, s, Vt = np.linalg.svd(K @ N, full_matrices=False)
    p = len(s)
    if n <= p:
        raise ValueError(f"fit_gf_dlr_moments: {n} bins for {p} DLR directions; raise n_tau")

    blocks, Y, Yj, C_p, measured, bound = [], [], [], [], [], []
    for bl, g in g_tau:
        G = g.data.reshape(n_tau, -1)
        c_p = (np.linalg.lstsq(A, np.reshape(moments[bl], (n_mom, -1)), rcond=None)[0] if n_mom
               else np.zeros((r, G.shape[1])))
        blocks.append((bl, g.target_shape[0], G.shape[1]))
        Y.append(G[1:-1] - K @ c_p)
        Yj.append(jackknife[bl].data.reshape(n_tau, -1)[1:-1] - K @ c_p)
        C_p.append(c_p)
        measured.append(np.any(G != 0, axis=0))
        d = 2.5 * np.abs(G[:, np.arange(g.target_shape[0]) * (g.target_shape[0] + 1)]).max(0)
        bound.append(np.sqrt(np.outer(d, d)).ravel())
    Y, measured, bound = np.concatenate(Y, axis=1), np.concatenate(measured), np.concatenate(bound)
    b = U.T @ Y
    white = np.sqrt((np.sum(np.abs(Y)**2, axis=0) - np.sum(np.abs(b)**2, axis=0))[measured].max(initial=0) / (n - p))
    if mpi.size > 1:
        bj = np.array(mpi.world.allgather(U.T @ np.concatenate(Yj, axis=1)))
        var = (mpi.size - 1) * np.mean(np.abs(bj - bj.mean(axis=0))**2, axis=0)
        # risk[k]: kept directions j < k cost var_j, dropped ones |b_j|^2 - var_j, but at most the (s_j B)^2 a physical
        # g puts there: noise correlated between bins otherwise passes for signal on directions of tiny s_j
        drop = np.minimum(np.abs(b)**2 - var, (s[:, None] * bound[None])**2)
        kept = np.concatenate([np.zeros((1, b.shape[1])), np.cumsum(var, axis=0)])
        dropped = np.concatenate([np.cumsum(drop[::-1], axis=0)[::-1], np.zeros((1, b.shape[1]))])
        k = int(np.argmin((kept + dropped)[:, measured].sum(axis=1)))
        noise = f"measured noise of the kept directions {np.sqrt(var[:k, measured].max(initial=0)):.1e}"
    else:
        k = p
        noise = "noise not measured on one rank: whole basis"
    b[:, ~measured] = 0
    Z = N @ (Vt[:k].T @ (b[:k] / s[:k, None]))

    g_dlr = BlockGf(mesh=dlr, gf_struct=[(bl, size) for bl, size, _ in blocks])
    cancel, g_max, col = [], 0.0, 0
    for (bl, size, w), c_p in zip(blocks, C_p):
        c = c_p + Z[:, col:col + w]
        g_dlr[bl].data[:] = c.reshape(g_dlr[bl].data.shape)
        diag = np.arange(size) * (size + 1)
        G = g_tau[bl].data.reshape(n_tau, -1)
        cancel.append(np.max(np.abs(c[:, diag]).sum(0) / (2 * np.abs(G[:, diag]).max(0))))
        g_max = max(g_max, np.abs(G).max())
        col += w
    mpi.report(f"fit_gf_dlr_moments: rank {k} of {p} on the mesh's {r} poles ({n_mom} moments held); {noise}, "
               f"residual outside the basis {white:.1e} per bin ({white / g_max:.1e} of max |g|); "
               f"sum |c| / 2 max |g| {max(cancel):.2f}")
    return g_dlr
