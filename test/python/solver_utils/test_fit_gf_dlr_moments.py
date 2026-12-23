# fit_gf_dlr_moments truncated at the noise measured between ranks: a known G(tau) of six poles plus noise that is
# white and correlated between bins. One process: 32 pretend ranks through a stand-in communicator (the fit beats the
# whole basis; on a single rank it is the whole basis). Several processes: the real collective, every rank the same fit.
import numpy as np
import triqs.utility.mpi as mpi
import triqs.solver_utils.gf_utils as gu
from triqs.gfs import Gf, BlockGf, MeshDLR, MeshDLRImFreq, MeshImTime, make_gf_imtime

beta, n_tau = 40., 4001
mesh = MeshDLRImFreq(beta, 'Fermion', 10., 1e-10)
tau = np.array([float(t) for t in MeshImTime(beta, 'Fermion', n_tau)])


def g_poles(e):
    return -np.exp(-np.outer(tau, e) + np.where(e > 0, 0, beta * e)[None]) / (1 + np.exp(-beta * np.abs(e)))[None]


G = g_poles(np.array([-3., -0.7, -0.15, 0.2, 1.1, 4.])) @ np.array([.15, .2, .15, .15, .2, .15])
amp = 3e-3  # noise of the mean


def sample(rng, R):
    """One rank's estimate: G plus white and correlated noise, sqrt(R) amp each, so that the mean of R has amp."""
    return G + np.sqrt(R) * amp * (rng.normal(size=n_tau) + 0.1 * g_poles(rng.uniform(-8, 8, 40)) @ rng.normal(size=40))


def block(x):  # x(tau), or a matrix x_ab(tau)
    x = x.reshape(n_tau, *(x.shape[1:] or (1, 1)))
    g = BlockGf(name_list=['a'], block_list=[Gf(mesh=MeshImTime(beta, 'Fermion', n_tau), target_shape=x.shape[1:])])
    g['a'].data[:] = x
    return g


def fit(mean, jack):
    """g(tau) and sum |c| / 2 max |g|, of the element 0, 0"""
    g = block(mean)
    c = gu.fit_gf_dlr_moments(g, mesh, {'a': [np.eye(g['a'].target_shape[0])]}, block(jack))['a']
    return make_gf_imtime(c, n_tau).data[:, 0, 0].real, np.abs(c.data[:, 0, 0]).sum() / (2 * np.abs(mean).max())


def fit_ranks(samples):
    """The fit of the mean of samples (R pretend ranks), their jackknife samples through a stand-in communicator."""
    R = len(samples)
    mean = samples.mean(0)
    jack = (R * mean[None] - samples) / (R - 1)

    class Gather:  # what mpi.world.allgather returns on R ranks: each rank's projections of its own jackknife sample
        def allgather(self, x):
            return self.parts
    real_size, real_world = gu.mpi.size, gu.mpi.world
    gather = Gather()
    gather.parts = []

    class Collect:
        def allgather(self, x):
            gather.parts.append(x)
            return [x, x]
    try:
        gu.mpi.size = R
        gu.mpi.world = Collect()
        for j in jack:
            fit(mean, j)
        gu.mpi.world = gather
        return fit(mean, jack[0])
    finally:
        gu.mpi.size, gu.mpi.world = real_size, real_world


if mpi.size == 1:
    R, rng = 32, np.random.default_rng(1)
    samples = np.array([sample(rng, R) for _ in range(R)])
    g_jack, cancel = fit_ranks(samples)
    g_whole, cancel_whole = fit(samples.mean(0), samples[0])  # one rank: the whole basis
    err, err_whole = np.sqrt(np.mean((g_jack - G)**2)), np.sqrt(np.mean((g_whole - G)**2))
    print(f"rms error {err:.2e} (whole basis {err_whole:.2e}), sum |c| / 2 max |g| {cancel:.2f} ({cancel_whole:.1e})")
    assert err < 0.8 * err_whole, (err, err_whole)
    assert cancel < 3 and cancel_whole > 1e3, (cancel, cancel_whole)
    assert np.abs(g_jack - G).max() < 5 * amp, np.abs(g_jack - G).max()

    # QMC noise is correlated between bins: 3-20 times the white noise along every direction of the fit, also those of
    # tiny singular value, which no physical g reaches. Without the bound on the drop cost a fluctuation there was kept
    # (seed 1: rank 31, sum |c| / 2 max |g| 5e3; CTHYB at beta 500: up to 2e8). Seed 5 cancels to 8 at rank 22 with
    # either rule, its g within 2e-4.
    dlr = MeshDLR(mesh)
    unit = Gf(mesh=dlr, target_shape=[len(dlr)])
    unit.data[:] = np.eye(len(dlr))
    K = make_gf_imtime(unit, n_tau).data.real
    Nm = np.linalg.svd(-(K[:1] + K[-1:]))[2][1:].T
    U_fit = np.linalg.svd(K[1:-1] @ Nm, full_matrices=False)[0]

    def correlated(rng, sig):
        x = rng.normal(size=n_tau)
        x[1:-1] += U_fit @ (sig * rng.normal(size=len(sig)))
        return np.sqrt(R) * 1e-4 * x

    worst = 0.0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        sig = 10 ** rng.normal(0.7, 0.3, U_fit.shape[1])
        worst = max(worst, fit_ranks(np.array([G + correlated(rng, sig) for _ in range(R)]))[1])
    print(f"correlated noise: largest sum |c| / 2 max |g| over 6 seeds {worst:.2f}")
    assert worst < 10, worst

    # a Nambu G whose anomalous part has decayed to 1e-9: its own noise, far below its bound sqrt(B_00 B_11), must not
    # set the rank of the normal part
    F = g_poles(np.array([.2, .7])) @ np.array([.6, .4]) - g_poles(np.array([-.2, -.7])) @ np.array([.6, .4])
    worst = 0.0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        sig = 10 ** rng.normal(0.7, 0.3, U_fit.shape[1])
        samples = np.zeros((R, n_tau, 2, 2))
        for x in samples:
            x[:, 0, 0], x[:, 1, 1] = G + correlated(rng, sig), G + correlated(rng, sig)
            x[:, 0, 1] = x[:, 1, 0] = 1e-9 * (F + correlated(rng, sig))
        worst = max(worst, fit_ranks(samples)[1])
    print(f"decayed anomalous part: largest sum |c| / 2 max |g| over 6 seeds {worst:.2f}")
    assert worst < 10, worst
else:
    R, rng = mpi.size, np.random.default_rng(100 + mpi.rank)
    mine = sample(rng, R)
    mean = mpi.all_reduce(mine) / R
    g_fit, cancel = fit(mean, (R * mean - mine) / (R - 1))
    assert all(np.array_equal(g_fit, x) for x in mpi.world.allgather(g_fit)), "ranks disagree"
    assert np.abs(g_fit - G).max() < 5 * amp, np.abs(g_fit - G).max()
