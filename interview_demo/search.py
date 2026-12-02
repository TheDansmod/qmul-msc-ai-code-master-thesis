"""
Thin wrappers around the thesis code for the live demo.

`cmaes_admg_search_live` is a copy of the restart loop in `cma_es/cma_es.py::cmaes_admg_search`
with ONE addition: a callback after every CMA-ES generation (used to draw the live BIC curve).
It reuses the thesis objective function, Vec2ADMG mappings and RICF-based BIC unchanged.

`cmaes_dag_search` is the "what if we assume there are no hidden confounders" baseline: the
same CMA-ES + Vec2DAG (`relcadilac.utils.vec2dag`) search, scored with an ordinary DAG BIC.
"""
import functools
import time
from concurrent.futures import ProcessPoolExecutor

import cma
import numpy as np

import relcadilac.utils as utils
from cma_es.cma_es import objective_fn_order_edge_stability
from relcadilac.optim_linear_gaussian_sem import LinearGaussianSEM


def default_popsize(d, popsize_ratio=4):
    # same rule as cma_es/experiments.py
    return int((4 + 3 * np.log(d * d)) * popsize_ratio)


def cmaes_admg_search_live(data, data_cov, admg_model="bow-free", max_fevals=12_000, popsize=None,
                           num_parallel_workers=4, gamma=None, delta=1.0, seed=0,
                           on_generation=None, stop_bic=None):
    """
    on_generation(info: dict) is called after each generation with keys
        fevals, elapsed, restart, gen_best_bic, best_bic_so_far
    stop_bic: optional demo-only early stop once the best BIC <= stop_bic (e.g. the ground truth BIC).
    Returns (pred_D, pred_B, pred_bic, history)
    """
    n, d = data.shape
    popsize = popsize or default_popsize(d)
    gamma = gamma if gamma is not None else 0.2 * np.log(n) / (d * delta)  # as in experiments.py
    tril_ind = np.tril_indices(d, -1)
    vec2admg = utils.vec_2_bow_free_admg if admg_model == "bow-free" else utils.vec_2_ancestral_admg
    fit_func = functools.partial(objective_fn_order_edge_stability, d=d, tril_ind=tril_ind, data=data,
                                 data_cov=data_cov, vec2admg=vec2admg, gamma=gamma, delta=delta)
    rng = np.random.default_rng(seed)
    bic_cache = {}

    def bic_of(z):
        Dz, Bz = vec2admg(z, d, tril_ind, None)
        key = (Dz.tobytes(), Bz.tobytes())
        if key not in bic_cache:
            bic_cache[key] = utils.get_bic(Dz, Bz, data, data_cov)
        return bic_cache[key]

    history = []
    best_bic, best_x = np.inf, None
    used, restart, t0 = 0, 0, time.perf_counter()
    stop_all = False
    with ProcessPoolExecutor(max_workers=num_parallel_workers) as ex:
        while used < max_fevals and not stop_all:
            rem = max_fevals - used
            if rem < popsize * 2:
                break
            x0, sigma0 = rng.standard_normal(d * d), 1.0 + restart * 0.2
            opts = cma.CMAOptions()
            opts.set("maxfevals", rem)
            opts.set("verbose", -9)
            opts.set("verb_log", 0)
            opts.set("CMA_diagonal", True)
            opts.set("popsize", popsize)
            opts.set("seed", int(rng.integers(1, 2**31 - 1)))
            es = cma.CMAEvolutionStrategy(x0, sigma0, inopts=opts)
            while not es.stop():
                X = es.ask()
                F = list(ex.map(fit_func, X))
                es.tell(X, F)
                gen_best_x = X[int(np.argmin(F))]
                gen_bic = bic_of(gen_best_x)  # plot the pure BIC (objective = BIC - stability bonus)
                if gen_bic < best_bic:
                    best_bic, best_x = gen_bic, np.array(gen_best_x)
                info = dict(fevals=used + es.countevals, elapsed=time.perf_counter() - t0, restart=restart,
                            gen_best_bic=gen_bic, best_bic_so_far=best_bic)
                history.append(info)
                if on_generation is not None:
                    on_generation(info)
                if stop_bic is not None and best_bic <= stop_bic + 1e-3:
                    stop_all = True
                    break
            used += es.countevals
            restart += 1
    pred_D, pred_B = vec2admg(best_x, d, tril_ind, None)
    return pred_D.astype(int), pred_B.astype(int), best_bic, history


# ---------------------------------------------------------------- DAG baseline (causal sufficiency)
def _dag_bic_from_cov(D, S, n):
    """Gaussian DAG BIC, same formula as relcadilac.utils.get_dag_bic but computed from the MLE covariance."""
    d = D.shape[0]
    ll = 0.0
    k = 0
    for i in range(d):
        pa = np.flatnonzero(D[i])
        v = S[i, i]
        if len(pa):
            v = S[i, i] - S[i, pa] @ np.linalg.solve(S[np.ix_(pa, pa)], S[pa, i])
        v = max(v, 1e-16)
        ll += -(n / 2) * (np.log(v) + 1 + np.log(2 * np.pi))
        k += len(pa) + 1
    return k * np.log(n) - 2 * ll


def _dag_obj(z, d, tril_ind, S, n):
    return _dag_bic_from_cov(utils.vec2dag(z, d, tril_ind), S, n)


def cmaes_dag_search(data, max_fevals=6_000, popsize=None, seed=0):
    n, d = data.shape
    S = data.T @ data / n
    tril_ind = np.tril_indices(d, -1)
    popsize = popsize or default_popsize(d)
    rng = np.random.default_rng(seed)
    best_f, best_x, used, restart = np.inf, None, 0, 0
    while used < max_fevals:
        rem = max_fevals - used
        if rem < popsize * 2:
            break
        opts = cma.CMAOptions()
        opts.set("maxfevals", rem)
        opts.set("verbose", -9)
        opts.set("verb_log", 0)
        opts.set("CMA_diagonal", True)
        opts.set("popsize", popsize)
        opts.set("seed", int(rng.integers(1, 2**31 - 1)))
        es = cma.CMAEvolutionStrategy(rng.standard_normal(d + d * (d - 1) // 2), 1.0 + restart * 0.2, inopts=opts)
        while not es.stop():
            X = es.ask()
            es.tell(X, [_dag_obj(x, d, tril_ind, S, n) for x in X])
        used += es.countevals
        if es.result.fbest < best_f:
            best_f, best_x = es.result.fbest, es.result.xbest
        restart += 1
    return utils.vec2dag(best_x, d, tril_ind).astype(int), best_f


# ---------------------------------------------------------------- effect estimation from a graph
def total_effects_matrix(D, B, X, S):
    """Fit the linear Gaussian SEM on the graph (thesis RICF). T[i, j] = total effect of do(j) on i."""
    m = LinearGaussianSEM(np.ascontiguousarray(D, dtype=float), np.ascontiguousarray(B, dtype=float), X, S)
    m.fit()
    return np.linalg.inv(np.eye(D.shape[0]) - m.B_)


def apply_exogenous_knowledge(D, B, exogenous_idx):
    """
    Background knowledge: set-points chosen by the driller have no causes inside the system and are
    not confounded with it.  Turn any 'x <-> e' or 'x -> e' touching a set-point e into 'e -> x'.
    Only meaningful when the change stays inside the PAG equivalence class (caller checks the BIC).
    """
    D, B = D.copy(), B.copy()
    for e in exogenous_idx:
        for v in range(D.shape[0]):
            if v == e:
                continue
            if B[e, v] or D[e, v]:
                B[e, v] = B[v, e] = 0
                D[e, v] = 0
                D[v, e] = 1
    return D, B


def kitchen_sink_regression(X, target_idx, exclude=()):
    cols = [j for j in range(X.shape[1]) if j != target_idx and j not in exclude]
    beta, *_ = np.linalg.lstsq(X[:, cols], X[:, target_idx], rcond=None)
    out = np.full(X.shape[1], np.nan)
    out[cols] = beta
    return out
