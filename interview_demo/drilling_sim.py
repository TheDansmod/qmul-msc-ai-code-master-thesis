"""
Synthetic drilling simulator with a KNOWN causal graph and two hidden confounders.

Observed sensor / control channels (7):
    WOB     weight on bit            (set by the driller)
    RPM     rotary speed             (set by the driller)
    Lube    mud lubricant dosage     (set by the mud engineer)
    Torque  surface torque           (measured)
    ROP     rate of penetration      (measured, the KPI)
    Vib     downhole vibration       (measured)
    SPP     standpipe pressure       (measured; rises with cuttings load)

Hidden (never given to any algorithm):
    U_rock  formation drillability (soft rock -> bit bites deeper -> more torque AND faster ROP)
    U_wear  bit wear / dull state  (worn bit -> more torque AND more vibration)

Structural equations (linear Gaussian SCM, all noise independent):
    Torque = 1.0 WOB - 0.7 Lube + 1.3 U_rock + 0.7 U_wear + e
    ROP    = 0.6 WOB + 0.7 RPM  + 1.3 U_rock              + e
    Vib    = 0.8 RPM + 0.9 U_wear                         + e
    SPP    = 0.8 ROP                                      + e

Marginalising out the latents gives the ADMG
    WOB -> Torque, Lube -> Torque, WOB -> ROP, RPM -> ROP, RPM -> Vib, ROP -> SPP,
    Torque <-> ROP (U_rock),  Torque <-> Vib (U_wear)
which is both bow-free AND ancestral (no bidirected edge between ancestrally related nodes),
so it is inside the search space of both thesis graph classes.

Design notes (things to be able to defend in Q&A):
  * Lube is an instrument for Torque (affects Torque, not ROP) and RPM is one for Vib.  These
    create unshielded colliders, which is what makes Torque <-> ROP and Torque <-> Vib
    identifiable even at the PAG (Markov equivalence) level.
  * The confounding path signs are chosen so that no two causal paths cancel (a near-
    faithfulness violation otherwise makes a wrong graph almost BIC-equivalent).
  * The screenshot's original example (U -> WOB and WOB -> ROP, i.e. WOB <-> ROP plus WOB -> ROP)
    is a BOW: not identifiable in the linear Gaussian setting without an instrument, and outside
    both graph classes.  Here the latent only confounds pairs without a directed edge.
"""
import numpy as np

NAMES = ["WOB", "RPM", "Lube", "Torque", "ROP", "Vib", "SPP"]
IDX = {name: i for i, name in enumerate(NAMES)}
LATENTS = {"U_rock": ("Torque", "ROP"), "U_wear": ("Torque", "Vib")}

# (source, target, coefficient)
DIRECTED = [
    ("WOB", "Torque", 1.0),
    ("Lube", "Torque", -0.7),
    ("WOB", "ROP", 0.6),
    ("RPM", "ROP", 0.7),
    ("RPM", "Vib", 0.8),
    ("ROP", "SPP", 0.8),
]
# latent -> (child, coefficient)
LATENT_EFFECTS = {
    "U_rock": [("Torque", 1.3), ("ROP", 1.3)],
    "U_wear": [("Torque", 0.7), ("Vib", 0.9)],
}
NOISE_SD = {"WOB": 1.0, "RPM": 1.0, "Lube": 1.0, "Torque": 0.4, "ROP": 0.6, "Vib": 0.6, "SPP": 0.7}


def simulate(n=2000, seed=0):
    """Returns centred data matrix X (n x 7) in NAMES order, and its sample covariance."""
    rng = np.random.default_rng(seed)
    lat = {u: rng.normal(0.0, 1.0, n) for u in LATENT_EFFECTS}
    vals = {}
    for v in NAMES:  # NAMES is a valid topological order
        x = rng.normal(0.0, NOISE_SD[v], n)
        for s, t, c in DIRECTED:
            if t == v:
                x = x + c * vals[s]
        for u, effs in LATENT_EFFECTS.items():
            for t, c in effs:
                if t == v:
                    x = x + c * lat[u]
        vals[v] = x
    X = np.column_stack([vals[v] for v in NAMES])
    X = X - X.mean(axis=0)
    return X, np.cov(X.T)


def true_admg():
    """Adjacency matrices in the repo's convention: D[i, j] = 1 means j -> i; B symmetric."""
    d = len(NAMES)
    D, B = np.zeros((d, d)), np.zeros((d, d))
    for s, t, _ in DIRECTED:
        D[IDX[t], IDX[s]] = 1
    for a, b in LATENTS.values():
        B[IDX[a], IDX[b]] = B[IDX[b], IDX[a]] = 1
    return D, B


SETPOINTS = ["WOB", "RPM", "Lube"]  # chosen by the crew -> exogenous (used as background knowledge)


def true_total_effects():
    """Interventional total effects in the true SCM: T[i, j] = change in i per unit do(j)."""
    d = len(NAMES)
    Beta = np.zeros((d, d))
    for s, t, c in DIRECTED:
        Beta[IDX[t], IDX[s]] = c
    return np.linalg.inv(np.eye(d) - Beta)


def true_total_effects_on(target="ROP"):
    T = true_total_effects()
    return {v: T[IDX[target], IDX[v]] for v in NAMES if v != target}
