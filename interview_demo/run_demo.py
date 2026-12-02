"""
Live interview demo: causal discovery with hidden confounders on a synthetic drilling system.

Run from the repository root:
    python -m interview_demo.run_demo              # live CMA-ES search (default seed, ~20-40 s search)
    python -m interview_demo.run_demo --cached     # replay the saved run (no search; fallback)
    python -m interview_demo.run_demo --no-pause   # no "press Enter" between steps

Nothing outside interview_demo/ is written (figures + cache go to interview_demo/outputs/).
"""
import os
for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_k] = "1"  # see repo README point 16 - must be set before numpy is imported

import argparse
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import relcadilac.utils as utils
import relcadilac.metrics as metrics
from interview_demo import drilling_sim as ds
from interview_demo import search, viz

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "outputs"
CACHE = OUT / "cached_run.pkl"
EFFECT_VARS = ["WOB", "RPM", "Lube", "Torque", "Vib"]
ROP = ds.IDX["ROP"]
INTERACTIVE = matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo")


def banner(step, text):
    print("\n" + "=" * 78 + f"\n STEP {step}: {text}\n" + "=" * 78)


def pause(args, msg="Press Enter for the next step..."):
    if INTERACTIVE:
        plt.pause(0.3)
    if not args.no_pause:
        input(f"\n  >> {msg}")


def show(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    if INTERACTIVE:
        fig.show()
        plt.pause(0.3)


def pag_equiv_pairs(pag):
    """Unordered pairs whose PAG edge carries a circle mark -> orientation not decided by the data."""
    d = pag.shape[0]
    return frozenset(frozenset((ds.NAMES[i], ds.NAMES[j])) for i in range(d) for j in range(d) if pag[i, j] == 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true", help="replay the saved search instead of running it")
    ap.add_argument("--no-pause", action="store_true")
    ap.add_argument("--n", type=int, default=2000, help="number of samples (drilling time steps)")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--cma-seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=15_000, help="max BIC evaluations for CMA-ES")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--full-budget", action="store_true",
                    help="do NOT stop early when the ground-truth BIC is reached (default stops, to save time)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 100, "font.size": 10})
    if INTERACTIVE:
        plt.ion()

    X, S = ds.simulate(args.n, seed=args.data_seed)
    D, B = ds.true_admg()
    true_bic = utils.get_bic(D, B, X, S)  # also warms the numba JIT cache
    true_pag = utils.convert_admg_to_pag(D, B)

    # ------------------------------------------------------------------ STEP 1
#     banner(1, "Ground truth: a drilling system with two hidden confounders")
#     print("  Observed channels :", ", ".join(f"{v} ({viz.FULL[v]})" for v in ds.NAMES))
#     print("  Hidden variables  : U_rock = formation drillability, U_wear = bit wear  (NOT given to any method)")
    print(f"  Samples           : {args.n}")
    fig1, axs = plt.subplots(1, 2, figsize=(13, 5.6))
    viz.draw_simulator(axs[0], D, B)
    viz.draw_admg(axs[1], D, B, "What the algorithm must recover (ADMG)")
    axs[1].text(2.5, -0.5, "red dashed ↔ = 'these two share a hidden common cause'", ha="center", fontsize=9,
                color=viz.C["bi"])
    fig1.tight_layout()
    show(fig1, "1_ground_truth")
    pause(args)

    # ------------------------------------------------------------------ STEP 2
    banner(2, "The naive analysis: regress ROP on every upstream channel")
    truth = ds.true_total_effects_on("ROP")
    naive = search.kitchen_sink_regression(X, ROP, exclude=(ds.IDX["SPP"],))
    r = np.corrcoef(X[:, ds.IDX["Torque"]], X[:, ROP])[0, 1]
    print(f"  corr(Torque, ROP) = {r:+.2f}   -> 'high torque goes with fast drilling'")
    print(f"  {'variable':<8} {'true causal effect':>20} {'OLS coefficient':>17}")
    for v in EFFECT_VARS:
        flag = "  <-- wrong sign" if np.sign(naive[ds.IDX[v]]) != np.sign(truth[v]) and abs(truth[v]) > 1e-9 else \
            ("  <-- spurious" if abs(truth[v]) < 1e-9 and abs(naive[ds.IDX[v]]) > 0.1 else "")
        print(f"  {v:<8} {truth[v]:>+20.2f} {naive[ds.IDX[v]]:>+17.2f}{flag}")
#     print("\n  Why: Torque is a COLLIDER (WOB -> Torque <- U_rock -> ROP). Conditioning on it opens a")
#     print("  non-causal path, so the WOB coefficient flips sign and Torque/Lube/Vib look like ROP drivers.")
    fig2, ax = plt.subplots(figsize=(10, 4.8))
    viz.effects_chart(ax, EFFECT_VARS, [
        ("true causal effect (simulator)", [truth[v] for v in EFFECT_VARS], "#2c3e50", None),
        ("naive multiple regression", [naive[ds.IDX[v]] for v in EFFECT_VARS], "#e67e22", None),
    ], "Naive regression: wrong-signed WOB effect, spurious Torque / Lube / Vib effects")
    fig2.tight_layout()
    show(fig2, "2_naive_regression")
    pause(args)

    # ------------------------------------------------------------------ STEP 3
    banner(3, "CMA-ES + Vec2ADMG (bow-free) search, scored by BIC via RICF")
    fig3, ax3 = plt.subplots(figsize=(10, 4.8))
    ax3.axhline(true_bic, color=viz.C["ok"], ls="--", lw=1.5, label=f"BIC of the true graph ({true_bic:.1f})")
    (gen_line,) = ax3.plot([], [], ".", color="#95a5a6", ms=3, label="best BIC in each generation")
    (best_line,) = ax3.plot([], [], "-", color="#2980b9", lw=2.2, label="best BIC so far")
    ax3.set_xlabel("BIC evaluations")
    ax3.set_ylabel("BIC (lower is better)")
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.legend(frameon=False, loc="upper right")
    title = ax3.set_title("CMA-ES search over ADMGs", fontsize=12, fontweight="bold", loc="left")
    xs, gen_y, best_y = [], [], []
    restart_marks = set()

    def on_gen(info):
        xs.append(info["fevals"])
        gen_y.append(info["gen_best_bic"])
        best_y.append(info["best_bic_so_far"])
        if info["restart"] > 0 and info["restart"] not in restart_marks:
            restart_marks.add(info["restart"])
            ax3.axvline(info["fevals"], color="#cccccc", lw=0.8, zorder=0)
        if len(xs) % 2 == 0 or info["best_bic_so_far"] <= true_bic + 1e-3:
            gen_line.set_data(xs, gen_y)
            best_line.set_data(xs, best_y)
            lo = min(min(best_y), true_bic)
            ax3.set_xlim(0, max(xs) * 1.05 + 1)
            ax3.set_ylim(lo - 0.02 * abs(lo) * 0.05 - 5, np.percentile(gen_y, 90) + 20)
            title.set_text(f"CMA-ES search over ADMGs  |  {info['elapsed']:5.1f}s  |  restart {info['restart']}"
                           f"  |  best - true BIC = {info['best_bic_so_far'] - true_bic:+.2f}")
            if INTERACTIVE:
                plt.pause(0.001)

    if args.cached:
        if not CACHE.exists():
            raise SystemExit(f"No cached run at {CACHE}. Run once without --cached first.")
        with open(CACHE, "rb") as f:
            cached = pickle.load(f)
        pred_D, pred_B, pred_bic, history = cached["pred_D"], cached["pred_B"], cached["pred_bic"], cached["history"]
        dag_D = cached["dag_D"]
        print(f"  Replaying cached run (originally {history[-1]['elapsed']:.1f}s, {history[-1]['fevals']} evaluations)")
        for info in history:
            on_gen(info)
            if INTERACTIVE:
                plt.pause(min(0.05, 8.0 / len(history)))
    else:
        if INTERACTIVE:
            fig3.show()
            plt.pause(0.3)
        print(f"  budget={args.budget} evaluations, {args.workers} worker processes, popsize="
              f"{search.default_popsize(len(ds.NAMES))}, seed={args.cma_seed}"
              + ("" if args.full_budget else "  (stops early once the true graph's BIC is reached)"))
        t0 = time.perf_counter()
        pred_D, pred_B, pred_bic, history = search.cmaes_admg_search_live(
            X, S, "bow-free", max_fevals=args.budget, num_parallel_workers=args.workers, seed=args.cma_seed,
            on_generation=on_gen, stop_bic=None if args.full_budget else true_bic)
        print(f"  CMA-ES finished in {time.perf_counter() - t0:.1f}s, {history[-1]['fevals']} evaluations")
        print("  Running the no-hidden-confounder baseline (same CMA-ES, DAG search space)...")
        dag_D, _ = search.cmaes_dag_search(X, seed=args.cma_seed)
        with open(CACHE, "wb") as f:
            pickle.dump(dict(pred_D=pred_D, pred_B=pred_B, pred_bic=pred_bic, history=history, dag_D=dag_D,
                             args=vars(args)), f)
    on_gen(history[-1])
    show(fig3, "3_cmaes_bic_convergence")
    print(f"  true-graph BIC = {true_bic:.2f}   recovered BIC = {pred_bic:.2f}   difference = {pred_bic - true_bic:+.2f}")
    pause(args)

    # ------------------------------------------------------------------ STEP 4
    banner(4, "Recovered graph vs ground truth")
    pred_D, pred_B = utils.get_thresholded_admg(pred_D, pred_B, X, S, threshold=0.05)  # same post-processing as thesis
    pred_D, pred_B = pred_D.astype(int), pred_B.astype(int)
    pred_pag = utils.convert_admg_to_pag(pred_D, pred_B)
    pag_match = np.array_equal(true_pag, pred_pag)
    equiv = pag_equiv_pairs(true_pag) if pag_match else frozenset()
    m_admg = metrics.get_admg_metrics((D, B), (pred_D, pred_B))
    m_pag = metrics.get_pag_metrics(true_pag, pred_pag)
    zero = np.zeros_like(D)
    m_dag = metrics.get_admg_metrics((D, B), (dag_D, zero))
    m_dag_pag = metrics.get_pag_metrics(true_pag, utils.convert_admg_to_pag(dag_D, zero))
#     print(f"  Thesis method (CMA-ES, bow-free ADMG): SHD = {m_admg['admg']['shd']:.0f}   "
#           f"PAG skeleton F1 = {m_pag['skeleton']['f1']:.2f}   PAG identical to the truth's PAG: {pag_match}")
#     print(f"  Baseline assuming no hidden confounders (DAG): SHD = {m_dag['admg']['shd']:.0f}   "
#           f"PAG skeleton F1 = {m_dag_pag['skeleton']['f1']:.2f}")
    if pag_match and m_admg["admg"]["shd"] > 0:
        circ = sorted(" o-> ".join(sorted(p, key=ds.NAMES.index)) for p in equiv)
#         print("  The remaining SHD sits entirely on edges the PAG marks with a circle "
#               f"({', '.join(circ)}):\n  'cause OR shared hidden cause' - observational data cannot decide; no method could.")
    dag_di, _ = viz.edges_of(dag_D, zero)
#    for a, b in dag_di:
#        if B[ds.IDX[a], ds.IDX[b]]:
#            print(f"  The DAG baseline claims {a} -> {b}; in reality they only share a hidden cause.")

    # background knowledge: crew set-points are exogenous -> resolves the circle marks
    know_D, know_B = search.apply_exogenous_knowledge(pred_D, pred_B, [ds.IDX[v] for v in ds.SETPOINTS])
    know_bic = utils.get_bic(know_D, know_B, X, S)
    thr_bic = utils.get_bic(pred_D, pred_B, X, S)
    know_ok = np.array_equal(utils.convert_admg_to_pag(know_D, know_B), true_pag) or not pag_match
    m_know = metrics.get_admg_metrics((D, B), (know_D, know_B))
#     print(f"\n  + domain knowledge 'WOB, RPM, Lube are crew set-points (exogenous)':")
#     print(f"    SHD = {m_know['admg']['shd']:.0f}   BIC {thr_bic:.2f} -> {know_bic:.2f} "
#           f"({'same equivalence class' if abs(know_bic - thr_bic) < 1e-3 * abs(thr_bic) and know_ok else 'CHECK: changed fit'})")

    fig4, axs = plt.subplots(1, 3, figsize=(18, 5.6))
    viz.draw_overlay(axs[0], D, B, dag_D, zero,
                     f"Baseline assuming NO hidden confounders (DAG)\nSHD {m_dag['admg']['shd']:.0f}")
    viz.draw_overlay(axs[1], D, B, pred_D, pred_B,
                     f"Thesis method (CMA-ES, bow-free ADMG)\nSHD {m_admg['admg']['shd']:.0f} | PAG = true PAG: "
                     f"{'yes' if pag_match else 'no'} | ΔBIC {pred_bic - true_bic:+.1f}", equiv)
    viz.draw_overlay(axs[2], D, B, know_D, know_B,
                     f"+ 'set-points are exogenous' (domain knowledge)\nSHD {m_know['admg']['shd']:.0f}", equiv)
    viz.overlay_legend(fig4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig4.tight_layout(rect=(0, 0.06, 1, 1))
    show(fig4, "4_recovered_vs_truth")
    pause(args)

    # ------------------------------------------------------------------ STEP 4b
#    banner("4b", "What it buys you: answering 'what happens if we change X?'")
    T_true = ds.true_total_effects()
    T_dag = search.total_effects_matrix(dag_D, zero, X, S)
    T_admg = search.total_effects_matrix(know_D, know_B, X, S)
    questions = [  # (label, cause, outcome)
        ("+1 WOB\n→ ROP", "WOB", "ROP"),
        ("+1 Lube\n→ ROP", "Lube", "ROP"),
        ("+1 Torque\n→ ROP", "Torque", "ROP"),
        ("damp Vib by 1\n→ Torque", "Vib", "Torque"),
        ("+1 ROP\n→ Torque", "ROP", "Torque"),
    ]
    rows = []
    for label, c, o in questions:
        ci, oi = ds.IDX[c], ds.IDX[o]
        sign = -1.0 if label.startswith("damp") else 1.0
        nv = search.kitchen_sink_regression(X, oi, exclude=(ds.IDX["SPP"],))[ci]
        rows.append((label, sign * T_true[oi, ci], sign * nv, sign * T_dag[oi, ci], sign * T_admg[oi, ci]))
    print(f"  {'question':<22} {'truth':>7} {'naive OLS':>10} {'DAG':>7} {'ADMG':>7}")
    for label, t, nv, dg, ad in rows:
        print(f"  {label.replace(chr(10), ' '):<22} {t:>+7.2f} {nv:>+10.2f} {dg:>+7.2f} {ad:>+7.2f}")
#     print("\n  Naive regression is wrong on almost every question. The DAG baseline gets ROP right but")
#     print("  predicts a vibration damper / slower drilling would change torque - they would not: those")
#     print("  are symptoms of the same hidden causes (bit wear, rock), which only the ADMG represents.")
    fig5, ax = plt.subplots(figsize=(13, 5))
    labels = [r[0] for r in rows]
    viz.effects_chart(ax, labels, [
        ("truth (simulator)", [r[1] for r in rows], "#2c3e50", None),
        ("naive regression", [r[2] for r in rows], "#e67e22", None),
        ("DAG baseline", [r[3] for r in rows], "#bdc3c7", None),
        ("thesis ADMG + set-point knowledge", [r[4] for r in rows], "#2980b9", None),
    ], "Predicted effect of an intervention", ylabel="change in outcome")
    fig5.tight_layout()
    show(fig5, "5_effect_estimates")
    pause(args)

    # ------------------------------------------------------------------ STEP 5
#     banner(5, "Limits (say these before they ask)")
#     print("""  * Linear Gaussian SCM. Real drilling physics is nonlinear (e.g. ROP vs WOB founders at high WOB).
#   * i.i.d. / stationary samples. Real drilling logs are time series with lags and regime changes
#     (formation changes, bit trips) -> needs time-series / nonstationary causal discovery.
#   * Bows are not identifiable: if the driller reacts to the rock (U -> WOB) AND WOB -> ROP, then
#     WOB->ROP plus WOB<->ROP is a bow; you need an instrument (e.g. an independently set RPM schedule)
#     or experimental variation.
#   * Only identifiable up to an equivalence class (PAG); some orientations need domain knowledge.
#   * Cost: each BIC needs an iterative RICF fit (~14 ms for 7 nodes) - fine for tens of variables,
#     not for thousands of channels without decomposition / caching (thesis future work).""")
#     print(f"\n  Figures saved in {OUT}")
    if INTERACTIVE and not args.no_pause:
        input("\n  >> Press Enter to close all windows...")
    plt.close("all")


if __name__ == "__main__":
    main()
