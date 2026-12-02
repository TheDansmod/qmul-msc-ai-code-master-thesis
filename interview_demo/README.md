# Interview demo: causal discovery under hidden confounding on a drilling simulator

Everything in this folder is new. **No file outside `interview_demo/` was modified.** The demo imports
the thesis code (`cma_es/`, `relcadilac/`) read-only and writes only to `interview_demo/outputs/`
(it does not touch `runs/runs.csv`, `runs/` or `diagrams/`).

| file | purpose |
|---|---|
| `drilling_sim.py` | 7-sensor linear-Gaussian drilling simulator with 2 hidden confounders and a known ADMG |
| `search.py` | `cmaes_admg_search_live`: copy of the thesis CMA-ES restart loop + a per-generation callback for live plotting (same objective, Vec2ADMG, RICF BIC). Also a DAG baseline and effect estimation |
| `viz.py` | matplotlib graph drawing with a fixed layout (truth / prediction overlays) |
| `run_demo.py` | the 5-step demo |
| `outputs/` | PNGs of every step + `cached_run.pkl` (used by `--cached`) |

## Run it

From the repository root, with the venv:

```bash
.venv/bin/python -m interview_demo.run_demo            # live, press Enter between steps (~15 s search)
.venv/bin/python -m interview_demo.run_demo --cached   # FALLBACK: replays the saved search, no CMA-ES
.venv/bin/python -m interview_demo.run_demo --full-budget   # don't stop at the true BIC (shows restarts; slower)
```

Useful flags: `--cma-seed`, `--data-seed`, `--budget`, `--workers` (4 was fastest on this 16-core laptop;
8+ is *slower* for 7 nodes because of process overhead), `--no-pause`.

By default the search **stops once it reaches the BIC of the true graph**, only to save interview time.
Say so out loud: "in the experiments it runs the full budget; I stop at the oracle score so we don't wait."
Each live run overwrites `outputs/cached_run.pkl` with the latest result.

**Before the interview:** run it once live on the machine/screen you'll present from, and keep `--cached` as plan B.
Close other heavy programs, because CPU contention made the search 3-5x slower in testing.

## The story (≈ 3-4 min)

1. **Ground truth (fig 1).** Seven channels a rig really logs: WOB, RPM, mud lubricant, surface torque,
   ROP, vibration, standpipe pressure. Two things we *don't* log: rock drillability and bit wear. Soft rock
   makes the bit bite deeper, which raises torque *and* ROP. A worn bit raises torque *and* vibration. The
   algorithm only sees the 7 channels and must find the right-hand graph, where red ↔ means "shared hidden cause".
2. **Naive analysis fails (fig 2).** "Regress ROP on everything upstream." WOB comes out **negative** (truth
   +0.6), and torque, lubricant and vibration look like strong ROP drivers (truth: zero). Reason: torque is a
   *collider* (WOB → Torque ← rock → ROP). Adjusting for it opens a non-causal path. This is exactly the
   "why are these runs underperforming?" analysis going wrong.
3. **Live CMA-ES (fig 3).** The thesis method: CMA-ES searches ℝ^{d²}, the Vec2ADMG map turns every point into a
   valid bow-free ADMG (no acyclicity constraint needed), and RICF + BIC scores it. Watch the best BIC fall to
   the dashed line, which is the true graph's score.
4. **Recovered vs truth (fig 4).**
   * Left: a method that assumes **no hidden confounders** (same CMA-ES, DAG space) says **ROP → Torque and
     Vib → Torque**, plus a spurious RPM → Torque.
   * Middle: the thesis method recovers the **exact PAG** of the truth with **identical BIC**. Its remaining
     SHD of 4 is only on circle-mark edges: "X causes Y *or* X and Y share a hidden cause", which observational
     data cannot separate. No method could do better.
   * Right: add one line of domain knowledge, "WOB/RPM/Lube are crew set-points", and **SHD = 0** with
     unchanged BIC. Point: discovery + domain expertise, which is what SLB does.
5. **Why it matters (fig 5).** What-if questions: "will a vibration damper reduce torque?", "will a torque
   limiter slow ROP?" Naive regression is wrong on 4/5 questions. The DAG baseline is wrong on 2/5: it would
   recommend a damper to cut torque. The ADMG gets all 5 right.
6. **Limits** (printed at the end; say them before they're asked): linear-Gaussian, i.i.d./stationary (real
   logs are time series with regime changes, so time-series / nonstationary / nonlinear causal discovery is
   needed), bows not identifiable (if the driller reacts to the rock, U → WOB and WOB → ROP form a bow, and you
   need an instrument, e.g. an independently scheduled RPM), identifiable only up to a PAG, and RICF cost ~14 ms
   per evaluation at 7 nodes.

## Q&A prep: points worth knowing

* **Why not the screenshot's original example?** U → WOB together with WOB → ROP gives WOB → ROP plus WOB ↔ ROP,
  which is a *bow*. Bows are outside both thesis graph classes and not identifiable in the linear-Gaussian case.
  Note also that in the screenshot's suggested bow-free fix (U → Torque, U → ROP, WOB → Torque, WOB → ROP), a
  *simple* regression of ROP on WOB is **unbiased**, because WOB isn't confounded. The wrong sign only appears
  when you adjust for torque (collider bias). That is why step 2 uses a multiple regression.
* **Why is Torque ↔ ROP identifiable here?** Lubricant affects torque but not ROP (an instrument). RPM/WOB → ROP
  create unshielded colliders. Together these force arrowheads at both ends, so it is a bidirected edge in the
  PAG itself, not just in one member of the class.
* **Simulator design choice.** The first version had confounding paths with opposite signs that nearly cancelled
  (a near-faithfulness violation), and a wrong graph became almost BIC-equivalent. Real data can do this too.
* **Ancestral class:** on this problem the ancestral Vec2ADMG search got stuck (ΔBIC ≈ +7.6 after 15k
  evaluations) and was slower, so the demo uses bow-free.
* **Seed sensitivity:** see the table below. CMA-ES sometimes needs restarts or gets stuck in a local optimum
  ~6-7 BIC above the truth. That is why the thesis uses restarts with growing σ₀ and a larger evaluation budget.

## Verification log (2026-11-22, this laptop: 16 cores, Python 3.11.18, OpenJDK 27)

* Repo README `run_demo` (`python -m cma_es.experiments`) was run on a **copy** of the repo. All 4 algorithms
  ran without exceptions in 1 m 53 s (DCD 68 s, CMA-ES 4 s, Relcadilac 25 s, GFCI 0.5 s) and appended 4
  rows to `runs.csv`, as documented. Only harmless warnings appeared (Java 27 "restricted method" from JPype,
  and a google-api python-version FutureWarning).
* Live demo (data seed 0, CMA seed 0): true PAG recovered, ΔBIC = 0.00, 2,232 evaluations, **13.2 s search,
  18.7 s total**.
* Seed sweep (data seed 0, budget 15k, 4 workers, stop at true BIC):

  | CMA seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|---|
  | recovered true PAG | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ |
  | search time (s) | 13 | 32 | 55 | 10 | 14 | 42 | 11 | 49 | 29 |

  So 6/9 seeds succeed. The failures all stop in the same local optimum (ΔBIC ≈ +7.6). **Keep the default seed
  (0) for the live run.** If asked, be upfront that this is a reproducible seed and that the success rate over seeds is ~2/3 at this
  budget. That is an honest, interesting answer: it shows why restarts and budget matter.
