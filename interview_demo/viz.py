"""Matplotlib drawing helpers for the demo (fixed layout so truth / prediction overlay cleanly)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D

from interview_demo.drilling_sim import NAMES, IDX, LATENTS

POS = {
    "Lube": (0.0, 4.0), "WOB": (0.0, 2.2), "RPM": (0.0, 0.4),
    "Torque": (2.6, 4.0), "ROP": (2.6, 2.2), "Vib": (2.6, 0.4),
    "SPP": (5.0, 2.2),
    # latents (only drawn in the "simulator" view)
    "U_rock": (4.0, 3.3), "U_wear": (4.1, 0.9),
}
FULL = {"WOB": "Weight on bit", "RPM": "Rotary speed", "Lube": "Mud lubricant", "Torque": "Surface torque",
        "ROP": "Rate of penetration", "Vib": "Vibration", "SPP": "Standpipe pressure"}
NODE_R = 0.42
C = {"ok": "#1a9850", "equiv": "#f39c12", "wrong": "#d73027", "missed": "#999999", "di": "#2c3e50", "bi": "#c0392b",
     "latent": "#7f8c8d"}
# bidirected edges that need a curve to avoid running through a node
RAD = {frozenset(("Torque", "Vib")): -0.55}


def _node(ax, name, latent=False, highlight=False):
    x, y = POS[name]
    face = "white" if not latent else "#f2f2f2"
    ec = C["latent"] if latent else ("#2980b9" if highlight else "#2c3e50")
    ax.add_patch(Circle((x, y), NODE_R, fc=face, ec=ec, lw=2.2 if not latent else 1.5,
                        ls="--" if latent else "-", zorder=3))
    ax.text(x, y, name.replace("U_", "U\n"), ha="center", va="center", fontsize=10 if not latent else 8.5,
            fontweight="bold" if not latent else "normal", color="#2c3e50" if not latent else C["latent"], zorder=4)


def _edge(ax, a, b, kind, color, ls="-", lw=2.2, rad=None):
    """kind: 'di' (a -> b) or 'bi' (a <-> b).  Endpoints are clipped to the node circles so arrowheads show."""
    if rad is None:
        rad = RAD.get(frozenset((a, b)), 0.0 if kind == "di" else 0.25)
    p1, p2 = np.array(POS[a], float), np.array(POS[b], float)
    d = p2 - p1
    ctrl = (p1 + p2) / 2 + rad * np.array([d[1], -d[0]])  # matplotlib's arc3 control point
    u1 = (ctrl - p1) / np.linalg.norm(ctrl - p1)
    u2 = (ctrl - p2) / np.linalg.norm(ctrl - p2)
    q1, q2 = p1 + (NODE_R + 0.03) * u1, p2 + (NODE_R + 0.03) * u2
    style = "-|>" if kind == "di" else "<|-|>"
    patch = FancyArrowPatch(tuple(q1), tuple(q2), arrowstyle=style, mutation_scale=18, color=color, lw=lw, ls=ls,
                            connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=2)
    ax.add_patch(patch)


def _frame(ax, title, latents=False):
    ax.set_xlim(-0.8, 5.8)
    ax.set_ylim(-0.6, 4.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")


def edges_of(D, B):
    di = [(NAMES[j], NAMES[i]) for i, j in zip(*np.nonzero(D))]
    bi = [(NAMES[i], NAMES[j]) for i, j in zip(*np.nonzero(np.triu(B, 1)))]
    return di, bi


def draw_simulator(ax, D, B):
    """Ground-truth mechanism with the hidden variables visible."""
    _frame(ax, "Simulator: what really happens", latents=True)
    di, _ = edges_of(D, B)
    for a, b in di:
        _edge(ax, a, b, "di", C["di"])
    for u, (a, b) in LATENTS.items():
        _edge(ax, u, a, "di", C["latent"], ls="--", lw=1.6, rad=0.0)
        _edge(ax, u, b, "di", C["latent"], ls="--", lw=1.6, rad=0.0)
        _node(ax, u, latent=True)
    for v in NAMES:
        _node(ax, v)


def draw_admg(ax, D, B, title):
    _frame(ax, title)
    di, bi = edges_of(D, B)
    for a, b in di:
        _edge(ax, a, b, "di", C["di"])
    for a, b in bi:
        _edge(ax, a, b, "bi", C["bi"], ls=(0, (4, 2)))
    for v in NAMES:
        _node(ax, v)


def compare_graphs(true_D, true_B, pred_D, pred_B, equiv_pairs=frozenset()):
    """
    Classify every adjacency.  equiv_pairs: unordered pairs whose orientation the data cannot decide
    (PAG circle marks) -> a mismatch there is drawn as 'equivalent' rather than 'wrong'.
    Returns list of (a, b, kind, status) with kind 'di'/'bi' describing how to draw it (predicted form if
    present, true form if missed).
    """
    d = len(NAMES)
    out = []
    for i in range(d):
        for j in range(i + 1, d):
            t = ("di", j, i) if true_D[i, j] else ("di", i, j) if true_D[j, i] else ("bi", i, j) if true_B[i, j] else None
            p = ("di", j, i) if pred_D[i, j] else ("di", i, j) if pred_D[j, i] else ("bi", i, j) if pred_B[i, j] else None
            if t is None and p is None:
                continue
            pair = frozenset((NAMES[i], NAMES[j]))
            if p is None:
                out.append((NAMES[t[1]], NAMES[t[2]], t[0], "missed"))
                continue
            if t is None:
                status = "wrong"
            elif t == p:
                status = "ok"
            else:
                status = "equiv" if pair in equiv_pairs else "wrong"
            out.append((NAMES[p[1]], NAMES[p[2]], p[0], status))
    return out


def draw_overlay(ax, true_D, true_B, pred_D, pred_B, title, equiv_pairs=frozenset()):
    _frame(ax, title)
    for a, b, kind, status in compare_graphs(true_D, true_B, pred_D, pred_B, equiv_pairs):
        ls = "-" if kind == "di" else (0, (4, 2))
        if status == "missed":
            ls = ":"
        _edge(ax, a, b, kind, C[status], ls=ls, lw=2.6)
    for v in NAMES:
        _node(ax, v)


def overlay_legend(ax_or_fig, loc="lower center", **kw):
    handles = [
        Line2D([], [], color=C["ok"], lw=3, label="correct"),
        Line2D([], [], color=C["equiv"], lw=3, label="differs only inside the equivalence class"),
        Line2D([], [], color=C["wrong"], lw=3, label="wrong / spurious"),
        Line2D([], [], color=C["missed"], lw=3, ls=":", label="missed"),
        Line2D([], [], color="k", lw=2, label="directed  →"),
        Line2D([], [], color="k", lw=2, ls=(0, (4, 2)), label="bidirected ↔ (hidden confounder)"),
    ]
    ax_or_fig.legend(handles=handles, loc=loc, ncol=3, frameon=False, fontsize=9, **kw)


def effects_chart(ax, labels, series, title, ylabel="effect on ROP of a +1 unit change"):
    """series: list of (name, values, color, hatch).  Zero-valued bars are drawn as a thick tick so they stay visible."""
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    all_vals = []
    for k, (name, vals, color, hatch) in enumerate(series):
        vals = [0.0 if abs(v) < 0.005 else v for v in vals]
        all_vals += vals
        xpos = x + (k - (len(series) - 1) / 2) * w
        ax.bar(xpos, vals, w, label=name, color=color, hatch=hatch, edgecolor="white", lw=0.6)
        for xp, v in zip(xpos, vals):
            if v == 0.0:
                ax.hlines(0, xp - w * 0.45, xp + w * 0.45, color=color, lw=5, zorder=3)
            ax.text(xp, v + (0.03 if v >= 0 else -0.03), f"{v:+.2f}" if v else "0", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#333333", lw=0.8)
    lo, hi = min(all_vals + [0]), max(all_vals + [0])
    pad = 0.15 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(series))
