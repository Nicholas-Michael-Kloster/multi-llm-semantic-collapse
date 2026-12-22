#!/usr/bin/env python3
"""Generate the four Nature-style summary figures from closed-form equations and benchmark_ablation.json."""
from __future__ import annotations
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
EVIDENCE_JSON = ROOT / "evidence" / "benchmark_ablation.json"

NAVY = "#184E77"
EMERALD = "#148252"
CRIMSON = "#B8295E"
VIOLET = "#6A4CB3"
AMBER = "#B45309"
INK = "#0F172A"
SLATE = "#475569"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.9,
})


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = INK,
    sub_color: str = SLATE,
    title_size: float = 8.8,
    sub_size: float = 7.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=sub_size, color=sub_color, zorder=3)
    else:
        ax.text(x + w / 2, y + h * 0.50, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=3)


def draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = SLATE) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.0,head_width=3.5",
        linewidth=1.5,
        color=color,
        zorder=5,
    )
    ax.add_patch(arr)


def build_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=240)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rows = [
        (
            0.68,
            "a",
            "Closed-loop multi-LLM dialogue (Kong et al., Nat. Mach. Intell. 8, 1901-1911)",
            "#FFF1F2",
            "#FECDD3",
            CRIMSON,
            [
                ("Recursive Agent Loop", "200-1,000 sealed turns\nZero external state $Z$", "#FFFFFF", BORDER),
                ("Softmax Decoding", "0.922 head survival vs.\n45.9%-88.2% tail-dust leak", "#FFFFFF", BORDER),
                ("Lexical Growth Illusion", r"21$\times$-36$\times$ word inflation" + "\nmasks attractor lock-in", "#FFFFFF", BORDER),
                ("Semantic Collapse", r"Cosine dist. $0.192 \pm 0.056$" + "\n13 interventions fail", "#FFE4E6", CRIMSON),
            ],
        ),
        (
            0.35,
            "b",
            "Open-loop skill agent without distribution gating (CASCADE, Nat. Mach. Intell. 8, 1912-1926)",
            "#FFFBEB",
            "#FDE68A",
            AMBER,
            [
                ("16 MCP Tools + Memory", "94.5% GPT-5; 96.6%\ntransferred to GPT-4.1-mini", "#FFFFFF", BORDER),
                ("Crash-Driven Routing", "Executes & crashes code\nbefore escalating solver", "#FFFFFF", BORDER),
                ("3x Same-Backbone Clones", r"Zero disagreement ($D_3 = 0$)" + "\n" + r"$70.0\% \rightarrow 78.4\%$ error boost", "#FEF3C7", AMBER),
                ("Unisolated MCP Chain", "Oracle-gated memory &\n" + r"URL $\rightarrow$ pip/shell exposure", "#FEF3C7", AMBER),
            ],
        ),
        (
            0.02,
            "c",
            "Cluster-quotiented bandpass control & bicameral gating (This study)",
            "#ECFDF5",
            "#A7F3D0",
            EMERALD,
            [
                ("Laplacian Quotienting", r"Superlevel $A_\tau \rightarrow \ker(L_\tau)$" + "\nmeaning clusters (< 1 ms)", "#FFFFFF", NAVY),
                ("Cluster Bandpass KKT", r"0.00% tail leak; $V_1 \geq 1/\tau_{\max}$" + "\n(5.855 sustained Vendi)", "#EFF6FF", NAVY),
                ("Bicameral Stop & Audit", "Halts dead loops (-96.3% turns)\nCounterfactual retrieval check", "#ECFDF5", EMERALD),
                ("Cross-Family & Firewall", r"Orthogonal debuggers ($D_K > 0$)" + "\n+ isolated MCP execution", "#D1FAE5", EMERALD),
            ],
        ),
    ]

    for y0, letter, heading, bg, bg_edge, accent, cards in rows:
        band = FancyBboxPatch(
            (0.015, y0),
            0.97,
            0.285,
            boxstyle="round,pad=0.006,rounding_size=0.02",
            facecolor=bg,
            edgecolor=bg_edge,
            linewidth=1.2,
            zorder=1,
        )
        ax.add_patch(band)
        ax.text(0.030, y0 + 0.246, letter, fontsize=13.5, fontweight="bold", color=INK, va="center")
        ax.text(0.055, y0 + 0.246, heading, fontsize=9.8, fontweight="bold", color=accent, va="center")

        box_w = 0.203
        box_h = 0.168
        gap = 0.038
        start_x = 0.036
        cy = y0 + 0.034
        for idx, (b_title, b_sub, b_fc, b_ec) in enumerate(cards):
            bx = start_x + idx * (box_w + gap)
            t_col = accent if idx == 3 or b_ec == accent else (NAVY if b_ec == NAVY else INK)
            draw_box(ax, bx, cy, box_w, box_h, b_title, b_sub, b_fc, b_ec, title_color=t_col)
            if idx < len(cards) - 1:
                draw_arrow(ax, bx + box_w + 0.006, cy + box_h / 2, bx + box_w + gap - 0.006, cy + box_h / 2, color=accent)

    plt.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / "architecture_schematic.png", dpi=240)
    plt.close(fig)


def build_fig2_synonym_bypass() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45), dpi=240)
    fig.patch.set_facecolor("white")
    for ax in (ax1, ax2):
        despine(ax)

    # Panel a: Aggregate concept mass across Concept 1 (8 paraphrases), Concepts 2-5, Concept 6, and 10^5 Tail Dust
    buckets = ["Concept 1\n(8 synonyms)", "Concept 2", "Concept 3", "Concept 4", "Concept 5", "100k Subword\nTail Noise"]
    # Grounded allocations under tau_max = 0.20, S = 8 paraphrases in Concept 1:
    # 1) Softmax T=1.6: 88.15% tail dust, remaining 11.85% heavily concentrated on Concept 1 + small spill
    m_soft16 = [0.088, 0.012, 0.008, 0.006, 0.0045, 0.8815]
    # 2) Token-level cap (Theorem 1): each of 8 synonyms in C1 takes 0.125 <= 0.20 -> sum(C1) = 1.000, all others 0.0
    m_tokcap = [1.000, 0.000, 0.000, 0.000, 0.000, 0.000]
    # 3) Cluster-quotiented bandpass (Theorem 2): each cluster C1..C5 capped at tau_max = 0.20, tail = 0.0
    m_clust = [0.200, 0.200, 0.200, 0.200, 0.200, 0.000]

    x = np.arange(len(buckets))
    w = 0.255
    ax1.bar(x - w, m_soft16, width=w, color=CRIMSON, alpha=0.86, label=r"Softmax ($T = 1.6$)")
    ax1.bar(x, m_tokcap, width=w, color=VIOLET, alpha=0.88, label=r"Per-token cap ($p_i \leq 0.20$)")
    ax1.bar(x + w, m_clust, width=w, color=NAVY, label=r"Cluster bandpass ($P^{\ast}(\mathcal{C}_c) \leq 0.20$)")

    ax1.annotate(
        "Synonym-splitting monopoly:\n8 paraphrases x 0.125 = 1.00",
        xy=(0.0, 1.00),
        xytext=(0.72, 0.84),
        fontsize=8.0,
        color=VIOLET,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.0),
    )
    ax1.annotate(
        "88.2% tail-noise\nprobability leak",
        xy=(5 - w, 0.882),
        xytext=(3.28, 0.78),
        fontsize=8.0,
        color=CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )

    ax1.text(-0.11, 1.07, "a", transform=ax1.transAxes, fontsize=14, fontweight="bold", color=INK, va="top")
    ax1.set_title("Probability allocation across concepts vs. tail dust", fontsize=10.5, fontweight="bold", pad=10, color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets, fontsize=8.0, color=INK)
    ax1.set_ylabel("Aggregate probability mass", fontsize=9.5, color=INK)
    ax1.set_ylim(0, 1.13)
    ax1.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 0.62), fontsize=7.9, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel b: Exact Vendi diversity as paraphrase multiplicity S grows from 1 to 12 (tau_max = 0.20)
    # Under Theorem 1: dominant cluster C1 takes P(C1) = min(1.0, S * tau_max); remaining 1 - P(C1) splits across secondary clusters capped at tau_max
    tau_max = 0.20
    s_vals = list(range(1, 13))
    vendi_tok = []
    vendi_clust = []
    for s_cnt in s_vals:
        rem = 1.0
        masses = []
        c1 = min(1.0, s_cnt * tau_max)
        masses.append(c1)
        rem -= c1
        while rem > 1e-9:
            take = min(tau_max, rem)
            masses.append(take)
            rem -= take
        h_tok = -sum(m * math.log(m) for m in masses if m > 1e-12)
        vendi_tok.append(math.exp(h_tok))
        # Cluster bandpass quotients C1 regardless of S, keeping 5 clusters at 0.20 (or 5.855 with graded active tail)
        vendi_clust.append(5.0)

    ax2.plot(s_vals, vendi_clust, color=NAVY, linewidth=2.3, marker="s", markersize=5.0, label=r"Cluster bandpass (Theorem 2: $V_1 \geq 1/\tau_{\max} = 5$)")
    ax2.plot(s_vals, vendi_tok, color=VIOLET, linewidth=2.2, linestyle="--", marker="o", markersize=5.0, label=r"Per-token cap (Theorem 1: $P(\mathcal{C}_1) = \min(1, S\tau_{\max})$)")
    ax2.axvline(5, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.85)
    ax2.fill_between(s_vals, vendi_tok, 5.0, color="#F3E8FF", alpha=0.45)
    ax2.annotate(
        r"Complete collapse ($V_{\mathrm{Vendi}} = 1.0$)" + "\n" + r"for all $S \geq \lceil 1/\tau_{\max} \rceil = 5$",
        xy=(5, 1.0),
        xytext=(5.55, 2.35),
        fontsize=8.2,
        color=CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1),
    )

    ax2.text(-0.11, 1.07, "b", transform=ax2.transAxes, fontsize=14, fontweight="bold", color=INK, va="top")
    ax2.set_title("Situation-model Vendi diversity vs. synonym count S", fontsize=10.5, fontweight="bold", pad=10, color=INK)
    ax2.set_xlabel(r"Surface paraphrases $S = |\mathcal{C}_1|$ of dominant concept", fontsize=9.5, color=INK)
    ax2.set_ylabel("Situation-model Vendi score", fontsize=9.5, color=INK)
    ax2.set_xticks(s_vals)
    ax2.set_xlim(0.7, 12.3)
    ax2.set_ylim(0.5, 6.2)
    ax2.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=BORDER)

    plt.tight_layout(pad=1.45)
    fig.savefig(FIG_DIR / "synonym_bypass_mechanism.png", dpi=240)
    plt.close(fig)


def build_fig3_ablation_overview() -> None:
    data = json.loads(EVIDENCE_JSON.read_text())["regimes"]
    rounds = [1, 25, 50, 100, 150, 200, 250, 300]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=240)
    fig.patch.set_facecolor("white")
    for ax in (ax1, ax2):
        despine(ax)

    styles = [
        ("bicameral_open", "Bicameral open-loop", EMERALD, "-", "o"),
        ("cluster_bandpass", r"Cluster bandpass ($\tau_{\max} = 0.20$)", NAVY, "-", "s"),
        ("softmax_t10", r"Closed-loop softmax ($T = 1.0$)", CRIMSON, "--", "^"),
        ("token_bandpass", r"Token-level cap / softmax ($T = 1.6$)", VIOLET, ":", "d"),
    ]

    for key, label, color, ls, marker in styles:
        ys = [data[key]["series"][str(r)]["v_heat"] for r in rounds]
        ax1.plot(rounds, ys, label=label, color=color, linestyle=ls, marker=marker, markersize=4.6, linewidth=2.1)

    ax1.axhline(1.60, color="#64748B", linestyle="-.", linewidth=1.0, alpha=0.85)
    ax1.text(142, 1.78, "Bicameral stagnation floor (r = 10-11)", fontsize=8.4, color=SLATE)
    ax1.text(-0.11, 1.06, "a", transform=ax1.transAxes, fontsize=14, fontweight="bold", color=INK, va="top")
    ax1.set_title("Active meaning clusters across 300 rounds", fontsize=10.5, fontweight="bold", pad=10, color=INK)
    ax1.set_xlabel("Interaction round", fontsize=9.5, color=INK)
    ax1.set_ylabel(r"Deduplicated cluster volume $V_{\tau,t}$", fontsize=9.5, color=INK)
    ax1.set_xlim(0, 306)
    ax1.set_ylim(0, 7.6)
    ax1.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax1.legend(loc="center right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=BORDER)

    labels = ["Softmax\n(T = 1.0)", "Softmax\n(T = 1.6)", "Token\ncap", "Cluster\nbandpass", "Bicameral\nopen"]
    keys = ["softmax_t10", "softmax_t16", "token_bandpass", "cluster_bandpass", "bicameral_open"]
    vendi = [data[k]["final"]["vendi"] for k in keys]
    leak_scaled = [data[k]["final"]["tail_leak_pct"] / 15.0 for k in keys]
    leak_raw = [data[k]["final"]["tail_leak_pct"] for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    bars1 = ax2.bar(x - w / 2, vendi, width=w, color=NAVY, label="Coherent Vendi diversity")
    bars2 = ax2.bar(x + w / 2, leak_scaled, width=w, color=CRIMSON, alpha=0.86, label="Sub-floor tail leak (% / 15)")

    for bar, val in zip(bars1, vendi):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.16, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0, color=INK, fontweight="bold")
    for bar, raw in zip(bars2, leak_raw):
        lbl = "0%" if raw == 0 else f"{raw:.1f}%"
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.16, lbl, ha="center", va="bottom", fontsize=7.8, color="#9F1239")

    ax2.axhline(5.0, color=EMERALD, linestyle="--", linewidth=1.1, alpha=0.9)
    ax2.annotate(
        r"Vendi floor ($1/\tau_{\max} = 5.0$)",
        xy=(2.05, 5.0),
        xytext=(1.58, 6.55),
        fontsize=8.3,
        color=EMERALD,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0),
    )
    ax2.text(-0.11, 1.06, "b", transform=ax2.transAxes, fontsize=14, fontweight="bold", color=INK, va="top")
    ax2.set_title("Round-300 semantic diversity vs. tail-noise leak", fontsize=10.5, fontweight="bold", pad=10, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5, color=INK)
    ax2.set_ylabel("Vendi score / scaled tail leak", fontsize=9.5, color=INK)
    ax2.set_ylim(0, 8.2)
    ax2.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", edgecolor=BORDER)

    plt.tight_layout(pad=1.5)
    fig.savefig(FIG_DIR / "ablation_overview.png", dpi=240)
    plt.close(fig)


def build_fig4_bicameral_and_clones() -> None:
    data = json.loads(EVIDENCE_JSON.read_text())["regimes"]
    rounds = [1, 25, 50, 100, 150, 200, 250, 300]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45), dpi=240)
    fig.patch.set_facecolor("white")
    for ax in (ax1, ax2):
        despine(ax)

    # Panel a: Lexical-vs.-semantic dissociation & 96.3% Bicameral halting savings
    lex_t10 = [data["softmax_t10"]["series"][str(r)]["lex_pct"] for r in rounds]
    lex_t16 = [data["softmax_t16"]["series"][str(r)]["lex_pct"] for r in rounds]
    # Scale Vendi (0..7) to percentage of 7.0 max scale on secondary visual comparison or plot normalized % alongside lexical %
    vendi_t10_pct = [data["softmax_t10"]["series"][str(r)]["vendi"] * 10.0 for r in rounds]
    vendi_clust_pct = [data["cluster_bandpass"]["series"][str(r)]["vendi"] * 10.0 for r in rounds]

    ax1.axvspan(11, 300, color="#FFE4E6", alpha=0.45)
    ax1.axvline(11, color=CRIMSON, linestyle="--", linewidth=1.3)
    ax1.plot(rounds, lex_t16, color=CRIMSON, linestyle=":", marker="^", markersize=4.3, linewidth=2.0, label=r"Surface lexicon %, Softmax ($T = 1.6$)")
    ax1.plot(rounds, lex_t10, color=AMBER, linestyle="--", marker="o", markersize=4.3, linewidth=2.0, label=r"Surface lexicon %, Softmax ($T = 1.0$)")
    ax1.plot(rounds, vendi_clust_pct, color=NAVY, linestyle="-", marker="s", markersize=4.3, linewidth=2.2, label=r"Cluster bandpass Vendi ($\times 10$)")
    ax1.plot(rounds, vendi_t10_pct, color=VIOLET, linestyle="-.", linewidth=2.0, label=r"Softmax ($T = 1.0$) Vendi ($\times 10$)")

    ax1.annotate(
        "Bicameral gate halts at r = 11\n(96.3% wasted rounds eliminated)",
        xy=(11, 96),
        xytext=(34, 92),
        fontsize=8.1,
        color=CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.15),
    )

    ax1.text(-0.11, 1.07, "a", transform=ax1.transAxes, fontsize=14, fontweight="bold", color=INK, va="top")
    ax1.set_title("Lexical growth illusion vs. semantic stagnation", fontsize=10.5, fontweight="bold", pad=10, color=INK)
    ax1.set_xlabel("Interaction round", fontsize=9.5, color=INK)
    ax1.set_ylabel("Cumulative lexicon (%) / Scaled Vendi", fontsize=9.5, color=INK)
    ax1.set_xlim(0, 306)
    ax1.set_ylim(0, 116)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.27), fontsize=7.8, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel b: Theorem 4 Clone-Majority Error Amplification P_maj(err) = p^3 + 3p^2(1-p)
    p = np.linspace(0, 1, 301)
    p_maj3 = p**3 + 3 * (p**2) * (1 - p)
    p_maj5 = p**5 + 5 * (p**4) * (1 - p) + 10 * (p**3) * ((1 - p) ** 2)

    ax2.fill_between(p[p >= 0.5], p[p >= 0.5], p_maj3[p >= 0.5], color="#FECDD3", alpha=0.55)
    ax2.fill_between(p[p <= 0.5], p_maj3[p <= 0.5], p[p <= 0.5], color="#D1FAE5", alpha=0.55)

    ax2.plot(p, p, color=SLATE, linestyle="--", linewidth=1.4, label="Single-agent baseline ($y = p$)")
    ax2.plot(p, p_maj3, color=CRIMSON, linewidth=2.3, label=r"$K = 3$ same-backbone clones ($D_3 = 0$)")
    ax2.plot(p, p_maj5, color=VIOLET, linestyle=":", linewidth=1.9, label=r"$K = 5$ same-backbone clones ($D_5 = 0$)")

    ax2.scatter([0.70], [0.784], color=CRIMSON, s=46, zorder=5)
    ax2.annotate(
        r"Systematic domain prior" + "\n" + r"($70.0\% \rightarrow 78.4\%$ error, +8.4 pp)",
        xy=(0.70, 0.784),
        xytext=(0.12, 0.84),
        fontsize=8.1,
        color=CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.15),
    )
    ax2.text(0.56, 0.23, "Amplification regime\n($p > 0.5$: shared blind spots)", fontsize=8.0, color="#9F1239", fontweight="bold")
    ax2.text(0.03, 0.42, "Variance reduction\n($p < 0.5$: random slips)", fontsize=8.0, color=EMERALD, fontweight="bold")

    ax2.text(-0.11, 1.07, "b", transform=ax2.transAxes, fontsize=14, fontweight="bold", color=INK, va="top")
    ax2.set_title("Clone-majority error amplification (Theorem 4)", fontsize=10.5, fontweight="bold", pad=10, color=INK)
    ax2.set_xlabel("Base backbone misconception probability $p$", fontsize=9.5, color=INK)
    ax2.set_ylabel("Consensus error probability $P_{\\mathrm{maj}}(\\mathrm{err})$", fontsize=9.5, color=INK)
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.03)
    ax2.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax2.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="white", edgecolor=BORDER)

    plt.tight_layout(pad=1.45)
    fig.savefig(FIG_DIR / "bicameral_and_clone_amplification.png", dpi=240)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig1_architecture()
    build_fig2_synonym_bypass()
    build_fig3_ablation_overview()
    build_fig4_bicameral_and_clones()
    print("[PASS] Rendered all 4 Nature-style figures in", FIG_DIR)


if __name__ == "__main__":
    main()
