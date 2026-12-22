#!/usr/bin/env python3
"""Generate animated GIFs visualizing 300-round semantic collapse vs. cluster bandpass and Laplacian quotienting."""
from __future__ import annotations
import io
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
from PIL import Image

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
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"

plt.rcParams.update({"font.family": "DejaVu Sans"})


def interp_series(series: dict[str, dict], r: int, key: str) -> float:
    knots = sorted(int(k) for k in series.keys())
    if r <= knots[0]:
        return float(series[str(knots[0])][key])
    if r >= knots[-1]:
        return float(series[str(knots[-1])][key])
    for i in range(len(knots) - 1):
        k0, k1 = knots[i], knots[i + 1]
        if k0 <= r <= k1:
            t = (r - k0) / (k1 - k0)
            v0 = float(series[str(k0)][key])
            v1 = float(series[str(k1)][key])
            return v0 + t * (v1 - v0)
    return float(series[str(knots[-1])][key])


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_optimized_gif(frames: list[Image.Image], durations: list[int], out_path: Path, keyframe_png: Path) -> None:
    # Save representative mid-run keyframe PNG for visual inspection
    mid_idx = min(len(frames) - 1, max(0, int(len(frames) * 0.65)))
    frames[mid_idx].save(keyframe_png, format="PNG")
    master_pal = frames[mid_idx].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    pal_frames = [im.quantize(palette=master_pal, dither=Image.Dither.NONE) for im in frames]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def build_manifold_collapse_gif(keyframe_dir: Path) -> None:
    """Animated 3-panel 2D semantic manifold over Rounds 1..300."""
    data = json.loads(EVIDENCE_JSON.read_text())["regimes"]
    rng = np.random.default_rng(42)

    # Place 12 visible semantic concept clusters nicely in [-1, 1]^2 (Cluster 0 is dominant opening attractor)
    angles = np.linspace(0, 2 * np.pi, 11, endpoint=False)
    centers = [(0.0, 0.05)]  # Dominant Cluster C1 near center-top
    for idx, ang in enumerate(angles):
        rad = 0.64 if idx % 2 == 0 else 0.50
        centers.append((rad * math.cos(ang), rad * math.sin(ang) - 0.02))
    centers_arr = np.array(centers)

    # Each cluster has 8 surface paraphrase positions around its center
    syn_offsets = np.array([
        (0.095 * math.cos(2 * math.pi * s / 8), 0.095 * math.sin(2 * math.pi * s / 8))
        for s in range(8)
    ])

    # Pre-sample static background subword tail-dust cloud positions
    dust_pts = rng.uniform(-0.92, 0.92, size=(110, 2))

    round_steps = [1, 3, 6, 9, 11, 15, 22, 32, 45, 60, 80, 105, 135, 170, 210, 255, 300]
    frames: list[Image.Image] = []
    durations: list[int] = []

    for f_idx, r in enumerate(round_steps):
        fig = plt.figure(figsize=(11.4, 4.55))
        fig.patch.set_facecolor("white")
        gs = fig.add_gridspec(2, 3, height_ratios=[0.84, 0.16], hspace=0.16, wspace=0.14, left=0.03, right=0.97, top=0.84, bottom=0.06)

        fig.suptitle(
            f"Multi-LLM Semantic Manifold Evolution  |  Interaction Round r = {r:3d} / 300",
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            y=0.955,
        )

        panels = [
            ("softmax_t10", r"a  Closed-Loop Softmax ($T = 1.0$)", CRIMSON),
            ("token_bandpass", r"b  Per-Token Cap ($p_i \leq 0.20$, No Quotient)", VIOLET),
            ("bicameral_open", "c  Cluster Bandpass + Bicameral Control", EMERALD),
        ]

        for p_idx, (r_key, title, accent) in enumerate(panels):
            ax = fig.add_subplot(gs[0, p_idx])
            ax.set_facecolor(LIGHT_BG)
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER)
                sp.set_linewidth(1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(-1.02, 1.02)
            ax.set_ylim(-1.02, 1.02)
            ax.set_title(title, fontsize=9.3, fontweight="bold", color=accent, pad=7)

            lex_pct = interp_series(data[r_key]["series"], r, "lex_pct")
            vendi = interp_series(data[r_key]["series"], r, "vendi")
            leak = interp_series(data[r_key]["series"], r, "tail_leak_pct")

            # Compute cluster activation weights for visualization
            weights = np.zeros(len(centers_arr))
            if r_key == "softmax_t10":
                decay = min(1.0, (r - 1) / 14.0)
                weights[0] = 0.28 + 0.66 * decay
                for c in range(1, 6):
                    weights[c] = max(0.01, 0.14 * (1.0 - decay) * math.exp(-0.25 * c))
                # Draw red tail-dust sparks proportional to 45.85% leak
                active_dust = dust_pts[(f_idx * 7 + np.arange(38)) % len(dust_pts)]
                ax.scatter(active_dust[:, 0], active_dust[:, 1], s=11, color=CRIMSON, alpha=0.35, marker="x", linewidths=0.9, zorder=1)
            elif r_key == "token_bandpass":
                decay = min(1.0, (r - 1) / 8.0)
                weights[0] = 0.45 + 0.55 * decay
                for c in range(1, 5):
                    weights[c] = max(0.0, 0.14 * (1.0 - decay))
            else:
                # Cluster Bandpass + Bicameral Open rotates active 5-6 cluster slate smoothly across manifold
                phase = f_idx * 0.55
                raw = np.array([math.cos(phase - c * 0.75) + 1.15 for c in range(len(centers_arr))])
                top_idx = np.argsort(raw)[::-1][:6]
                for rank, c_id in enumerate(top_idx):
                    weights[c_id] = 0.19 if rank < 5 else 0.05

            # Draw faint background clusters and active highlighted clusters + their 8 synonym nodes
            for c_id, (cx, cy) in enumerate(centers_arr):
                w_c = weights[c_id]
                is_active = w_c >= 0.07
                ring_col = accent if is_active else "#94A3B8"
                ring_alpha = min(0.95, 0.22 + w_c * 1.4) if is_active else 0.18
                ring = Circle((cx, cy), 0.145, facecolor=ring_col if is_active else "none", alpha=0.14 if is_active else 0.15, zorder=2)
                ax.add_patch(ring)
                border = Circle((cx, cy), 0.145, facecolor="none", edgecolor=ring_col, linewidth=1.6 if is_active else 0.8, linestyle="-" if r_key == "bicameral_open" or not is_active else "--", alpha=ring_alpha, zorder=3)
                ax.add_patch(border)

                syns = centers_arr[c_id] + syn_offsets
                if is_active:
                    if r_key == "softmax_t10":
                        # Jitter 2-3 synonyms inside dominant cluster C1
                        hi = [(f_idx + k) % 8 for k in range(3)]
                        ax.scatter(syns[:, 0], syns[:, 1], s=18, color="#FDA4AF", zorder=4)
                        ax.scatter(syns[hi, 0], syns[hi, 1], s=42, color=CRIMSON, edgecolor="white", linewidth=0.7, zorder=5)
                    elif r_key == "token_bandpass":
                        # All 8 synonyms of C1 light up equally (8 x 0.125 = 1.00 monopoly!)
                        ax.scatter(syns[:, 0], syns[:, 1], s=40, color=VIOLET, edgecolor="white", linewidth=0.7, zorder=5)
                    else:
                        # Quotiented cluster selects clean canonical gist representative per active cluster
                        rep = (f_idx + c_id) % 8
                        ax.scatter(syns[:, 0], syns[:, 1], s=15, color="#6EE7B7", alpha=0.8, zorder=4)
                        ax.scatter([syns[rep, 0]], [syns[rep, 1]], s=46, color=EMERALD, edgecolor="white", linewidth=0.8, zorder=5)
                else:
                    ax.scatter(syns[:, 0], syns[:, 1], s=9, color="#CBD5E1", zorder=2)

            # Status pill inside panel bottom
            if r_key == "softmax_t10" and r >= 11:
                badge_txt = "Trapped in C1 + 45.9% tail noise (Gate halts @ r=11)"
                badge_bg, badge_ec = "#FFE4E6", CRIMSON
            elif r_key == "token_bandpass" and r >= 10:
                badge_txt = "8 synonyms split cap: P(C1) = 1.00, Vendi = 1.00"
                badge_bg, badge_ec = "#F3E8FF", VIOLET
            elif r_key == "bicameral_open":
                badge_txt = "6 meaning clusters active | 0.0% tail-noise leak"
                badge_bg, badge_ec = "#D1FAE5", EMERALD
            else:
                badge_txt = "Initial multi-cluster spread before recursion lock-in"
                badge_bg, badge_ec = "#FFFFFF", BORDER

            ax.text(
                0.0,
                -0.91,
                badge_txt,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=INK,
                bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_bg, edgecolor=badge_ec, linewidth=0.9),
                zorder=6,
            )

            # Live metric strip below each panel
            ax_m = fig.add_subplot(gs[1, p_idx])
            ax_m.axis("off")
            ax_m.set_xlim(0, 1)
            ax_m.set_ylim(0, 1)
            box = FancyBboxPatch((0.03, 0.12), 0.94, 0.76, boxstyle="round,pad=0.01,rounding_size=0.06", facecolor="#F8FAFC", edgecolor=BORDER, linewidth=0.95)
            ax_m.add_patch(box)
            ax_m.text(0.50, 0.50, f"Words used: {lex_pct:4.1f}%   |   Vendi: {vendi:4.2f}   |   Tail leak: {leak:4.1f}%", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)

        frames.append(fig_to_pil(fig))
        if r in (1, 11, 300):
            durations.append(1250)
        else:
            durations.append(360)

    save_optimized_gif(
        frames,
        durations,
        FIG_DIR / "semantic_collapse_vs_bandpass.gif",
        keyframe_dir / "gif1_keyframe.png",
    )


def build_laplacian_and_clones_gif(keyframe_dir: Path) -> None:
    """Animated 2-panel mechanism GIF: (a) Sub-ms Laplacian synonym quotienting & (b) 3x Clone vs Cross-Family debugging."""
    frames: list[Image.Image] = []
    durations: list[int] = []

    stages = [
        (0, "Step 1 / 4  |  Raw Next-Step Forecast Over 100,000+ Subwords"),
        (1, r"Step 2 / 4  |  Superlevel Filter $A_\tau(\mathbf{p})$ Strips 100k Tail Dust (< 0.1 ms)"),
        (2, r"Step 3 / 4  |  Active-Subgraph Laplacian $L_\tau$ Quotients Synonyms Into Meaning Clusters"),
        (3, r"Step 4 / 4  |  Cluster Bandpass Cap ($\tau_{\max} = 0.20$) & Orthogonal Cross-Family Verification"),
    ]

    clust_centers = [(-0.52, 0.44), (0.50, 0.46), (-0.54, -0.36), (0.48, -0.36), (0.0, 0.04)]
    clust_names = ["Cluster C1", "Cluster C2", "Cluster C3", "Cluster C4", "Cluster C5"]
    clust_cols = [NAVY, EMERALD, VIOLET, AMBER, "#0284C7"]
    rng = np.random.default_rng(7)
    dust = rng.uniform(-0.92, 0.92, size=(95, 2))

    for step_id, step_title in stages:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=135)
        fig.patch.set_facecolor("white")
        fig.suptitle(step_title, fontsize=11.0, fontweight="bold", color=INK, y=0.96)

        # Left Panel: Laplacian Quotienting
        ax1.set_facecolor(LIGHT_BG)
        for sp in ax1.spines.values():
            sp.set_edgecolor(BORDER)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_xlim(-1.0, 1.0)
        ax1.set_ylim(-0.95, 0.95)
        ax1.set_title("a  Sub-millisecond Laplacian meaning-cluster quotienting", fontsize=9.4, fontweight="bold", color=NAVY, pad=7)

        if step_id == 0:
            ax1.scatter(dust[:, 0], dust[:, 1], s=14, color=CRIMSON, alpha=0.42, marker="x", label="100k low-prob tail subwords")
        elif step_id >= 1:
            ax1.scatter(dust[:, 0], dust[:, 1], s=8, color="#E2E8F0", alpha=0.45, marker="x")

        for idx, ((cx, cy), cname, ccol) in enumerate(zip(clust_centers, clust_names, clust_cols)):
            n_syn = 7 if idx == 0 else 4
            pts = np.array([
                (cx + 0.13 * math.cos(2 * math.pi * k / n_syn), cy + 0.13 * math.sin(2 * math.pi * k / n_syn))
                for k in range(n_syn)
            ])
            if step_id >= 2:
                # Draw Laplacian similarity graph edges connecting synonyms inside the cluster
                for i in range(n_syn):
                    for j in range(i + 1, n_syn):
                        ax1.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color=ccol, alpha=0.35, linewidth=1.1, zorder=2)
                ring = Circle((cx, cy), 0.21, facecolor=ccol, alpha=0.11, zorder=1)
                ring_b = Circle((cx, cy), 0.21, facecolor="none", edgecolor=ccol, linewidth=1.6, zorder=3)
                ax1.add_patch(ring)
                ax1.add_patch(ring_b)
            if step_id == 3:
                ax1.text(cx, cy + 0.255, f"{cname}: P* = 0.20", ha="center", va="center", fontsize=7.6, fontweight="bold", color=ccol)
            elif step_id == 0 and idx == 0:
                ax1.text(cx, cy + 0.255, "7 surface synonyms of C1", ha="center", va="center", fontsize=7.6, fontweight="bold", color=CRIMSON)

            ax1.scatter(pts[:, 0], pts[:, 1], s=38 if step_id < 3 else 24, color=ccol if step_id >= 2 else NAVY, edgecolor="white", linewidth=0.7, zorder=4)
            if step_id == 3:
                ax1.scatter([cx], [cy], s=78, color=ccol, edgecolor="white", linewidth=1.1, marker="*", zorder=5)

        captions_left = [
            "Raw softmax mixes 23 coherent tokens with 100,000 noisy tail fragments",
            r"Threshold $\tau = 0.02$ isolates $\leq 49$ active candidates with 0.0% tail leak",
            r"Similarity Laplacian $L_\tau = D_\tau - S_\tau$ merges paraphrases into 5 clusters",
            r"Bandpass KKT caps each meaning cluster at 0.20 $\rightarrow$ Vendi $\geq 5.0$ guaranteed",
        ]
        ax1.text(0.0, -0.84, captions_left[step_id], ha="center", va="center", fontsize=7.7, fontweight="bold", color=INK, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=NAVY, linewidth=0.9))

        # Right Panel: 3 Same-Backbone Clones (Theorem 4) vs Cross-Family Slating
        ax2.set_facecolor(LIGHT_BG)
        for sp in ax2.spines.values():
            sp.set_edgecolor(BORDER)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.set_title("b  Parallel debugger consensus: clones vs. cross-family slating", fontsize=9.4, fontweight="bold", color=CRIMSON if step_id < 2 else EMERALD, pad=7)

        # Top half: 3 Same-Backbone Clones
        top_box = FancyBboxPatch((0.04, 0.53), 0.92, 0.39, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#FFF1F2", edgecolor="#FECDD3", linewidth=1.1)
        ax2.add_patch(top_box)
        ax2.text(0.07, 0.86, r"3x Same-Backbone Clones ($D_3 = 0$, Shared 70% Prior Bias)", fontsize=8.1, fontweight="bold", color=CRIMSON)

        clone_labels = ["Clone 1", "Clone 2", "Clone 3"]
        clone_votes = ["Wrong phase\n(CoO2 lookup)", "Wrong phase\n(CoO2 lookup)", "Correct delith.\n(LixCoO2)" if step_id % 2 == 1 else "Wrong phase\n(CoO2 lookup)"]
        for k in range(3):
            bx = 0.07 + k * 0.21
            is_err = "Wrong" in clone_votes[k]
            c_box = FancyBboxPatch((bx, 0.58), 0.18, 0.21, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor="#FFE4E6" if is_err else "white", edgecolor=CRIMSON if is_err else BORDER, linewidth=1.1)
            ax2.add_patch(c_box)
            ax2.text(bx + 0.09, 0.735, clone_labels[k], ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK)
            ax2.text(bx + 0.09, 0.635, clone_votes[k], ha="center", va="center", fontsize=6.9, color=CRIMSON if is_err else EMERALD)

        res_top = FancyBboxPatch((0.72, 0.58), 0.21, 0.21, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor=CRIMSON, edgecolor=CRIMSON, linewidth=1.1)
        ax2.add_patch(res_top)
        ax2.text(0.825, 0.72, "Majority Vote", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")
        ax2.text(0.825, 0.63, "78.4% Error\n(+8.4 pp worse)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white")

        # Bottom half: Cross-Family Cluster-Slated Ensemble
        bot_active = step_id >= 2
        bot_box = FancyBboxPatch((0.04, 0.06), 0.92, 0.41, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#ECFDF5" if bot_active else "#F8FAFC", edgecolor="#A7F3D0" if bot_active else BORDER, linewidth=1.2)
        ax2.add_patch(bot_box)
        ax2.text(0.07, 0.41, r"Cross-Family + Cluster-Slated Debuggers ($D_K > 0,\ \tau_{\max} \leq 1/3$)", fontsize=8.0, fontweight="bold", color=EMERALD if bot_active else SLATE)

        fam_labels = ["Family A (C1)", "Family B (C2)", "Family C (C3)"]
        fam_hyps = ["Ground-state\nhypothesis", "Topotactic\ndelithiation", "Metastable\npolymorph check"]
        for k in range(3):
            bx = 0.07 + k * 0.21
            f_box = FancyBboxPatch((bx, 0.11), 0.18, 0.23, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor="white", edgecolor=clust_cols[k] if bot_active else BORDER, linewidth=1.3 if bot_active else 0.9)
            ax2.add_patch(f_box)
            ax2.text(bx + 0.09, 0.28, fam_labels[k], ha="center", va="center", fontsize=7.4, fontweight="bold", color=clust_cols[k] if bot_active else SLATE)
            ax2.text(bx + 0.09, 0.175, fam_hyps[k], ha="center", va="center", fontsize=6.9, color=INK if bot_active else SLATE)

        res_bot = FancyBboxPatch((0.72, 0.11), 0.21, 0.23, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor=EMERALD if step_id == 3 else "#E2E8F0", edgecolor=EMERALD if bot_active else BORDER, linewidth=1.2)
        ax2.add_patch(res_bot)
        ax2.text(0.825, 0.27, "Counterfactual\nInvariant Audit", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white" if step_id == 3 else INK)
        ax2.text(0.825, 0.155, "Verified Skill" if step_id == 3 else "Checking...", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white" if step_id == 3 else SLATE)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        frames.append(fig_to_pil(fig))
        durations.append(1650)

    save_optimized_gif(
        frames,
        durations,
        FIG_DIR / "laplacian_and_clone_voting.gif",
        keyframe_dir / "gif2_keyframe.png",
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scratch = Path("/home/cowboy/.gemini/antigravity-cli/brain/58aef312-708d-488b-bccb-69d3088942af/scratch")
    scratch.mkdir(parents=True, exist_ok=True)
    build_manifold_collapse_gif(scratch)
    build_laplacian_and_clones_gif(scratch)
    print("[PASS] Generated animated GIFs in", FIG_DIR)


if __name__ == "__main__":
    main()
