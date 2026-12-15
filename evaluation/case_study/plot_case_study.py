#!/usr/bin/env python3
"""Plot the 4-panel base-pair causal Case Study figure (THP1 gen553) in Gosai Fig. 3a format.

Panel layout:
  - Panel a: Three strictly aligned 1-based nucleotide tracks (xlim=(0.5, L+0.5)):
      Track 1 (Top):    Flat-top downward-opening motif brackets (┌───┐) with anti-collision tiering.
      Track 2 (Middle): Uniform-height 4-color tightly packed vector DNA sequence (TextPath + Affine2D).
      Track 3 (Bottom): Multi-cell-type MPRA-LegNet ISM contribution curves over y=0 baseline with
                        minimalist '+' / '−' y-axis markers and 10-bp bottom ticks.
  - Panel b: MPRA-LegNet differential expression (DE) under motif knockouts (n=50 per condition).
  - Panel c: ChromBPNet predicted chromatin accessibility (THP1 vs max off-target).
  - Panel d: ChromBPNet base-pair DNase profile across ±200 bp around the embedded promoter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

BASE_COLORS = {
    "A": "#109648",  # green
    "C": "#1F5EA8",  # blue
    "G": "#E69F00",  # amber/orange
    "T": "#D62828",  # red
}

CELL_COLORS = {
    "K562": "#138D90",    # teal
    "JURKAT": "#E5A910",  # mustard gold
    "THP1": "#C0292B",    # crimson red
}

DEFAULT_MOTIFS = [
    {"start": 53, "end": 67, "label": "M1: IKZF1/ETS", "is_ctrl": False},
    {"start": 78, "end": 89, "label": "M2: IKZF1 #2", "is_ctrl": False},
    {"start": 112, "end": 126, "label": "Ctrl (15 bp)", "is_ctrl": True},
    {"start": 157, "end": 173, "label": "M3: Spi1/PU.1", "is_ctrl": False},
    {"start": 185, "end": 199, "label": "M4: IRF3/STAT2", "is_ctrl": False},
]


def register_optional_fonts() -> Path | None:
    """Register system Times New Roman and Arial Bold fonts if installed; return Arial Bold path if found."""
    candidates = [
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"),
    ]
    arial_bold = None
    for ttf in candidates:
        if ttf.is_file():
            fm.fontManager.addfont(str(ttf))
            if ttf.name == "Arial_Bold.ttf":
                arial_bold = ttf
    return arial_bold


def assign_motif_tiers(
    motifs: list[dict],
    L: int,
    axis_width_inches: float,
    fontsize_pt: float,
    pad_bp: float = 1.6,
) -> tuple[list[dict], int]:
    """Greedy interval tiering considering both bracket span and rendered label width."""
    bp_per_pt = L / (axis_width_inches * 72.0)
    char_w_bp = 0.45 * fontsize_pt * bp_per_pt

    sorted_m = sorted(motifs, key=lambda d: (d["start"], d["end"]))
    tier_right_edges: list[float] = []
    placed: list[dict] = []

    for m in sorted_m:
        x0 = m["start"] - 0.5
        x1 = m["end"] + 0.5
        x_mid = 0.5 * (x0 + x1)
        label_w = len(m["label"]) * char_w_bp
        span_left = min(x0, x_mid - 0.5 * label_w)
        span_right = max(x1, x_mid + 0.5 * label_w)

        chosen_tier = None
        for t_idx, right_edge in enumerate(tier_right_edges):
            if span_left >= right_edge + pad_bp:
                chosen_tier = t_idx
                tier_right_edges[t_idx] = span_right
                break
        if chosen_tier is None:
            chosen_tier = len(tier_right_edges)
            tier_right_edges.append(span_right)

        rec = dict(m)
        rec["tier"] = chosen_tier
        rec["x0"] = x0
        rec["x1"] = x1
        rec["x_mid"] = x_mid
        placed.append(rec)

    return placed, max(1, len(tier_right_edges))


def draw_panel_a_tracks(
    ax_motif,
    ax_seq,
    ax_score,
    seq: str,
    scores: dict[str, np.ndarray],
    motifs: list[dict],
    axis_width_inches: float,
    arial_bold: Path | None = None,
    track_title: str = "MPRA-LegNet Contribution Score",
    label_fs: float = 6.5,
    tick_fs: float = 6.3,
    legend_fs: float = 6.5,
    sign_fs: float = 7.2,
) -> None:
    """Populate the 3 strictly aligned Panel a tracks."""
    L = len(seq)
    x_pos = np.arange(1, L + 1)

    placed, n_tiers = assign_motif_tiers(motifs, L, axis_width_inches, label_fs, pad_bp=1.6)
    ax_motif.set_xlim(0.5, L + 0.5)
    ax_motif.set_ylim(0.0, float(n_tiers) + 0.04)
    ax_motif.axis("off")

    tick_h = 0.24
    for m in placed:
        y_bar = float(m["tier"]) + tick_h + 0.04
        x0, x1, x_mid = m["x0"], m["x1"], m["x_mid"]
        is_ctrl = m.get("is_ctrl", False)
        col = "#666666" if is_ctrl else "#111111"
        ls = "--" if is_ctrl else "-"
        lw = 0.65 if is_ctrl else 0.72

        ax_motif.plot(
            [x0, x0, x1, x1],
            [y_bar - tick_h, y_bar, y_bar, y_bar - tick_h],
            color=col,
            lw=lw,
            ls=ls,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            clip_on=False,
        )
        ax_motif.text(
            x_mid,
            y_bar + 0.05,
            m["label"],
            ha="center",
            va="bottom",
            fontsize=label_fs,
            color=col,
            fontweight="normal",
            clip_on=False,
        )

    ax_seq.set_xlim(0.5, L + 0.5)
    ax_seq.set_ylim(0.0, 1.0)
    ax_seq.axis("off")

    if arial_bold is not None and arial_bold.is_file():
        glyph_fp = FontProperties(fname=str(arial_bold))
    else:
        glyph_fp = FontProperties(family="DejaVu Sans", weight="bold")

    base_paths: dict[str, tuple[TextPath, float, float, float, float]] = {}
    for b in ("A", "C", "G", "T"):
        tp = TextPath((0.0, 0.0), b, size=1.0, prop=glyph_fp)
        ext = tp.get_extents()
        base_paths[b] = (tp, ext.xmin, ext.ymin, ext.width, ext.height)

    patches, facecolors = [], []
    pad_x = 0.06
    w_target = 1.0 - 2.0 * pad_x
    for idx0, ch in enumerate(seq):
        if ch not in base_paths:
            continue
        i = idx0 + 1
        tp, xmin, ymin, w, h = base_paths[ch]
        tf = (
            Affine2D()
            .translate(-xmin, -ymin)
            .scale(w_target / w, 0.94 / h)
            .translate(i - 0.5 + pad_x, 0.03)
        )
        patches.append(PathPatch(tf.transform_path(tp)))
        facecolors.append(BASE_COLORS[ch])

    ax_seq.add_collection(PatchCollection(patches, facecolors=facecolors, edgecolors="none", linewidths=0.0))

    ax_score.axhline(0.0, color="#666666", lw=0.55, zorder=1)
    plot_specs = [
        ("K562", "K562", CELL_COLORS["K562"], 0.88, 2),
        ("JURKAT", "Jurkat", CELL_COLORS["JURKAT"], 0.88, 3),
        ("THP1", "THP1", CELL_COLORS["THP1"], 0.98, 4),
    ]
    all_vals = []
    for key, lbl, col, lw, zo in plot_specs:
        arr = scores[key]
        all_vals.append(arr)
        ax_score.plot(
            x_pos, arr, color=col, lw=lw, solid_joinstyle="round", solid_capstyle="round", label=lbl, zorder=zo
        )

    flat = np.concatenate(all_vals)
    y_min_raw, y_max_raw = float(np.min(flat)), float(np.max(flat))
    span = max(y_max_raw - y_min_raw, 1e-3)
    ax_score.set_xlim(0.5, L + 0.5)
    ax_score.set_ylim(y_min_raw - 0.08 * span, y_max_raw + 0.08 * span)

    ax_score.spines["top"].set_visible(False)
    ax_score.spines["right"].set_visible(False)
    ax_score.spines["left"].set_visible(False)
    ax_score.set_yticks([])
    ax_score.grid(False)

    trans_y = ax_score.get_yaxis_transform()
    ax_score.text(-0.006, 0.04 * span, "+", transform=trans_y, ha="right", va="bottom", fontsize=sign_fs, color="#111111", clip_on=False)
    ax_score.text(-0.006, -0.04 * span, "\u2212", transform=trans_y, ha="right", va="top", fontsize=sign_fs, color="#111111", clip_on=False)

    ax_score.text(0.004, 0.96, track_title, transform=ax_score.transAxes, ha="left", va="top", fontsize=label_fs, color="#111111")
    legend_handles = [
        Line2D([0], [0], color=CELL_COLORS["THP1"], lw=1.6, label="THP1"),
        Line2D([0], [0], color=CELL_COLORS["K562"], lw=1.6, label="K562"),
        Line2D([0], [0], color=CELL_COLORS["JURKAT"], lw=1.6, label="Jurkat"),
    ]
    ax_score.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.002, 1.04),
        ncol=3,
        fontsize=legend_fs,
        handlelength=1.1,
        handletextpad=0.32,
        columnspacing=0.85,
        borderaxespad=0.15,
    )

    ax_score.spines["bottom"].set_color("#111111")
    ax_score.spines["bottom"].set_linewidth(0.65)
    ticks = np.arange(10, L - 9, 10)
    ax_score.set_xticks(ticks)
    ax_score.set_xticklabels([str(int(t)) for t in ticks], fontsize=tick_fs, color="#111111")
    ax_score.tick_params(axis="x", direction="out", length=2.2, width=0.60, pad=1.5, colors="#111111")


def configure_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def build_integrated_4panel(
    seq: str,
    scores: dict[str, np.ndarray],
    leg_sum: list[dict],
    cbp_sum: list[dict],
    profs,
    out_stem: Path,
    arial_bold: Path | None,
) -> None:
    configure_rcparams()
    fig_w, fig_h = 7.10, 2.62
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")

    pa_left, pa_w = 0.030, 0.962
    h_motif, h_seq, h_score = 0.082, 0.064, 0.258
    y_score = 0.580
    y_seq = y_score + h_score
    y_motif = y_seq + h_seq + 0.002

    ax_motif = fig.add_axes([pa_left, y_motif, pa_w, h_motif])
    ax_seq = fig.add_axes([pa_left, y_seq, pa_w, h_seq], sharex=ax_motif)
    ax_score = fig.add_axes([pa_left, y_score, pa_w, h_score], sharex=ax_motif)

    draw_panel_a_tracks(
        ax_motif, ax_seq, ax_score, seq=seq, scores=scores, motifs=DEFAULT_MOTIFS,
        axis_width_inches=fig_w * pa_w, arial_bold=arial_bold,
    )
    fig.text(0.005, 0.985, "a", fontsize=8.0, fontweight="bold", va="top", ha="left")

    bot_y, bot_h = 0.125, 0.375
    ax_b = fig.add_axes([0.118, bot_y, 0.210, bot_h])
    ax_c = fig.add_axes([0.470, bot_y, 0.220, bot_h])
    ax_d = fig.add_axes([0.772, bot_y, 0.220, bot_h])

    cond_order = [
        "WT",
        "Ctrl (non-motif 15bp)",
        "ΔIKZF1 #2 (78-89)",
        "ΔSpi1/PU.1 (157-173)",
        "ΔIRF3/STAT2–IKZF1 (185-199)",
        "ΔIKZF1/ETS #1 (53-67)",
        "Δ(IKZF1 #1 + IRF3/STAT2)",
        "ΔAll 4 P1 motifs",
    ]
    short_names = [
        "WT",
        "Ctrl (15 bp)",
        "ΔM2 (IKZF1 #2)",
        "ΔM3 (Spi1)",
        "ΔM4 (IRF/STAT)",
        "ΔM1 (IKZF1/ETS)",
        "Δ(M1+M4)",
        "ΔAll 4 P1",
    ]
    leg_map = {r["condition"]: r for r in leg_sum}
    cbp_map = {r["condition"]: r for r in cbp_sum}
    y = np.arange(len(cond_order))[::-1]

    # Panel b: MPRA-LegNet DE
    leg_de = [leg_map[c]["DE_mean"] for c in cond_order]
    leg_sd = [leg_map[c]["DE_std"] for c in cond_order]
    ax_b.barh(
        y, leg_de, xerr=leg_sd, height=0.62, color=CELL_COLORS["THP1"], alpha=0.88, edgecolor="none",
        error_kw={"lw": 0.55, "ecolor": "#333333", "capsize": 1.1},
    )
    ax_b.axvline(leg_de[0], color=CELL_COLORS["THP1"], ls="--", lw=0.5, alpha=0.45)
    for yi, val, sd, c in zip(y, leg_de, leg_sd, cond_order):
        rec = leg_map[c]
        if c == "WT" or c.startswith("Ctrl"):
            tag = f"{val:.2f}"
        else:
            stars = "***" if rec["p_vs_ctrl"] < 1e-3 else ("*" if rec["p_vs_ctrl"] < 0.05 else " ns")
            tag = f"{val:.2f}{stars}"
        ax_b.text(val + sd + 0.06, yi, tag, va="center", ha="left", fontsize=6.5, color="#111111")

    ax_b.set_yticks(y)
    ax_b.set_yticklabels(short_names, fontsize=6.5)
    ax_b.set_xlim(0, 2.95)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xlabel("MPRA-LegNet DE", labelpad=1.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    fig.text(0.005, 0.515, "b", fontsize=8.0, fontweight="bold", va="top", ha="left")

    # Panel c: ChromBPNet paired bars
    cbp_tgt = [cbp_map[c]["target_mean"] for c in cond_order]
    cbp_sd = [cbp_map[c]["target_std"] for c in cond_order]
    cbp_off = [cbp_map[c]["max_other_mean"] for c in cond_order]
    bar_h = 0.36

    ax_c.barh(
        y + bar_h / 2, cbp_tgt, xerr=cbp_sd, height=bar_h, color=CELL_COLORS["THP1"], alpha=0.88,
        edgecolor="none", label="THP1", error_kw={"lw": 0.50, "ecolor": "#333333", "capsize": 1.0},
    )
    ax_c.barh(
        y - bar_h / 2, cbp_off, height=bar_h, color="#5B7C99", alpha=0.82, edgecolor="none", label="Max off-target",
    )
    ax_c.axvline(cbp_tgt[0], color=CELL_COLORS["THP1"], ls="--", lw=0.5, alpha=0.45)
    for yi, val, sd, c in zip(y, cbp_tgt, cbp_sd, cond_order):
        rec = cbp_map[c]
        if c == "WT" or c.startswith("Ctrl"):
            tag = f"{val:.2f}"
        else:
            stars = "***" if rec["p_tgt_vs_ctrl"] < 1e-3 else " ns"
            tag = f"{val:.2f}{stars}"
        ax_c.text(val + sd + 0.14, yi + bar_h / 2, tag, va="center", ha="left", fontsize=6.5, color="#111111")

    ax_c.set_yticks(y)
    ax_c.set_yticklabels(short_names, fontsize=6.5)
    ax_c.set_xlim(3.0, 11.4)
    ax_c.set_xticks([4, 6, 8, 10])
    ax_c.set_xlabel("ChromBPNet log-count", labelpad=1.5)
    ax_c.legend(
        frameon=False, loc="lower right", bbox_to_anchor=(1.03, -0.03),
        fontsize=6.5, handlelength=0.95, handletextpad=0.28, labelspacing=0.16, borderpad=0.1,
    )
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    fig.text(0.352, 0.515, "c", fontsize=8.0, fontweight="bold", va="top", ha="left")

    # Panel d: ChromBPNet base-pair DNase profile
    rel_x = np.arange(-200, 200)
    sl = slice(300, 700)
    ax_d.axvspan(-128, 128, color="#F4E4E4", alpha=0.32, lw=0)
    ax_d.plot(rel_x, profs["THP1_WT_modelTHP1"][sl], color=CELL_COLORS["THP1"], lw=1.05, label="WT (THP1)")
    ax_d.plot(rel_x, profs["THP1_Ctrl_modelTHP1"][sl], color="#555555", lw=0.78, ls="--", label="Ctrl (THP1)")
    ax_d.plot(rel_x, profs["THP1_AllKO_modelTHP1"][sl], color="#111111", lw=0.88, label="ΔAll 4 P1")
    ax_d.plot(rel_x, profs["THP1_WT_modelK562"][sl], color=CELL_COLORS["K562"], lw=0.78, ls="-.", label="WT (K562)")
    ax_d.plot(rel_x, profs["THP1_WT_modelJURKAT"][sl], color=CELL_COLORS["JURKAT"], lw=0.82, ls=":", label="WT (Jurkat)")

    ax_d.set_xlim(-200, 200)
    ax_d.set_ylim(-0.4, 28.0)
    ax_d.set_xticks([-200, -100, 0, 100, 200])
    ax_d.set_yticks([0, 5, 10, 15, 20])
    ax_d.set_xlabel("Offset from center (bp)", labelpad=1.5)
    ax_d.set_ylabel("DNase counts", labelpad=1.5)
    ax_d.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.06), ncol=2,
        fontsize=6.4, handlelength=1.05, handletextpad=0.26, columnspacing=0.45, labelspacing=0.12,
    )
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    fig.text(0.712, 0.515, "d", fontsize=8.0, fontweight="bold", va="top", ha="left")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.025, dpi=600)
    plt.close(fig)
    print(f"Saved 4-panel Case Study figure -> {out_stem}.{{pdf,svg,png}}")


def build_standalone_panel_a(
    seq: str, scores: dict[str, np.ndarray], out_stem: Path, arial_bold: Path | None
) -> None:
    configure_rcparams()
    fig_w, fig_h = 12.5, 1.38
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
    gs = fig.add_gridspec(3, 1, height_ratios=[0.62, 0.42, 1.75], hspace=0.0, left=0.024, right=0.994, top=0.96, bottom=0.16)
    ax_motif = fig.add_subplot(gs[0])
    ax_seq = fig.add_subplot(gs[1], sharex=ax_motif)
    ax_score = fig.add_subplot(gs[2], sharex=ax_motif)

    draw_panel_a_tracks(
        ax_motif, ax_seq, ax_score, seq=seq, scores=scores, motifs=DEFAULT_MOTIFS,
        axis_width_inches=fig_w * (0.994 - 0.024), arial_bold=arial_bold,
        label_fs=7.0, tick_fs=6.5, legend_fs=6.8, sign_fs=7.5,
    )
    fig.text(0.005, 0.97, "a", fontsize=10.0, fontweight="bold", va="top", ha="left")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.025, dpi=600)
    plt.close(fig)
    print(f"Saved standalone Panel a -> {out_stem}.{{pdf,svg,png}}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot the 4-panel base-pair causal Case Study figure.")
    p.add_argument("--input-dir", type=Path, default=Path("output/case_study"))
    p.add_argument("--ism-npz", type=Path, default=None, help="ISM .npz path (default: <input-dir>/ism_THP1_gen553.npz)")
    p.add_argument("--output-dir", type=Path, default=Path("output/case_study"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    arial_bold = register_optional_fonts()

    ism_path = args.ism_npz or (args.input_dir / "ism_THP1_gen553.npz")
    ism = np.load(ism_path)
    imp = ism["imp"]
    seq = str(ism["sequence"])
    scores = {"JURKAT": imp[:, 0], "K562": imp[:, 1], "THP1": imp[:, 2]}

    leg_sum = json.loads((args.input_dir / "ablation_summary_legnet90.json").read_text(encoding="utf-8"))["THP1"]
    cbp_sum = json.loads((args.input_dir / "ablation_summary_chrombpnet.json").read_text(encoding="utf-8"))["THP1"]
    profs = np.load(args.input_dir / "chrombpnet_profiles.npz")

    build_integrated_4panel(seq, scores, leg_sum, cbp_sum, profs, args.output_dir / "figure_case_study_thp1", arial_bold)
    build_standalone_panel_a(seq, scores, args.output_dir / "figure_case_study_thp1_panelA", arial_bold)


if __name__ == "__main__":
    main()
