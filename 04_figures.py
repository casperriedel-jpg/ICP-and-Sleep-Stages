#!/usr/bin/env python3
"""
Step 4: manuscript figures (Figures 1-3, Supplementary Figures 1-4).

Run after 02_stats.py. Writes PNG, PDF (embedded TrueType fonts) and TIF
(600 dpi) to $ICP_OUTPUT/figures. Pulse-amplitude panels use the 100-Hz
recordings only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as ss  # noqa: E402

import importlib.util  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = Path(os.environ.get("ICP_OUTPUT", ROOT / "output"))
S = D / "stats"
F = D / "figures"
F.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("st", ROOT / "scripts" / "02_stats.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)
R = json.loads((S / "results.json").read_text())

STAGES = st.STAGES
GROUPS = st.GROUPS
COL = dict(zip(GROUPS, ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e87ba4"]))
MARK = dict(zip(GROUPS, ["o", "s", "^", "D", "v"]))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OBS = "#2a78d6"
OUTCOME_COL = {"icp": "#2a78d6", "slow": "#eb6834", "mwa": "#1baf7a"}  # same colour per outcome in every panel

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.8, "savefig.dpi": 600,
    "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType fonts (journal upload)
})


def save(fig, name):
    fig.savefig(F / f"{name}.png", bbox_inches="tight", dpi=600)
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(F / f"{name}.tif", bbox_inches="tight", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", name)


def panel_label(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def pstar(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def stage_figure(outcome, ylabel, name, contrasts_file, note_rem=True):
    d = st.cells(outcome=outcome)
    con = pd.read_csv(S / contrasts_file)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    w = d.pivot_table(index="patient", columns="stage", values="y", observed=False)[STAGES]
    x = np.arange(len(STAGES))
    for p, row in w.iterrows():
        ok = row.notna().values
        ax.plot(x[ok], row.values[ok], color="#c9c8c2", lw=0.6, zorder=1)
    for i, s in enumerate(STAGES):
        v = w[s].dropna().values
        bp = ax.boxplot(v, positions=[i], widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=INK2, lw=0.8),
                        capprops=dict(color=INK2, lw=0.8))
        for b in bp["boxes"]:
            b.set(facecolor="#dbe8f7", edgecolor=INK2, lw=0.8, alpha=0.9)
        jit = (np.random.default_rng(i).random(v.size) - 0.5) * 0.25
        ax.scatter(i + jit, v, s=9, color=OBS, edgecolor="white", lw=0.4, zorder=3)
        ax.text(i, -0.14, f"n = {v.size}", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5, color=INK2)
    ymax = np.nanmax(w.values)
    rng_y = ymax - np.nanmin(w.values)
    k = 0
    for s in ["N1", "N2", "N3", "REM"]:
        r = con[con.contrast == f"{s} vs Wake"].iloc[0]
        y = ymax + rng_y * (0.06 + 0.075 * k)
        ax.plot([0, 0, STAGES.index(s), STAGES.index(s)], [y - rng_y * 0.015, y, y, y - rng_y * 0.015], color=INK2, lw=0.7)
        ax.text((STAGES.index(s)) / 2, y, pstar(r.p_holm), ha="center", va="bottom", fontsize=7)
        k += 1
    if note_rem:
        r = con[con.contrast == "REM vs N2"].iloc[0]
        y = ymax + rng_y * (0.06 + 0.075 * k)
        ax.plot([2, 2, 4, 4], [y - rng_y * 0.015, y, y, y - rng_y * 0.015], color=INK2, lw=0.7)
        ax.text(3, y, pstar(r.p_holm), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, STAGES)
    ax.set_ylabel(ylabel)
    ax.set_title("Whole cohort", loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    panel_label(ax, "A")

    ax = axes[1]
    for gi, g in enumerate(GROUPS):
        sub = d[d.group == g]
        m = sub.groupby("stage", observed=False).y.agg(["mean", "sem", "count"]).reindex(STAGES)
        off = (gi - 2) * 0.08
        ok = m["count"] > 0
        ax.errorbar(x[ok] + off, m["mean"][ok], yerr=m["sem"][ok].fillna(0), color=COL[g], marker=MARK[g],
                    ms=4.5, lw=1.4, capsize=0, elinewidth=0.8, label=f"{g} (n = {sub.patient.nunique()})",
                    mec="white", mew=0.5)
    ax.set_xticks(x, STAGES)
    ax.set_ylabel(ylabel)
    ax.set_title("By clinical group (mean ± SEM)", loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    panel_label(ax, "B")
    fig.tight_layout()
    save(fig, name)


def figure2():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, o, lab, letter in ((axes[0], "icp", "Mean ICP (mmHg)", "A"),
                               (axes[1], "slow", "Slow oscillation amplitude (mmHg)", "B")):
        e = pd.read_csv(S / f"emm_{o}.csv").set_index("stage").reindex(STAGES)
        x = np.arange(5)
        ax.errorbar(x, e.emm, yerr=[e.emm - e.ci_low, e.ci_high - e.emm], color=OUTCOME_COL[o], marker="o",
                    ms=5, lw=1.6, capsize=2.5, elinewidth=0.9, mec="white", mew=0.6)
        ax.set_xticks(x, STAGES)
        ax.set_ylabel(lab)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        panel_label(ax, letter)
    ax = axes[2]
    z1 = pd.read_csv(S / "dissociation_emm_icp_slow.csv")
    z2 = pd.read_csv(S / "dissociation_emm_slow_mwa.csv")
    series = [("icp", z1, "Mean ICP", OUTCOME_COL["icp"], "o"), ("slow", z1, "Slow amplitude", OUTCOME_COL["slow"], "s"),
              ("mwa", z2, "Cardiac pulse amplitude", OUTCOME_COL["mwa"], "^")]
    for i, (o, z, lab, c, mk) in enumerate(series):
        s = z[z.outcome == o].set_index("stage").reindex(STAGES)[["emm", "ci_low", "ci_high"]]
        s = s - s.loc["Wake", "emm"]
        x = np.arange(5) + (i - 1) * 0.1
        ax.errorbar(x, s.emm, yerr=[s.emm - s.ci_low, s.ci_high - s.emm], color=c, marker=mk, ms=4.5,
                    lw=1.4, capsize=0, elinewidth=0.8, label=lab, mec="white", mew=0.5)
    ax.axhline(0, color=INK2, lw=0.6, ls=":")
    ax.set_xticks(np.arange(5), STAGES)
    ax.set_ylabel("Change from wake (SD units)")
    ax.legend(loc="lower left", fontsize=6.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    panel_label(ax, "C")
    fig.tight_layout()
    save(fig, "figure2_model_emm")


def supp_coverage():
    q = st.Q[(st.Q.window == "night") & (st.Q.condition == "clean") & (st.Q.position == "All")]
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for i, s in enumerate(STAGES):
        v = q[q.stage == s].set_index("patient").valid_s.reindex(st.META.patient).fillna(0).values / 60
        bp = ax.boxplot(v, positions=[i], widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.3))
        for b in bp["boxes"]:
            b.set(facecolor="#dbe8f7", edgecolor=INK2, lw=0.8)
        jit = (np.random.default_rng(i).random(v.size) - .5) * .25
        ax.scatter(i + jit, v, s=7, color=OBS, edgecolor="white", lw=.3, zorder=3)
        ax.text(i, -0.16, f"{(v > 0).sum()} / {(v >= 1).sum()}", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(range(5), STAGES)
    ax.set_ylabel("Clean recumbent signal 22:00–07:00 (min)")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    save(fig, "supp_figure2_coverage")


def supp_mwa_vs_spectral():
    d = st.cells(outcome="mwa")
    d = d.dropna(subset=["amp_pulse_mean"])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for g in GROUPS:
        sub = d[d.group == g]
        ax.scatter(sub.amp_pulse_mean, sub.y, s=14, color=COL[g], marker=MARK[g], edgecolor="white", lw=.4, label=g)
    r = ss.pearsonr(d.amp_pulse_mean, d.y)[0]
    b = np.polyfit(d.amp_pulse_mean, d.y, 1)
    xx = np.linspace(0, d.amp_pulse_mean.max(), 10)
    ax.plot(xx, np.polyval(b, xx), color=INK2, lw=1)
    ratio = (d.y / d.amp_pulse_mean).median()
    ax.text(0.03, 0.97, f"r = {r:.2f}\nmedian ratio {ratio:.1f}\n{len(d)} patient × stage cells", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlabel("Frequency-domain pulse amplitude (mmHg)")
    ax.set_ylabel("Mean ICP wave amplitude (mmHg)")
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "supp_figure4_mwa_vs_spectral")
    R.setdefault("figures", {})["mwa_vs_spectral"] = dict(r=float(r), ratio=float(ratio), n=int(len(d)))


def supp_envelope_validation():
    z = np.load(D / "example_trace.npz")
    fig = plt.figure(figsize=(7.4, 7.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.3], hspace=0.62, wspace=0.32)
    for j, s in enumerate(("Wake", "N2")):
        ax = fig.add_subplot(gs[0, j])
        raw = z[f"{s}_raw32"]
        t32 = np.arange(raw.size) / 32 / 60
        t4 = np.arange(z[f"{s}_env_up"].size) / 4 / 60
        ax.plot(t32, raw, color="#9fbfe8", lw=0.3)
        ax.plot(t4, z[f"{s}_env_up"], color="#eb6834", lw=1)
        ax.plot(t4, z[f"{s}_env_lo"], color="#eb6834", lw=1)
        ax.set_title(f"{s}: unfiltered ICP and original envelope", loc="left", fontsize=7.5)
        ax.set_ylabel("ICP (mmHg)")
        panel_label(ax, "AB"[j])
        ax2 = fig.add_subplot(gs[1, j], sharex=ax)
        bp = z[f"{s}_slow_bp"]
        amp = z[f"{s}_slow_amp"]
        ax2.plot(t4, bp, color="#2a78d6", lw=1)
        ax2.plot(t4, amp / 2, color="#4a3aa7", lw=1)
        ax2.plot(t4, -amp / 2, color="#4a3aa7", lw=1)
        ax2.set_title(f"{s}: 0.008–0.05 Hz band-pass, Hilbert envelope", loc="left", fontsize=7.5)
        ax2.set_ylabel("ICP (mmHg)")
        ax2.set_xlabel("Time (min)")
        panel_label(ax2, "CD"[j])
        ax2.axhline(0, color=INK2, lw=.4, ls=":")
    ax = fig.add_subplot(gs[2, 0])
    defs = [("slow_amp", "Hilbert 0.008–0.05 Hz (primary)", "#2a78d6", "o"),
            ("slow_bandpower_amp", "Band power 0.008–0.05 Hz", "#1baf7a", "^"),
            ("slow_amp_bw", "Hilbert 0.0083–0.033 Hz", "#4a3aa7", "D"),
            ("env_lp005", "Peak envelope, 0.05 Hz low-pass", "#e87ba4", "v"),
            ("env_amplitude", "Original unfiltered envelope", "#eb6834", "s")]
    for i, (col, lab, c, mk) in enumerate(defs):
        d = st.cells(outcome=col)
        if col.startswith("slow"):
            d = d[d.slow_valid_s >= 60]
        w = d.pivot_table(index="patient", columns="stage", values="y", observed=False)[STAGES]
        rel = 100 * w.div(w["Wake"], axis=0)
        m = rel.median()
        ax.plot(np.arange(5) + (i - 2) * 0.07, m.values, color=c, marker=mk, ms=4, lw=1.2, label=lab, mec="white", mew=.4)
    ax.axhline(100, color=INK2, lw=.6, ls=":")
    ax.set_xticks(range(5), STAGES)
    ax.set_ylabel("% of wake (per-patient median)")
    ax.legend(fontsize=5.8, loc="upper left")
    ax.set_ylim(35, 185)
    ax.grid(axis="y", color=GRID, lw=.6)
    panel_label(ax, "E")
    ax = fig.add_subplot(gs[2, 1])
    d = st.cells(outcome="slow")
    for g in GROUPS:
        sub = d[d.group == g]
        ax.scatter(sub.slow_amp, sub.slow_bandpower_amp, s=12, color=COL[g], marker=MARK[g], edgecolor="white", lw=.3, label=g)
    v = R["amplitude_validation"]["slow_bandpower_amp"]
    ax.text(0.03, 0.97, f"r = {v['r']:.2f}; within-patient r = {v['within_patient_r_median']:.2f}", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlabel("Hilbert amplitude (mmHg)")
    ax.set_ylabel("Band-power amplitude (mmHg)")
    ax.legend(fontsize=6, loc="lower right")
    panel_label(ax, "F")
    save(fig, "supp_figure1_slow_amplitude_validation")


def main():
    stage_figure("icp", "Mean ICP (mmHg)", "figure1_icp_by_stage", "emm_contrasts_icp.csv")
    figure2()
    stage_figure("slow", "Slow ICP oscillation amplitude (mmHg)", "figure3_slow_amplitude_by_stage", "emm_contrasts_slow.csv")
    supp_coverage()
    stage_figure("mwa", "Mean ICP wave amplitude (mmHg)", "supp_figure3_mwa_by_stage", "emm_contrasts_mwa.csv")
    supp_mwa_vs_spectral()
    supp_envelope_validation()
    (S / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
