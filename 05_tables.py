#!/usr/bin/env python3
"""
Step 5: publication tables as JSON + CSV.

Run after 04_figures.py. Output: $ICP_OUTPUT/stats/tables.json (a list of
tables, each {id, title, note, blocks:[{heading, header, rows, widths}]},
consumed by 06_figures_tables_docx.py) plus one CSV per table block.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
S = Path(os.environ.get("ICP_OUTPUT", ROOT / "output")) / "stats"
spec = importlib.util.spec_from_file_location("st", ROOT / "scripts" / "02_stats.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)
R = json.loads((S / "results.json").read_text())
STAGES, GROUPS = st.STAGES, st.GROUPS
fp = st.fmt_p
TABLES = []


def p_cell(p):
    return "–" if p is None or not np.isfinite(p) else fp(p)


def block(header, rows, widths, heading=None):
    return dict(heading=heading, header=header, rows=rows, widths=widths)


def stage_group_table(outcome, tid, title, note, dec=2, value_label="Mean ± SD"):
    d = st.cells(outcome=outcome)
    if outcome.startswith("slow"):
        d = d[d.slow_valid_s >= 60]
    kw = st.kruskal_by_stage(d).set_index("stage")
    rows = []
    for s in STAGES:
        for g in ["All"] + GROUPS:
            x = d[(d.stage == s) & ((d.group == g) if g != "All" else True)].y
            rows.append([s if g == "All" else "", "All patients" if g == "All" else g, str(int(x.notna().sum())),
                         st.msd(x) if x.size else "–", st.miqr(x) if x.size else "–",
                         p_cell(kw.p.get(s)) if g == "All" else ""])
    TABLES.append(dict(id=tid, title=title, note=note, blocks=[block(
        ["Stage", "Group", "N", value_label, "Median [IQR]", "Kruskal–Wallis p"], rows,
        [900, 1900, 600, 1700, 2000, 1400])]))
    pd.DataFrame(rows, columns=["Stage", "Group", "N", value_label, "Median [IQR]", "KW p"]).to_csv(S / f"{tid}.csv", index=False)


def table1():
    t = pd.read_csv(S / "table1_demographics.csv")
    tests = R["table1_tests"]
    rows = []
    for _, r in t.iterrows():
        dev = f"{r['Neurovent (ventricular)']} / {r['Neurovent-P (parenchymal)']} / {r['Neurovent-P-tel (parenchymal, telemetric)']}"
        rows.append([r.Group, str(r.N), r["Male/female"], r["Age (years)"], r["BMI (kg/m²)"],
                     r["AHI (events/h)"], dev])
    rows.append(["p (between groups)", "", p_cell(tests["sex"]), p_cell(tests["age"]), p_cell(tests["bmi"]),
                 p_cell(tests["ahi"]), p_cell(tests["device"])])
    TABLES.append(dict(
        id="table1", title="Table 1. Patient characteristics by clinical group",
        note=("Values are mean ± SD or counts. iNPH, idiopathic normal-pressure hydrocephalus; Adult-onset, adult-onset "
              "obstructive hydrocephalus; Pediatric-onset, pediatric-onset hydrocephalus; IIH, idiopathic intracranial "
              "hypertension; Comparison, patients without clinical or radiological evidence of abnormal ICP. AHI, "
              "apnoea–hypopnoea index. ICP catheter: Neurovent "
              "(intraventricular, cabled, 100 Hz) / Neurovent-P (intraparenchymal, cabled, 100 Hz) / Neurovent-P-tel "
              "(intraparenchymal, telemetric, 5 Hz). AHI was missing for "
              f"patients {', '.join(R['ahi_missing'])}. Between-group p values: Kruskal–Wallis test for continuous "
              "variables and χ² test for sex and catheter type (small expected counts; descriptive only)."),
        blocks=[block(["Group", "N", "Male/female", "Age (years)", "BMI (kg/m²)", "AHI (events/h)",
                       "Catheter (N / N-P / N-P-tel)"], rows, [1500, 500, 1000, 1300, 1250, 1600, 1850])]))


def supp_catheters():
    c = pd.read_csv(S / "supp_table1_catheters.csv", dtype=str).fillna("Not recorded")
    rows = [[r.patient, r.group, r.device, f"{r.rate_hz} Hz", r.compartment] for r in c.itertuples()]
    TABLES.append(dict(id="supp_table1", title="Supplementary Table 1. ICP catheter type and measurement compartment for each patient",
                       note=("Patient numbers are study numbers. Neurovent catheters were placed in the lateral ventricle; "
                             "Neurovent-P and Neurovent-P-tel probes about 2 cm into the right frontal parenchyma. "
                             "Catheter type and compartment are therefore confounded (Neurovent = ventricular). Telemetric (Neurovent-P-tel) "
                             "versus cabled recording was taken from the Raumedic device files and agrees with the native sampling "
                             "rate of each stored signal (5 Hz telemetric, 100 Hz cabled). Cardiac pulse amplitude was analysed "
                             "in the 100-Hz recordings only."),
                       blocks=[block(["Patient", "Group", "Catheter", "Sampling", "Compartment"], rows, [1100, 2200, 2300, 1000, 2000])]))


def supp_sensitivity():
    s = pd.read_csv(S / "sensitivity.csv")
    blocks = []
    names = {"icp": "Mean ICP (mmHg)", "slow": "Slow ICP oscillation amplitude (mmHg)", "mwa": "Cardiac pulse amplitude, MWA (mmHg)"}
    for o in ("icp", "slow", "mwa"):
        rows = []
        for _, r in s[s.outcome == o].iterrows():
            def c(k):
                if k not in r or pd.isna(r.get(k)):
                    return "–"
                pv = r[k + " p"]
                ptxt = "<0.001" if pv < 0.001 else f"{pv:.3f}"
                return f"{r[k]:+.2f} ({ptxt})".replace("-", "−")
            rows.append([r.analysis, f"{int(r.n_patients)}", c("N1 vs Wake"), c("N2 vs Wake"), c("N3 vs Wake"),
                         c("REM vs Wake"), c("REM vs N2")])
        blocks.append(block(["Analysis", "n", "N1 − wake", "N2 − wake", "N3 − wake", "REM − wake", "REM − N2"], rows,
                            [2570, 400, 1220, 1220, 1220, 1220, 1220], heading=names[o]))
    TABLES.append(dict(id="supp_table4", title="Supplementary Table 4. Sensitivity analyses for the stage effects",
                       note=("Each row repeats the primary mixed model with one element changed. Cells give the "
                             "group-averaged estimated marginal mean difference in mmHg (Holm-adjusted p across the nine "
                             "stage contrasts of that model). Primary: 22:00–07:00 window, respiratory events with 30-s recovery "
                             "excluded, recumbent positions pooled, ≥ 60 s per stage, adjusted for clinical group, age, sex "
                             "and hours since 22:00. '+ AHI' and '+ ICP device' add the variable as a covariate. "
                             "'Within device' fits the model in patients with that catheter only "
                             "(clinical group omitted when only one group is present). 'Position-specific cells' uses one "
                             "cell per stage and recumbent position with position as a covariate. 'Whole recording' is an "
                             "analysis of the whole 12–22 h recording, in which wake includes daytime and evening wake. "
                             "'100-Hz recordings only' restricts to the cabled catheters; the telemetric recordings are the Neurovent-P-tel row. Pulse amplitude: primary "
                             "analysis in the 100-Hz recordings; the last two rows add the 5-Hz recordings, in which the "
                             "amplitude is underestimated."),
                       blocks=blocks))


def supp_coverage():
    cov = pd.DataFrame(R["coverage"])
    rows = []
    for s in STAGES:
        a = cov[(cov.window == "night") & (cov.stage == s)].iloc[0]
        b = cov[(cov.window == "recording") & (cov.stage == s)].iloc[0]
        rows.append([s, f"{a.n_any} / {a.n_60s}", f"{a.total_h:.1f}", f"{a.median_min:.0f} [{a.q1:.0f}–{a.q3:.0f}]",
                     f"{a.max_min:.0f}", f"{b.total_h:.1f}"])
    bl1 = block(["Stage", "Patients (any / ≥ 60 s)", "Total (h)", "Minutes per patient, median [IQR]", "Maximum (min)",
                 "Whole recording, total (h)"], rows, [900, 1700, 1000, 2400, 1200, 2000],
                heading="A. Clean recumbent signal, 22:00–07:00")
    ph = pd.read_csv(S / "position_hours.csv")
    ph = ph[ph.window == "night"].set_index("stage").reindex(STAGES)
    cols = [c for c in ["Supine", "Left", "Right", "Prone", "Upright", "Unknown"] if c in ph.columns]
    rows2 = [[s] + [f"{ph.loc[s, c]:.1f}" for c in cols] for s in STAGES]
    bl2 = block(["Stage"] + cols, rows2, [1400] + [int(7800 / len(cols))] * len(cols),
                heading=f"B. Scored time in each body position, 22:00–07:00 (h, all {R['n_patients']} patients, before artefact and event exclusion)")
    nw = pd.read_csv(S / "night_windows.csv", dtype={"patient": str})
    nw = nw.merge(st.META[["patient", "group"]], on="patient").sort_values(["group", "patient"])
    def clk(h):
        m = int(round(h * 60)) % (24 * 60)
        return f"{m // 60:02d}:{m % 60:02d}"
    rows3 = [[r.patient, r.group, clk(r.start_clock_h), clk(r.start_clock_h + r.duration_h), f"{r.duration_h:.1f}",
              f"{r.window_h:.1f}"] for r in nw.itertuples()]
    bl3 = block(["Patient", "Group", "Start", "End", "Recording (h)", "22:00–07:00 covered (h)"], rows3,
                [900, 1900, 1100, 1100, 1500, 2200], heading="C. Recording and analysis window per patient")
    L = R["window"]
    TABLES.append(dict(id="supp_table2", title="Supplementary Table 2. Data coverage, body position and the analysis window",
                       note=(f"Recordings lasted {L['rec_mean']:.1f} h on average, but only the time between 22:00 and 07:00 was "
                             f"analysed ({L['n_full_9h']} of {R['n_patients']} recordings covered the full 9 h; mean "
                             f"{L['window_h_mean']:.1f} ± {L['window_h_sd']:.1f} h). Upright samples never enter the stage "
                             "analyses; within the window they made up "
                             f"{100 * R['upright_fraction']['night']['Wake']:.1f}% of scored wake. The last column of A shows "
                             "the amount of signal in the whole recording."),
                       blocks=[bl1, bl2, bl3]))


def main():
    table1()
    stage_group_table("icp", "table2", "Table 2. Mean ICP by sleep stage and clinical group",
                      "Values (mmHg) are summaries across patients of each patient's 0.5% trimmed mean of clean, recumbent signal between 22:00 and 07:00 "
                      "(respiratory events with 30-s recovery, body movements and ±30 s around stage transitions excluded; ≥ 60 s per stage). "
                      "Kruskal–Wallis p compares the five groups within the stage. Model-based stage contrasts are in the text and Figure 2.")
    stage_group_table("slow", "table3", "Table 3. Slow ICP oscillation amplitude by sleep stage and clinical group",
                      "Slow ICP oscillation amplitude (mmHg) = mean of 2 × |analytic signal| of ICP band-pass filtered at 0.008–0.05 Hz "
                      "(cycles of 20 s to 2 min; for a sinusoid this is its peak-to-trough excursion). Same cells as Table 2, with ≥ 60 s "
                      "of valid amplitude samples. Kruskal–Wallis p compares the five groups within the stage.")
    supp_catheters()
    stage_group_table("median", "supp_table3", "Supplementary Table 3. Median ICP by sleep stage and clinical group",
                      "As Table 2, with each patient's median ICP in the stage instead of the trimmed mean. The Mean ± SD and Median [IQR] "
                      "columns summarise these per-patient medians across patients.")
    supp_sensitivity()
    supp_coverage()
    stage_group_table("mwa", "supp_table5", "Supplementary Table 5. Cardiac ICP pulse amplitude (mean ICP wave amplitude) by sleep stage and clinical group",
                      "Mean ICP wave amplitude (mmHg): diastolic-minimum-to-systolic-maximum amplitude of single cardiac waves, averaged in "
                      f"6-s windows (Methods). 100-Hz (cabled) recordings only (n = {R['mwa']['n_patients']}); otherwise the same cells as Table 2.")
    stage_group_table("amp_pulse_mean", "supp_table6", "Supplementary Table 6. Cardiac ICP pulse amplitude by sleep stage and clinical group, frequency-domain estimate",
                      "Twice the magnitude of the dominant cardiac-frequency component (0.5–10 Hz) in sliding 10-s windows. Same cells as "
                      f"Supplementary Table 5; the two estimates differ in scale by a factor of about {R['figures']['mwa_vs_spectral']['ratio']:.1f} (Supplementary Figure 4).")
    (S / "tables.json").write_text(json.dumps(TABLES, indent=1, ensure_ascii=False))
    for t in TABLES:
        for i, b in enumerate(t["blocks"]):
            pd.DataFrame(b["rows"], columns=b["header"]).to_csv(S / f"tbl_{t['id']}_{i}.csv", index=False)
    print("tables:", [t["id"] for t in TABLES])


if __name__ == "__main__":
    main()
