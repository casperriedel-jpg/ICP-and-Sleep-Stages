#!/usr/bin/env python3
"""
Step 2: statistics for the manuscript.

Input : $ICP_OUTPUT/{quantification,position_time}.parquet, night_windows.csv
        (from 01_quantify.py); recordings.csv; patients.csv (not public:
        patient, group, age, sex, ahi, bmi; optional column variant).
Output: $ICP_OUTPUT/stats/*.csv and results.json (all numbers in the text).

Definitions
-----------
* Cohort: the recordings in recordings.csv (39 patients).
* Stage cells: 22:00-07:00, scored respiratory events with 30-s recovery, body
  movements and +/-30 s around stage transitions excluded, the four recumbent
  positions pooled at sample level, >= 60 s of artefact-free signal (>= 60 s of
  valid samples of the outcome).
* Outcomes: 0.5 % trimmed mean ICP; slow ICP oscillation amplitude (Hilbert,
  0.008-0.05 Hz); cardiac pulse amplitude (time-domain MWA, 100-Hz recordings).
* Primary model per outcome: linear mixed model
      y ~ stage (ref. wake) + group (sum-to-zero) + age + sex (sum-to-zero)
          + hours since 22:00 (centred) + (1 | patient), REML.
  Stage effects are group-averaged estimated marginal mean contrasts (each
  stage vs wake, REM vs N1/N2/N3, N3 vs N1/N2), Holm-adjusted within outcome.
  Stage x group interaction: likelihood-ratio test of ML fits.
* Supportive: paired Wilcoxon tests (same contrasts, Holm) and Kruskal-Wallis
  tests between groups within stage.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as ss
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
D = Path(os.environ.get("ICP_OUTPUT", ROOT / "output"))
PATIENTS_CSV = Path(os.environ.get("ICP_PATIENTS", ROOT / "patients.csv"))
OUT = D / "stats"
OUT.mkdir(parents=True, exist_ok=True)

STAGES = ["Wake", "N1", "N2", "N3", "REM"]
NREM = ["N1", "N2", "N3"]
GROUP_MAP = {"iNPH": "iNPH", "Adult": "Adult-onset", "Pediatric": "Pediatric-onset",
             "IIH": "IIH", "Normal": "Comparison"}
GROUPS = list(GROUP_MAP.values())
#: Catheter per recording (recordings.csv) and the native ICP sampling rate.
RATE_HZ = {"Neurovent-P-tel": 5, "Neurovent": 100, "Neurovent-P": 100}
RECORDINGS = pd.read_csv(ROOT / "recordings.csv", dtype=str)
CONTRASTS = [("N1", "Wake"), ("N2", "Wake"), ("N3", "Wake"), ("REM", "Wake"),
             ("REM", "N1"), ("REM", "N2"), ("REM", "N3"), ("N3", "N1"), ("N3", "N2")]
OUTCOMES = {"icp": ("trimmed_mean", "valid_s"),
            "slow": ("slow_amp", "slow_valid_s"),
            "mwa": ("mwa_mean", "mwa_valid_s")}
RES: dict = {}


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_meta() -> pd.DataFrame:
    m = pd.read_csv(PATIENTS_CSV, dtype=str)
    if "variant" in m.columns:
        m = m[m.variant == "baseline"]
    m = m[m.patient.isin(RECORDINGS.patient)].merge(RECORDINGS[["patient", "catheter"]], on="patient")
    assert len(m) == len(RECORDINGS), "patients.csv must hold one row per recording"
    for c in ("age", "bmi", "ahi"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["group"] = pd.Categorical(m.group.map(GROUP_MAP), GROUPS)
    m["device"] = m.catheter
    m["rate_hz"] = m.device.map(RATE_HZ)
    m["compartment"] = m.device.map({"Neurovent": "Ventricular", "Neurovent-P": "Parenchymal",
                                     "Neurovent-P-tel": "Parenchymal"})
    return m[["patient", "group", "age", "sex", "ahi", "bmi", "device", "rate_hz", "compartment"]]


META = load_meta()
Q = pd.read_parquet(D / "quantification.parquet")
Q = Q[Q.patient.isin(META.patient)]
NIGHT = pd.read_csv(D / "night_windows.csv", dtype={"patient": str})
NIGHT = NIGHT[NIGHT.patient.isin(META.patient)].copy()
# time actually covered by the recording inside the 22:00-07:00 window
NIGHT["window_h"] = (np.minimum(NIGHT.window_end_s, NIGHT.duration_h * 3600)
                     - np.maximum(NIGHT.window_start_s, 0)) / 3600
PTIME = pd.read_parquet(D / "position_time.parquet")


PULSE = ("mwa", "amp_pulse_mean", "mwa_mean", "mwa_median")


def cells(window="night", condition="clean", position="All", min_s=60.0,
          outcome="icp", patients=None, rate=None) -> pd.DataFrame:
    """rate: None -> 100-Hz recordings only for pulse outcomes, all otherwise;
    "all" -> no restriction; 5/100 -> that rate only."""
    col, vcol = OUTCOMES[outcome] if outcome in OUTCOMES else (outcome, "valid_s")
    d = Q[(Q.window == window) & (Q.condition == condition)]
    d = d[d.position.isin(position if isinstance(position, (list, tuple)) else [position])]
    d = d[(d.valid_s >= min_s) & d[col].notna()]
    if vcol != "valid_s":
        d = d[d[vcol] >= min_s]
    if patients is not None:
        d = d[d.patient.isin(patients)]
    d = d.merge(META, on="patient")
    if rate is None and outcome in PULSE:
        rate = 100
    if rate not in (None, "all"):
        d = d[d.rate_hz == rate]
    d = d.assign(y=d[col], stage=pd.Categorical(d.stage, STAGES))
    return d


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _n(v, dec):
    return f"{v:.{dec}f}".replace("-", "−")


def msd(x, dec=2):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (f"{_n(x.mean(), dec)} ± {x.std(ddof=1):.{dec}f}" if x.size > 1 else
            (_n(x.mean(), dec) if x.size else "–"))


def miqr(x, dec=2):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return "–"
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return f"{_n(q2, dec)} [{_n(q1, dec)}, {_n(q3, dec)}]"


def fmt_p(p):
    if not np.isfinite(p):
        return "–"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def wide(d):
    return d.pivot_table(index="patient", columns="stage", values="y", observed=False)


def wilcoxon_family(d) -> pd.DataFrame:
    w = wide(d)
    rows = []
    for a, b in CONTRASTS:
        x = w[[a, b]].dropna()
        if len(x) < 5:
            rows.append(dict(contrast=f"{a} vs {b}", n=len(x), p=np.nan))
            continue
        diff = x[a] - x[b]
        pct = 100 * diff / x[b].where(x[b].abs() > 1e-9)
        p = ss.wilcoxon(x[a], x[b]).pvalue
        rows.append(dict(contrast=f"{a} vs {b}", n=len(x), median_diff=diff.median(),
                         q1_diff=diff.quantile(.25), q3_diff=diff.quantile(.75),
                         mean_diff=diff.mean(), median_pct=pct.median(),
                         q1_pct=pct.quantile(.25), q3_pct=pct.quantile(.75),
                         n_lower=int((diff < 0).sum()), p=p))
    r = pd.DataFrame(rows)
    ok = r.p.notna()
    r.loc[ok, "p_holm"] = multipletests(r.loc[ok, "p"], method="holm")[1]
    return r


def kruskal_by_stage(d) -> pd.DataFrame:
    rows = []
    for s in STAGES:
        groups = [g.y.values for _, g in d[d.stage == s].groupby("group", observed=True) if len(g)]
        if len(groups) >= 2:
            rows.append(dict(stage=s, H=ss.kruskal(*groups).statistic,
                             p=ss.kruskal(*groups).pvalue, n=sum(map(len, groups))))
    return pd.DataFrame(rows)


def descriptives(d) -> pd.DataFrame:
    rows = []
    for g in ["All"] + GROUPS:
        sub = d if g == "All" else d[d.group == g]
        for s in STAGES:
            x = sub[sub.stage == s].y
            rows.append(dict(group=g, stage=s, n=int(x.notna().sum()), mean=x.mean(),
                             sd=x.std(ddof=1), median=x.median(), q1=x.quantile(.25),
                             q3=x.quantile(.75), mean_sd=msd(x), median_iqr=miqr(x)))
    return pd.DataFrame(rows)


def _fit(formula, data, reml=True, re_formula=None):
    last = None
    for method in ("lbfgs", "bfgs", "powell", "nm"):
        try:
            md = smf.mixedlm(formula, data, groups=data["patient"], re_formula=re_formula)
            r = md.fit(reml=reml, method=method, maxiter=5000)
            if np.all(np.isfinite(r.params)):
                return r
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(last)


def prep(d, hours=True):
    d = d.copy()
    d["stage"] = pd.Categorical(d.stage.astype(str), STAGES)
    d["group"] = pd.Categorical(d.group.astype(str), [g for g in GROUPS if g in set(d.group.astype(str))])
    d["age_c"] = d.age - d.age.mean()
    if hours:
        d["hours_c"] = d.hours_since_22 - d.hours_since_22.mean()
    return d


def rhs(extra="", hours=True, group=True, age_sex=True):
    parts = ["C(stage, Treatment('Wake'))"]
    if group:
        parts.append("C(group, Sum)")
    if age_sex:
        parts += ["age_c", "C(sex, Sum)"]
    if hours:
        parts.append("hours_c")
    if extra:
        parts.append(extra)
    return " + ".join(parts)


def emm_contrasts(res, stages_present=STAGES) -> pd.DataFrame:
    names = list(res.fe_params.index)
    cov = res.cov_params().loc[names, names].values
    beta = res.fe_params.values

    def vec(s):
        v = np.zeros(len(names))
        if s != "Wake":
            key = f"C(stage, Treatment('Wake'))[T.{s}]"
            if key not in names:
                return None
            v[names.index(key)] = 1
        return v

    rows = []
    for a, b in CONTRASTS:
        va, vb = vec(a), vec(b)
        if va is None or vb is None:
            continue
        L = va - vb
        est = float(L @ beta)
        se = float(np.sqrt(L @ cov @ L))
        z = est / se
        rows.append(dict(contrast=f"{a} vs {b}", estimate=est, se=se,
                         ci_low=est - 1.96 * se, ci_high=est + 1.96 * se,
                         p=2 * ss.norm.sf(abs(z))))
    r = pd.DataFrame(rows)
    r["p_holm"] = multipletests(r.p, method="holm")[1]
    # group-averaged marginal means (covariates at their means, sex and group
    # sum-coded -> 0)
    ic = names.index("Intercept")
    emm = []
    for s in STAGES:
        v = vec(s)
        if v is None:
            continue
        v = v.copy()
        v[ic] = 1
        est = float(v @ beta)
        se = float(np.sqrt(v @ cov @ v))
        emm.append(dict(stage=s, emm=est, se=se, ci_low=est - 1.96 * se, ci_high=est + 1.96 * se))
    r.attrs["emm"] = pd.DataFrame(emm)
    return r


def primary_model(d, extra="", hours=True, group=True, age_sex=True, label=""):
    d = prep(d, hours).dropna(subset=["y", "age", "sex"] + (["hours_c"] if hours else []))
    f = "y ~ " + rhs(extra, hours, group, age_sex)
    res = _fit(f, d, reml=True)
    con = emm_contrasts(res)
    out = dict(res=res, contrasts=con, emm=con.attrs["emm"], n_patients=d.patient.nunique(),
               n_cells=len(d), formula=f, label=label)
    return out


def interaction_lrt(d, hours=True):
    d = prep(d, hours).dropna(subset=["y", "age", "sex", "hours_c"])
    base = rhs("", hours)
    full = base + " + C(stage, Treatment('Wake')):C(group, Sum)"
    r_full = _fit("y ~ " + full, d, reml=False)
    r_red = _fit("y ~ " + base, d, reml=False)
    lr = 2 * (r_full.llf - r_red.llf)
    df = len(r_full.fe_params) - len(r_red.fe_params)
    return dict(chi2=lr, df=df, p=ss.chi2.sf(lr, df), method="ML vs ML")


def coef_table(res) -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({"term": res.fe_params.index, "estimate": res.fe_params.values,
                      "se": res.bse[res.fe_params.index].values,
                      "ci_low": ci.loc[res.fe_params.index, 0].values,
                      "ci_high": ci.loc[res.fe_params.index, 1].values,
                      "p": res.pvalues[res.fe_params.index].values})
    return t


def dissociation(d1, d2, name1, name2):
    a = prep(d1)[["patient", "stage", "y", "group", "age_c", "sex", "hours_c"]].assign(outcome=name1)
    b = prep(d2)[["patient", "stage", "y", "group", "age_c", "sex", "hours_c"]].assign(outcome=name2)
    for x in (a, b):
        x["z"] = (x.y - x.y.mean()) / x.y.std(ddof=1)
    long = pd.concat([a, b], ignore_index=True).dropna()
    long["stage"] = pd.Categorical(long.stage.astype(str), STAGES)
    long["outcome"] = pd.Categorical(long.outcome, [name1, name2])
    cov = "C(group, Sum) + age_c + C(sex, Sum) + hours_c"
    f_full = f"z ~ C(stage, Treatment('Wake')) * C(outcome) + {cov}"
    f_red = f"z ~ C(stage, Treatment('Wake')) + C(outcome) + {cov}"
    r_full = _fit(f_full, long, reml=False, re_formula="~C(outcome)")
    r_red = _fit(f_red, long, reml=False, re_formula="~C(outcome)")
    lr = 2 * (r_full.llf - r_red.llf)
    df = len(r_full.fe_params) - len(r_red.fe_params)
    # z-scored EMMs per outcome for the figure
    r_reml = _fit(f_full, long, reml=True, re_formula="~C(outcome)")
    names = list(r_reml.fe_params.index)
    beta, cv = r_reml.fe_params.values, r_reml.cov_params().loc[names, names].values
    emm = []
    for o in (name1, name2):
        for s in STAGES:
            v = np.zeros(len(names))
            v[names.index("Intercept")] = 1
            if s != "Wake":
                v[names.index(f"C(stage, Treatment('Wake'))[T.{s}]")] = 1
            if o == name2:
                v[names.index(f"C(outcome)[T.{name2}]")] = 1
                if s != "Wake":
                    v[names.index(f"C(stage, Treatment('Wake'))[T.{s}]:C(outcome)[T.{name2}]")] = 1
            est = v @ beta
            se = np.sqrt(v @ cv @ v)
            emm.append(dict(outcome=o, stage=s, emm=est, ci_low=est - 1.96 * se, ci_high=est + 1.96 * se))
    return dict(chi2=lr, df=df, p=ss.chi2.sf(lr, df), emm=pd.DataFrame(emm))


def fmt_contrast_row(con, contrast):
    r = con[con.contrast == contrast]
    if r.empty:
        return "–"
    r = r.iloc[0]
    return f"{r.estimate:+.2f} ({r.ci_low:+.2f} to {r.ci_high:+.2f}), p = {fmt_p(r.p_holm)}"


# ----------------------------------------------------------------------------
# 1. cohort, windows, coverage
# ----------------------------------------------------------------------------
def cohort_section():
    m = META.copy()
    RES["n_patients"] = len(m)
    RES["group_n"] = m.group.value_counts().reindex(GROUPS).astype(int).to_dict()
    rows = []
    for g in GROUPS + ["Overall"]:
        s = m if g == "Overall" else m[m.group == g]
        nights = NIGHT[NIGHT.patient.isin(s.patient)]
        dev = s.device.value_counts()
        rows.append({
            "Group": g, "N": len(s),
            "Male/female": f"{(s.sex == 'M').sum()}/{(s.sex == 'F').sum()}",
            "Age (years)": msd(s.age, 1), "BMI (kg/m²)": msd(s.bmi, 1),
            "AHI (events/h)": msd(s.ahi, 1) + (f" (n = {s.ahi.notna().sum()})" if s.ahi.isna().any() else ""),
            "Analysed window with signal (h)": msd(nights.window_h, 1),
            "Neurovent (ventricular)": int(dev.get("Neurovent", 0)),
            "Neurovent-P (parenchymal)": int(dev.get("Neurovent-P", 0)),
            "Neurovent-P-tel (parenchymal, telemetric)": int(dev.get("Neurovent-P-tel", 0)),
            "100-Hz recordings (pulse analysis)": int((s.rate_hz == 100).sum()),
        })
    t1 = pd.DataFrame(rows)
    tests = {}
    for c in ("age", "bmi", "ahi"):
        tests[c] = ss.kruskal(*[g[c].dropna() for _, g in m.groupby("group", observed=True)]).pvalue
    ct = pd.crosstab(m.group, m.sex)
    tests["sex"] = ss.chi2_contingency(ct)[1]
    tib = NIGHT.merge(m[["patient", "group"]], on="patient")
    tests["window_h"] = ss.kruskal(*[g.window_h for _, g in tib.groupby("group", observed=True)]).pvalue
    ctd = pd.crosstab(m.group, m.device)
    tests["device"] = ss.chi2_contingency(ctd)[1]
    t1.to_csv(OUT / "table1_demographics.csv", index=False)
    pd.Series(tests).to_csv(OUT / "table1_tests.csv")
    RES["table1_tests"] = tests
    RES["sex_overall"] = [int((m.sex == "M").sum()), int((m.sex == "F").sum())]
    RES["ahi_missing"] = m.loc[m.ahi.isna(), "patient"].tolist()
    RES["device_by_group"] = ctd.to_dict()
    RES["rate_by_group"] = pd.crosstab(m.group, m.rate_hz).to_dict()
    RES["device_counts"] = m.device.value_counts().to_dict()
    m[["patient", "group", "device", "rate_hz", "compartment"]].sort_values(["group", "patient"]).to_csv(
        OUT / "supp_table1_catheters.csv", index=False)

    n = NIGHT[NIGHT.patient.isin(m.patient)]
    RES["window"] = dict(window_h_mean=float(n.window_h.mean()), window_h_sd=float(n.window_h.std()),
                         window_h_min=float(n.window_h.min()), window_h_max=float(n.window_h.max()),
                         n_full_9h=int((n.window_h >= 8.99).sum()),
                         short=n.loc[n.window_h < 8.99, ["patient", "window_h"]].round(2).to_dict("records"),
                         rec_mean=float(n.duration_h.mean()))
    n[["patient", "start_clock_h", "window_start_s", "window_end_s", "window_h",
       "duration_h"]].to_csv(OUT / "night_windows.csv", index=False)

    # coverage (clean, recumbent, 22:00-07:00) and time per position
    cov_rows = []
    for w in ("night", "recording"):
        c = Q[(Q.window == w) & (Q.condition == "clean") & (Q.position == "All")]
        for s in STAGES:
            x = c[c.stage == s].set_index("patient").valid_s.reindex(m.patient).fillna(0) / 60
            cov_rows.append(dict(window=w, stage=s, total_h=x.sum() / 60, median_min=x.median(),
                                 q1=x.quantile(.25), q3=x.quantile(.75), max_min=x.max(),
                                 n_any=int((x > 0).sum()), n_60s=int((x >= 1).sum())))
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(OUT / "coverage.csv", index=False)
    RES["coverage"] = cov.to_dict("records")
    pt = PTIME[PTIME.patient.isin(m.patient)]
    pos = pt.groupby(["window", "stage", "position"]).minutes_scored.sum().div(60).unstack("position")
    pos.to_csv(OUT / "position_hours.csv")
    RES["position_hours_night"] = pos.loc["night"].round(2).to_dict("index")
    up = pt[pt.position == "Upright"].groupby(["window", "stage"]).minutes_scored.sum()
    tot = pt.groupby(["window", "stage"]).minutes_scored.sum()
    RES["upright_fraction"] = (up / tot).round(4).unstack("stage").to_dict("index")


# ----------------------------------------------------------------------------
# 2. stage analyses
# ----------------------------------------------------------------------------
def stage_section():
    primary = {}
    for o in OUTCOMES:
        d = cells(outcome=o)
        desc = descriptives(d)
        desc.to_csv(OUT / f"desc_{o}.csv", index=False)
        wil = wilcoxon_family(d)
        wil.to_csv(OUT / f"wilcoxon_{o}.csv", index=False)
        kw = kruskal_by_stage(d)
        kw.to_csv(OUT / f"kruskal_{o}.csv", index=False)
        mod = primary_model(d, label=o)
        mod["contrasts"].to_csv(OUT / f"emm_contrasts_{o}.csv", index=False)
        mod["emm"].to_csv(OUT / f"emm_{o}.csv", index=False)
        coef_table(mod["res"]).to_csv(OUT / f"model_coef_{o}.csv", index=False)
        lrt = interaction_lrt(d)
        primary[o] = dict(d=d, mod=mod)
        # per-patient stage of minimum (amplitude) / maximum (ICP)
        w = wide(d)
        extreme = (w.idxmin(axis=1) if o != "icp" else w.idxmax(axis=1)).value_counts()
        RES[o] = dict(
            n_by_stage=d.groupby("stage", observed=False).patient.nunique().to_dict(),
            desc=desc[desc.group == "All"].set_index("stage")[["n", "mean", "sd", "median", "q1", "q3"]].round(3).to_dict("index"),
            wilcoxon=wil.round(4).to_dict("records"),
            kruskal=kw.round(4).to_dict("records"),
            emm=mod["emm"].round(3).to_dict("records"),
            contrasts=mod["contrasts"].round(4).to_dict("records"),
            hours_coef=coef_table(mod["res"]).set_index("term").loc["hours_c"].round(4).to_dict(),
            interaction=lrt, n_patients=mod["n_patients"], n_cells=mod["n_cells"],
            extreme_stage_counts=extreme.to_dict(),
            n_patients_all_stages=int(w.dropna().shape[0]),
        )
        print(f"== {o}: n={mod['n_patients']} cells={mod['n_cells']} LRT p={lrt['p']:.3f}")
        print(mod["contrasts"][["contrast", "estimate", "ci_low", "ci_high", "p_holm"]].round(3).to_string(index=False))
        print(wil[["contrast", "n", "median_diff", "median_pct", "p_holm"]].round(3).to_string(index=False))

    # group ordering by stage (ICP)
    desc = pd.read_csv(OUT / "desc_icp.csv")
    order = {s: desc[(desc.stage == s) & (desc.group != "All")].sort_values("mean", ascending=False).group.tolist()
             for s in STAGES}
    RES["icp"]["group_order_by_stage"] = order

    # dissociation models
    diss = {}
    for (a, b) in (("icp", "slow"), ("slow", "mwa"), ("icp", "mwa")):
        da, db = primary[a]["d"], primary[b]["d"]
        common = set(da.patient) & set(db.patient)
        da, db = da[da.patient.isin(common)], db[db.patient.isin(common)]
        r = dissociation(da, db, a, b)
        r["n_patients"] = len(common)
        r["emm"].to_csv(OUT / f"dissociation_emm_{a}_{b}.csv", index=False)
        diss[f"{a}_vs_{b}"] = {k: v for k, v in r.items() if k != "emm"}
        print(f"dissociation {a} vs {b}: chi2={r['chi2']:.2f} df={r['df']} p={r['p']:.2g}")
    RES["dissociation"] = diss
    return primary


# ----------------------------------------------------------------------------
# 3. sensitivity analyses
# ----------------------------------------------------------------------------
def sensitivity_section():
    rows = []

    def add(label, outcome, d, **kw):
        try:
            mod = primary_model(d, **kw)
            con = mod["contrasts"]
            row = dict(analysis=label, outcome=outcome, n_patients=mod["n_patients"], n_cells=mod["n_cells"])
            for c in ("N1 vs Wake", "N2 vs Wake", "N3 vs Wake", "REM vs Wake", "REM vs N2"):
                r = con[con.contrast == c]
                if len(r):
                    r = r.iloc[0]
                    row[c] = r.estimate
                    row[c + " lo"] = r.ci_low
                    row[c + " hi"] = r.ci_high
                    row[c + " p"] = r.p_holm
            if kw.get("extra"):
                ct = coef_table(mod["res"])
                ct = ct[ct.term.str.contains(kw["extra"].split("(")[-1].split(",")[0].split(")")[0], regex=False)]
                row["extra_terms"] = "; ".join(f"{t}: {e:+.2f} (p = {fmt_p(p)})" for t, e, p in zip(ct.term, ct.estimate, ct.p))
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(analysis=label, outcome=outcome, error=str(exc)[:200]))

    for o in ("icp", "slow", "mwa"):
        base = cells(outcome=o)
        add("Primary", o, base)
        add("Without time of night", o, base, hours=False)
        add("+ AHI", o, base.dropna(subset=["ahi"]), extra="ahi")
        add("+ ICP device", o, base.dropna(subset=["device"]), extra="C(device)")
        for dev in ("Neurovent", "Neurovent-P", "Neurovent-P-tel"):
            sub = base[base.device == dev]
            if sub.empty:
                continue
            add(f"Within device: {dev} only", o, sub, group=sub.group.nunique() > 1, age_sex=True)
        add("Supine only", o, cells(outcome=o, position="Supine"))
        posd = cells(outcome=o, position=["Supine", "Prone", "Right", "Left"])
        add("Position-specific cells + position", o, posd, extra="C(position)")
        add("Whole recording instead of 22:00–07:00", o, cells(outcome=o, window="recording"))
        add("Respiratory events included", o, cells(outcome=o, condition="all"))
        add("Minimum 30 s per stage", o, cells(outcome=o, min_s=30))
        add("Minimum 5 min per stage", o, cells(outcome=o, min_s=300))
        # patient 50: the comparison patient investigated for headache (no aneurysm)
        add("Comparison group: 4 aneurysm patients", o, base[base.patient != "50"])
        add("100-Hz (cabled) recordings only", o, cells(outcome=o, rate=100))
        add("Hydrocephalus + IIH only (comparison group excluded)", o, base[base.group != "Comparison"])
        if o == "icp":
            add("Median ICP instead of trimmed mean", o, cells(outcome="median"))
        if o == "slow":
            for col, lab in (("slow_bandpower_amp", "Band power 0.008–0.05 Hz (amplitude-equivalent)"),
                             ("slow_amp_median", "Median instead of mean Hilbert amplitude"),
                             ("slow_amp_bw", "Lundberg B-wave band 0.0083–0.033 Hz"),
                             ("env_lp005", "Peak envelope on 0.05 Hz low-passed signal"),
                             ("env_amplitude", "Original unfiltered peak envelope")):
                dd = cells(outcome=col)
                dd = dd[dd.slow_valid_s >= 60] if col.startswith("slow") else dd
                add(lab, o, dd)
        if o == "mwa":
            add("Frequency-domain pulse amplitude", o, cells(outcome="amp_pulse_mean"))
            add("All 39 recordings incl. 5-Hz telemetric (biased low)", o, cells(outcome=o, rate="all"))
            add("All 39 recordings + sampling rate", o, cells(outcome=o, rate="all"), extra="C(rate_hz)")
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "sensitivity.csv", index=False)
    RES["sensitivity"] = s.round(4).to_dict("records")
    print(s[["analysis", "outcome", "n_patients", "N2 vs Wake", "N2 vs Wake p", "REM vs Wake", "REM vs Wake p"]].round(3).to_string())

    # device within comparison group, device x stage descriptive
    b = cells(outcome="slow")
    RES["slow_by_device_stage"] = b.groupby(["device", "stage"], observed=True).y.agg(["count", "mean", "std"]).round(2).reset_index().to_dict("records")

    # amplitude validation: correlation between definitions (patient x stage cells)
    d = cells(outcome="slow")
    val = {}
    for col in ("slow_bandpower_amp", "slow_amp_bw", "env_lp005", "env_amplitude", "mwa_mean"):
        ok = d[["slow_amp", col]].dropna()
        val[col] = dict(r=float(ss.pearsonr(ok.slow_amp, ok[col])[0]),
                        rho=float(ss.spearmanr(ok.slow_amp, ok[col])[0]), n=len(ok),
                        ratio_median=float((ok[col] / ok.slow_amp).median()))
        # within-patient correlation of stage profiles
        wz = d.pivot_table(index="patient", columns="stage", values=col, observed=False)
        wa = d.pivot_table(index="patient", columns="stage", values="slow_amp", observed=False)
        rs = []
        for p in wz.index:
            x, y = wa.loc[p], wz.loc[p]
            ok2 = x.notna() & y.notna()
            if ok2.sum() >= 3:
                rs.append(ss.pearsonr(x[ok2], y[ok2])[0])
        val[col]["within_patient_r_median"] = float(np.nanmedian(rs))
    RES["amplitude_validation"] = val
    # ratio of the unfiltered peak envelope to the filtered amplitude, by stage
    RES["old_over_new_ratio_by_stage"] = (d.env_amplitude / d.slow_amp).groupby(d.stage, observed=False).median().round(2).to_dict()


def main():
    cohort_section()
    stage_section()
    sensitivity_section()
    RES["software"] = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                           scipy=__import__("scipy").__version__, statsmodels=sm.__version__)
    (OUT / "results.json").write_text(json.dumps(RES, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("written", OUT / "results.json")


if __name__ == "__main__":
    main()
