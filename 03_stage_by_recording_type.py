#!/usr/bin/env python3
"""
Step 3: does the stage profile differ between telemetric (5 Hz) and cabled
(100 Hz) recordings? Likelihood-ratio test (ML fits) of a stage x recording-type
interaction added to the primary model. Run after 02_stats.py.

Output: $ICP_OUTPUT/stats/stage_by_recording_type.csv
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
from scipy import stats as ss

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("st", ROOT / "scripts" / "02_stats.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)

rows = []
for outcome in ("icp", "slow"):
    d = st.prep(st.cells(outcome=outcome)).dropna(subset=["y", "age", "sex", "hours_c"])
    d["telemetric"] = (d.rate_hz == 5).astype(int)
    base = st.rhs("")
    full = st._fit("y ~ " + base + " + C(telemetric) + C(stage, Treatment('Wake')):C(telemetric)", d, reml=False)
    reduced = st._fit("y ~ " + base + " + C(telemetric)", d, reml=False)
    chi2 = 2 * (full.llf - reduced.llf)
    df = len(full.fe_params) - len(reduced.fe_params)
    rows.append(dict(outcome=outcome, chi2=chi2, df=df, p=ss.chi2.sf(chi2, df)))
out = pd.DataFrame(rows)
out.to_csv(st.OUT / "stage_by_recording_type.csv", index=False)
print(out.round(4).to_string(index=False))
