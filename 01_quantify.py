#!/usr/bin/env python3
"""
Step 1: per-recording quantification.

For every recording listed in recordings.csv: load ICP, hypnogram, body
position and scored events; set the 22:00-07:00 analysis window; and compute
the stage x position cells (icp_psg.quantify). Writes, under $ICP_OUTPUT
(default ./output):

    per_patient/quant_<id>.parquet, ptime_<id>.parquet, night_<id>.json
    quantification.parquet, position_time.parquet, night_windows.csv   (--collate)
    example_trace.npz                                                   (--example)

Usage
    python scripts/01_quantify.py --patient 1 2 3     (or --all)
    python scripts/01_quantify.py --collate
    python scripts/01_quantify.py --example
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from icp_psg import config as cfg                      # noqa: E402
from icp_psg import recording as recmod                # noqa: E402
from icp_psg.quantify import quantify_recording        # noqa: E402
from icp_psg.signal_utils import peak_envelope         # noqa: E402
from icp_psg.slow import slow_measures                 # noqa: E402

OUT = Path(os.environ.get("ICP_OUTPUT", ROOT / "output"))
PP = OUT / "per_patient"
#: Optional per-recording ICP replacement files (<id>.npz with array "icp" on the
#: export's 256-Hz grid). If a file exists it is used instead of the export channel.
CORRECTED = Path(os.environ.get("ICP_CORRECTED_DIR", cfg.DATA_ROOT / "icp_corrected"))
RECORDINGS = pd.read_csv(ROOT / "recordings.csv", dtype=str).fillna("").set_index("patient")
EXAMPLE_PATIENT = "13"
_export_loader = recmod.load_domino_channel


def raw_dirs(pid: str) -> list:
    """Search folders for one recording. Two recordings have two exported file
    sets; recordings.csv names the set that was analysed, which is linked into
    a private folder so that only that set is found."""
    fileset = RECORDINGS.loc[pid, "file_set"]
    if not fileset:
        return list(cfg.RAW_DIRS)
    d = OUT / "_file_sets" / pid
    d.mkdir(parents=True, exist_ok=True)
    for kind in ("sig", "hyp", "apnea", "body", "pos"):
        for raw in cfg.RAW_DIRS:
            hits = list(Path(raw).rglob(f"ICP-PSG {pid}{fileset}{kind}.mat"))
            if hits:
                link = d / f"ICP-PSG {pid}_{kind}.mat"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(hits[0])
                break
    return [d]


def use_corrected_icp(pid: str) -> bool:
    f = CORRECTED / f"{pid}.npz"
    if not f.exists():
        recmod.load_domino_channel = _export_loader
        return False
    icp = np.load(f)["icp"].astype(float)

    def loader(path, channel):
        raw, header = _export_loader(path, channel)
        if icp.size != raw.size:
            raise RuntimeError(f"{f.name}: length {icp.size} != export length {raw.size}")
        return icp, header

    recmod.load_domino_channel = loader
    return True


def load(pid: str):
    corrected = use_corrected_icp(pid)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rec = recmod.load_recording(pid, raw_dir=raw_dirs(pid), channel=int(RECORDINGS.loc[pid, "icp_channel"]))
    return rec, corrected, [str(x.message) for x in w]


def run_patient(pid: str) -> None:
    t0 = time.time()
    rec, corrected, warns = load(pid)
    night = dict(rec.meta["night"])
    night.update(patient=pid, channel=rec.meta["channel"], corrected_icp=corrected,
                 leading_offset=rec.meta["leading_offset"], duration_h=rec.duration_h,
                 valid_fraction=float(np.isfinite(rec.signal).mean()), warnings=warns)
    (PP / f"night_{pid}.json").write_text(json.dumps(night, indent=1, default=float))
    q, pt = quantify_recording(rec, replace(cfg.QUANT, min_seconds=30.0))
    q.to_parquet(PP / f"quant_{pid}.parquet", index=False)
    pt.to_parquet(PP / f"ptime_{pid}.parquet", index=False)
    print(f"[{pid}] {rec.duration_h:.1f} h, window {night['window_start_s'] / 3600:.2f}-"
          f"{night['window_end_s'] / 3600:.2f} h, {time.time() - t0:.0f} s", flush=True)


def collate() -> None:
    for pattern, name in (("quant_*.parquet", "quantification.parquet"),
                          ("ptime_*.parquet", "position_time.parquet")):
        files = sorted(PP.glob(pattern))
        pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(OUT / name, index=False)
    nights = [json.loads(f.read_text()) for f in sorted(PP.glob("night_*.json"))]
    pd.DataFrame(nights).drop(columns=["warnings"], errors="ignore").to_csv(OUT / "night_windows.csv", index=False)
    print("collated", len(nights), "recordings")


def example(pid: str = EXAMPLE_PATIENT) -> None:
    """Two representative 10-min stretches (wake and N2) for Supplementary Figure 1:
    raw ICP at 32 Hz, band-passed signal, Hilbert amplitude and unfiltered peak
    envelope at 4 Hz. Candidates every 30 s inside the window; stretches whose raw
    excursion exceeds 6 x their IQR are skipped; the one whose mean slow amplitude
    is closest to the stage median is chosen."""
    rec, _, _ = load(pid)
    fs = rec.fs
    d = slow_measures(rec.signal, fs)
    up, lo = peak_envelope(rec.signal, cfg.QUANT.envelope_window)
    win = rec.window_mask()
    out, L = {}, 10 * 60 * fs
    for st in ("Wake", "N2"):
        m = (rec.stage == st) & win & np.isfinite(rec.signal) & np.isfinite(d["slow_amp"])
        cs = np.concatenate(([0], np.cumsum(m)))
        starts = np.flatnonzero((cs[L:] - cs[:-L]) == L)
        if starts.size == 0:
            continue
        med_amp = np.nanmedian(d["slow_amp"][m])
        best, best_score = None, np.inf
        for a0 in starts[:: 30 * fs]:
            seg = rec.signal[a0:a0 + L]
            q1, q3 = np.nanpercentile(seg, [25, 75])
            if np.nanmax(np.abs(seg - np.nanmedian(seg))) > 6 * (q3 - q1):
                continue
            score = abs(np.nanmean(d["slow_amp"][a0:a0 + L]) - med_amp)
            if score < best_score:
                best, best_score = int(a0), score
        a = best if best is not None else int(starts[starts.size // 2])
        sl = slice(a, a + L)
        out[f"{st}_raw32"] = rec.signal[sl][::8].astype(np.float32)
        for k in ("slow_amp", "slow_bp"):
            out[f"{st}_{k}"] = d[k][sl][::64]
        out[f"{st}_env_up"] = up[sl][::64].astype(np.float32)
        out[f"{st}_env_lo"] = lo[sl][::64].astype(np.float32)
        out[f"{st}_start_s"] = a / fs
    np.savez_compressed(OUT / "example_trace.npz", **out)
    print("example trace", pid)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--collate", action="store_true")
    ap.add_argument("--example", action="store_true")
    a = ap.parse_args()
    PP.mkdir(parents=True, exist_ok=True)
    for p in (list(RECORDINGS.index) if a.all else a.patient):
        run_patient(p)
    if a.collate:
        collate()
    if a.example:
        example()
