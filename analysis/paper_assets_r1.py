"""Manuscript numbers and tables added in the first revision.

Called from ``analysis.paper_assets.main``. Every macro is new (a name that already exists raises an
error), so the numbers of the submitted manuscript are not altered by this module.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.common import load_combined
from analysis.paper_assets import COND, COND_LABEL, COND_ORDER, DEV, DEV_LABEL, Macros, num, write_table
from analysis.revision import compare_runs
from analysis.timing_error import cache_timing_errors, delay_drift_summary, offset_borrowing_summary

METRIC_NAMES = {"sdnn": "Sdnn", "rmssd": "Rmssd", "sd1": "SdOne", "sd2": "SdTwo", "hf_power": "Hf", "lf_power": "Lf"}


class _New:
    """Adds macros and refuses to overwrite an existing one."""

    def __init__(self, macros: Macros) -> None:
        self.macros = macros

    def add(self, name: str, value, digits: int | None = 2, signed: bool = False) -> None:
        if "num" + name in self.macros.items:
            raise KeyError(f"macro num{name} already exists")
        self.macros.add(name, value, digits, signed)


def _all(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["split"] == "all"]


def yield_macros(m: _New, tables: dict) -> None:
    y = _all(tables["yield"]).set_index(["device", "condition"])
    for dev, c in DEV.items():
        for cond in COND_ORDER:
            r, k = y.loc[(dev, cond)], COND[cond]
            m.add(f"{c}YieldLo{k}", r["yield_ci_low"], 0)
            m.add(f"{c}YieldHi{k}", r["yield_ci_high"], 0)
            m.add(f"{c}YieldPpMedian{k}", r["pp_median"], 0)
            m.add(f"{c}YieldPpLow{k}", r["pp_q25"], 0)
            m.add(f"{c}YieldPpHigh{k}", r["pp_q75"], 0)
            m.add(f"{c}YieldPpNone{k}", int(r["n_pp_none"]), None)
            m.add(f"{c}YieldPpAny{k}", int(r["n_pp_any"]), None)
            m.add(f"{c}YieldPpAll{k}", int(r["n_pp_all"]), None)
    m.add("YieldZeroBound", y.loc[("E4", "locomotion"), "any_upper95_pct"], 0)


def window_macros(m: _New, tables: dict) -> None:
    w = _all(tables["window_agreement"])
    w = w[w["condition"] == "rest"].set_index(["device", "metric"])
    for dev, c in DEV.items():
        for metric, name in METRIC_NAMES.items():
            r = w.loc[(dev, metric)]
            m.add(f"{c}Within{name}Rest", r["within_pct"], 0)
            m.add(f"{c}Within{name}LoRest", r["within_ci_low"], 0)
            m.add(f"{c}Within{name}HiRest", r["within_ci_high"], 0)


def sync_macros(m: _New, tables: dict, cache: dict, df: pd.DataFrame) -> None:
    from src.sync import ENVELOPE_HZ

    s = _all(tables["sync_support"]).set_index(["device", "condition"])
    m.add("SyncResolution", 1.0 / ENVELOPE_HZ, 1)
    m.add("SyncResolutionMs", 1000.0 / ENVELOPE_HZ, 0)
    drift = delay_drift_summary(cache, df).set_index("device")
    borrowing = offset_borrowing_summary(cache, df[df["device"].isin(DEV)]).set_index("device")
    m.add("BorrowFarMinutes", borrowing["far_min"].iloc[0], 0)
    for dev, c in DEV.items():
        for cond in COND_ORDER:
            m.add(f"{c}SyncOwn{COND[cond]}", s.loc[(dev, cond), "own_pct"], 0)
            m.add(f"{c}SyncBorrowed{COND[cond]}", s.loc[(dev, cond), "borrowed_pct"], 0)
        rest_row = s.loc[(dev, "rest")]
        m.add(f"{c}DelayFarRest", int(rest_row["n_delay_over_250ms"]), None)
        m.add(f"{c}TimingNearRest", rest_row["timing_sd_near_median"], 1)
        m.add(f"{c}TimingFarRest", rest_row["timing_sd_far_median"], 1)
        m.add(f"{c}IbiNearRest", rest_row["ibi_mae_near_median"], 1)
        m.add(f"{c}IbiFarRest", rest_row["ibi_mae_far_median"], 1)
        m.add(f"{c}SyncFOneOwnRest", s.loc[(dev, "rest"), "f1_own_median"], 1)
        m.add(f"{c}SyncFOneBorrowedRest", s.loc[(dev, "rest"), "f1_borrowed_median"], 1)
        every = s.loc[(dev, "all")]
        m.add(f"{c}DelayWindows", int(every["n_windows"]), None)
        m.add(f"{c}DelayWithinHundred", every["delay_within_100ms_pct"], 0)
        m.add(f"{c}DelayFar", int(every["n_delay_over_250ms"]), None)
        m.add(f"{c}DelayFarFOne", every["f1_delay_over_250ms_median"], 1)
        m.add(f"{c}DelayAtLimit", int(every["n_delay_at_search_limit"]), None)
        g = drift.loc[dev]
        m.add(f"{c}DriftRest", g["abs_slope_median"], 1)
        m.add(f"{c}DriftWindowRest", g["drift_in_window_median_ms"], 0)
        # the same drift relative to elapsed time (1 ms per minute = 16.7 parts per million)
        m.add(f"{c}DriftPpm", g["abs_slope_median"] / 60000.0 * 1e6, 0)
        m.add(f"{c}DriftSameSign", int(g["n_consistent_sign"]), None)
        m.add(f"{c}DriftParticipants", int(g["n_participants"]), None)
        m.add(f"{c}DriftHour", g["drift_s_per_hour"], 1)
        m.add(f"{c}DriftPositive", int(g["n_positive"]), None)
        # minutes until the delay would leave the search range of the delay estimate (see delay_drift_summary)
        m.add(f"{c}DriftLimitMinutes", g["minutes_to_limit_median"], 0)
        # why the limit is reached that early: the delay is not centred in the search range
        m.add(f"{c}DriftDelay", g["delay_median_ms"], 0, signed=True)
        m.add(f"{c}DriftMargin", g["margin_median_ms"], 0)
        m.add(f"{c}DriftCentredHours", g["hours_to_limit_centred"], 0)
        b = borrowing.loc[dev]
        m.add(f"{c}BorrowMaxMinutes", b["distance_max_min"], 0)
        m.add(f"{c}BorrowFar", int(b["n_far"]), None)
        m.add(f"{c}BorrowFarParticipants", int(b["n_participants_far"]), None)
        m.add(f"{c}BorrowFarFOne", b["f1_far_median"], 1)
        m.add(f"{c}BorrowFarDelayDev", b["delay_dev_far_max"], 0)
        m.add(f"{c}StretchMaxMinutes", b["longest_stretch_max_min"], 0)
    step = _all(tables["clock_step"]).set_index("device").loc["GalaxyWatch"]
    m.add("GStepSize", step["step_s"], 1)
    m.add("GStepFOneBefore", step["f1_before"], 0)
    m.add("GStepFOneAfter", step["f1_after"], 0)


def vendor_macros(m: _New, tables: dict) -> None:
    v = _all(tables["vendor_hr"]).set_index(["device", "condition"])
    for dev, c in DEV.items():
        for cond in COND_ORDER:
            r, k = v.loc[(dev, cond)], COND[cond]
            m.add(f"{c}PipeHrMedian{k}", r["pipeline_median_ae"], 2)
            m.add(f"{c}DevIbiPerBeat{k}", r["vendor_ibi_per_beat_median"], 2)
            m.add(f"{c}DevIbiNone{k}", r["vendor_ibi_none_pct"], 0)
            for key, name in (("ibi", "Ibi"), ("hr", "Out")):
                m.add(f"{c}Dev{name}N{k}", int(r[f"n_{key}"]), None)
                m.add(f"{c}Dev{name}Mae{k}", r[f"vendor_{key}_mae"], 2)
                m.add(f"{c}Dev{name}Median{k}", r[f"vendor_{key}_median_ae"], 2)
                m.add(f"{c}PipeOn{name}Mae{k}", r[f"pipeline_mae_{key}_windows"], 2)
                m.add(f"{c}PipeOn{name}Median{k}", r[f"pipeline_median_ae_{key}_windows"], 2)
    locomotion = v.xs("locomotion", level="condition")
    m.add("VendorLocoRegistered", int(locomotion["n_ibi_registered"].sum()), None)
    m.add("VendorLocoWindows", int(locomotion["n_windows_all"].sum()), None)


def level_macros(m: _New, tables: dict, cache: dict, df: pd.DataFrame) -> None:
    """RMSSD ratio against the ECG RMSSD level, with the prediction of the timing-error model."""
    level = _all(tables["hrv_level"]).set_index("device")
    t = cache_timing_errors(cache, df)
    t = t[(t["condition"] == "rest") & (t["n_beats"] >= 30) & (t["n_segments"].fillna(0) > 0)]
    for dev, c in DEV.items():
        r = level.loc[dev]
        g = t[t["device"] == dev]
        eps, sigma = float(g["eps_rmssd_ms"].median()), float(g["sigma_ms"].median())
        ecg = float(g.dropna(subset=["rmssd", "ecg_rmssd"])["ecg_rmssd"].median())
        m.add(f"{c}LevelN", int(r["n"]), None)
        m.add(f"{c}LevelRho", r["rho"], 2)
        m.add(f"{c}LevelRhoLo", r["rho_ci_low"], 2)
        m.add(f"{c}LevelRhoHi", r["rho_ci_high"], 2)
        m.add(f"{c}LevelRhoGm", r["rho_gm"], 2)
        m.add(f"{c}LevelRhoGmLo", r["rho_gm_ci_low"], 2)
        m.add(f"{c}LevelRhoGmHi", r["rho_gm_ci_high"], 2)
        for part, name in (("low", "Low"), ("mid", "Mid"), ("high", "High")):
            m.add(f"{c}LevelEcg{name}", r[f"ecg_rmssd_{part}"], 0)
            m.add(f"{c}LevelRatio{name}", r[f"ratio_{part}"], 2)
            m.add(f"{c}LevelPred{name}", np.sqrt(1.0 + eps ** 2 / r[f"ecg_rmssd_{part}"] ** 2), 2)
        # worked example: error of the successive differences if the timing errors were independent
        m.add(f"{c}ErrWhiteEps", np.sqrt(6.0) * sigma, 1)
        m.add(f"{c}ErrWhiteRatio", np.sqrt(1.0 + 6.0 * sigma ** 2 / ecg ** 2), 2)


def evaluation_macros(m: _New, df: pd.DataFrame, devfixed: pd.DataFrame, results_dir: str, config: dict) -> None:
    """Leave-one-subject-out run against the run whose priority is derived on the development participants."""
    from run_method_selection import derive_priority, priority_differences, summarise_scores

    ppg_a, ppg_b = df[df["device"].isin(DEV)], devfixed[devfixed["device"].isin(DEV)]
    diff = compare_runs(ppg_a, ppg_b)
    m.add("DevfixWindows", int(len(ppg_a)), None)
    m.add("DevfixDiff", int(len(diff)), None)
    m.add("DevfixDiffTest", int((diff["split_a"] == "test").sum()), None)
    m.add("DevfixDiffDev", int((diff["split_a"] == "dev").sum()), None)
    m.add("DevfixDiffRest", int((diff["condition_a"] == "rest").sum()), None)
    m.add("DevfixDiffAccepted", int(((diff["n_segments_a"].fillna(0) > 0) | (diff["n_segments_b"].fillna(0) > 0)).sum()), None)
    test = diff[diff["split_a"] == "test"]
    m.add("DevfixFOneLosoTest", test["f1_vs_ecg_a"].median(), 1)
    m.add("DevfixFOneFixedTest", test["f1_vs_ecg_b"].median(), 1)
    m.add("DevfixHrLosoTest", test["hr_error_vs_ecg_a"].mean(), 1)
    m.add("DevfixHrFixedTest", test["hr_error_vs_ecg_b"].mean(), 1)

    configured = config["detection"]["priority"]
    dev_scores = pd.read_csv(os.path.join(results_dir, "method_selection.csv"))
    all_scores = pd.read_csv(os.path.join(results_dir, "method_selection_all.csv"))
    summary = summarise_scores(dev_scores)
    cells = priority_differences(derive_priority(summary, configured), configured)
    m.add("DevfixCells", 6, None)
    m.add("DevfixCellsSame", 6 - len(cells), None)
    if len(cells) != 1:
        raise ValueError(f"expected exactly one differing priority cell, found {cells}")
    cell = summary[(summary["device"] == cells[0]["device"]) & (summary["motion_level"] == cells[0]["motion_level"])]
    ranked = cell.sort_values("f1", ascending=False)
    m.add("DevfixCellN", int(ranked["n"].iloc[0]), None)
    m.add("DevfixCellFOneFirst", ranked["f1"].iloc[0], 2)
    m.add("DevfixCellFOneSecond", ranked["f1"].iloc[1], 2)
    every = summarise_scores(all_scores)
    every = every[(every["device"] == cells[0]["device"]) & (every["motion_level"] == cells[0]["motion_level"])]
    every = every.set_index("method")["f1"]
    m.add("DevfixCellFOneAllConfigured", every[cells[0]["configured"][0]], 2)
    m.add("DevfixCellFOneAllOther", every[cells[0]["derived"][0]], 2)
    # leave-one-subject-out folds whose first-ranked detectors all equal the configured ones
    same = 0
    participants = sorted(all_scores["participant"].unique())
    for p in participants:
        fold = derive_priority(summarise_scores(all_scores[all_scores["participant"] != p]), configured)
        same += not any(c["first_differs"] for c in priority_differences(fold, configured))
    m.add("LosoFolds", len(participants), None)
    m.add("LosoFoldsSame", int(same), None)


def motion_class_macros(m: _New, df: pd.DataFrame, devfixed: pd.DataFrame) -> None:
    """Link between the motion class of the priority table and the activities, for the Galaxy Watch.

    The manuscript states that the moderate-motion class of the watch consists of walking windows only, that
    jogging and running are classified as severe, and that these moderate-motion windows are exactly the
    windows in which the two evaluation modes differ. Each statement is checked here, so that the text
    cannot silently become wrong when the data or the thresholds change.
    """
    watch = df[df["device"] == "GalaxyWatch"]
    activity, motion = watch["activity"].astype(str), watch["motion_level"].astype(str)
    moderate = watch[motion == "moderate"]
    if not (moderate["activity"].astype(str) == "walking").all():
        raise ValueError("moderate-motion windows of the Galaxy Watch are not all walking windows")
    if not (motion[activity.isin(["jogging", "running"])] == "severe").all():
        raise ValueError("jogging/running windows of the Galaxy Watch are not all classified as severe")
    keys = ["participant", "device", "activity"]
    differing = compare_runs(df[df["device"].isin(DEV)], devfixed[devfixed["device"].isin(DEV)])
    if set(map(tuple, differing[keys].astype(str).to_numpy())) != set(map(tuple, moderate[keys].astype(str).to_numpy())):
        raise ValueError("windows that differ between the evaluation modes are not the moderate-motion windows "
                         "of the Galaxy Watch")
    m.add("GModerateWindows", int(len(moderate)), None)
    m.add("GWalkingWindows", int((activity == "walking").sum()), None)


def table_test_devfixed(out: str, devfixed: pd.DataFrame, tables: dict) -> None:
    """Test participants with the detector priority derived on the development participants only."""
    ppg = devfixed[devfixed["device"].isin(DEV) & (devfixed["split"] == "test")]
    hr = tables["hr_agreement"].query("split == 'test'").set_index(["device", "condition"])
    hrv = tables["hrv_agreement"].query("split == 'test' and metric == 'rmssd'").set_index(["device", "condition"])
    rows = []
    for dev in DEV:
        for cond in COND_ORDER:
            g = ppg[(ppg["device"] == dev) & (ppg["condition"] == cond)]
            if g.empty:
                continue
            accepted = g["n_segments"].fillna(0) > 0
            ratio = "--"
            if (dev, cond) in hrv.index and hrv.loc[(dev, cond), "n"] >= 5:
                ratio = f"{num(hrv.loc[(dev, cond), 'ratio'])} ({int(hrv.loc[(dev, cond), 'n'])})"
            rows.append([DEV_LABEL[dev] if cond == COND_ORDER[0] else "", COND_LABEL[cond], str(len(g)),
                         num(g["f1_vs_ecg"].median(), 1), num(g["beat_ibi_mae_vs_ecg"].median(), 1),
                         num(hr.loc[(dev, cond), "mae_bpm"]) if (dev, cond) in hr.index else "--",
                         f"{num(100 * accepted.mean(), 0)} ({int(accepted.sum())})", ratio])
    write_table(out, "llrrrrrr",
                ["Device", "Condition", "$n$", "Beat F1", "IBI MAE", "HR MAE", "HRV yield", "RMSSD ratio"],
                rows, midrules=[len(rows) // 2],
                header2=["", "", "", "(\\%)", "(ms)", "(bpm)", "(\\%) (windows)", "(windows)"], colsep_pt=4)


def revision_assets(macros: Macros, df: pd.DataFrame, tables: dict, cache: dict, results_dir: str,
                    out: str, config: dict) -> None:
    """Add the revision macros to *macros* and write the revision tables to *out*."""
    from analysis.paper_assets import table_consistency

    m = _New(macros)
    yield_macros(m, tables)
    window_macros(m, tables)
    sync_macros(m, tables, cache, df)
    vendor_macros(m, tables)
    level_macros(m, tables, cache, df)
    devfixed_dir = os.path.join(results_dir, "devfixed")
    devfixed = load_combined(os.path.join(devfixed_dir, "combined_results.csv"))
    dtables = {n[:-4]: pd.read_csv(os.path.join(devfixed_dir, "tables", n))
               for n in os.listdir(os.path.join(devfixed_dir, "tables")) if n.endswith(".csv")}
    evaluation_macros(m, df, devfixed, results_dir, config)
    motion_class_macros(m, df, devfixed)
    table_consistency(os.path.join(out, "tab_consistency.tex"), devfixed, dtables)
    table_test_devfixed(os.path.join(out, "tab_test_devfixed.tex"), devfixed, dtables)
