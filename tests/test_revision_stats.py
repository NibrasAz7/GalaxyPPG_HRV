"""Tests for the additional cohort statistics of the first revision (``analysis.revision``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.revision import (
    compare_runs,
    hrv_level_table,
    sync_support_table,
    vendor_hr_table,
    window_agreement_table,
    yield_table,
    zero_event_upper_bound,
)


def _cohort(n_participants: int = 10, windows: int = 4, condition: str = "rest") -> pd.DataFrame:
    """Synthetic cohort table: one device, *windows* windows per participant."""
    rows = []
    for p in range(n_participants):
        for w in range(windows):
            rows.append({"participant": f"P{p:02d}", "device": "E4", "activity": f"a{w}", "condition": condition,
                         "n_segments": 1.0, "f1_vs_ecg": 95.0, "lag_ms": 600.0, "clock_offset_source": "local",
                         "hr_error_vs_ecg": 1.0, "ecg_hr": 70.0, "device_hr": 72.0, "vendor_hr_error_vs_ecg": 0.5,
                         "rmssd": 30.0, "ecg_rmssd": 30.0, "sdnn": 40.0, "ecg_sdnn": 40.0,
                         "method_used": "neurokit2"})
    return pd.DataFrame(rows)


def test_zero_event_bound_is_the_exact_binomial_bound():
    # 0 of 23 participants: (1 - p)^23 = 0.05  ->  p = 12.2 %
    assert zero_event_upper_bound(23) == pytest.approx(0.1221, abs=1e-4)
    assert (1 - zero_event_upper_bound(23)) ** 23 == pytest.approx(0.05)
    assert zero_event_upper_bound(10) > zero_event_upper_bound(100)


def test_yield_counts_windows_and_summarises_participants():
    df = _cohort()
    # participants 0-4 lose every window, participant 5 loses half, 6-9 keep all: 18 of 40 accepted
    df.loc[df.participant.isin([f"P{p:02d}" for p in range(5)]), "n_segments"] = 0.0
    df.loc[(df.participant == "P05") & df.activity.isin(["a0", "a1"]), "n_segments"] = np.nan
    row = yield_table(df).iloc[0]
    assert (row.n_windows, row.n_accepted, row.n_participants) == (40, 18, 10)
    assert row.yield_pct == pytest.approx(45.0)
    assert row.yield_ci_low < 45.0 < row.yield_ci_high
    assert (row.n_pp_none, row.n_pp_all, row.n_pp_any) == (5, 4, 5)
    assert row.pp_median == pytest.approx(25.0)
    assert np.isnan(row.any_upper95_pct)


def test_zero_yield_reports_the_participant_level_bound_instead_of_a_degenerate_interval():
    df = _cohort(n_participants=23).assign(n_segments=0.0)
    row = yield_table(df).iloc[0]
    assert row.yield_pct == 0.0 and row.yield_ci_high == 0.0
    assert row.any_upper95_pct == pytest.approx(12.21, abs=0.01)


def test_window_agreement_uses_the_log_ratio_bound_and_only_accepted_windows():
    df = _cohort(n_participants=10, windows=4)
    # ratio 1.10 is inside |ln r| <= 0.10 (ln 1.10 = 0.0953), ratio 1.12 is outside (0.1133)
    df.loc[df.activity == "a0", "rmssd"] = 33.0
    df.loc[df.activity == "a1", "rmssd"] = 33.6
    df.loc[df.activity == "a2", "n_segments"] = 0.0          # rejected windows do not count
    df.loc[df.activity == "a2", "rmssd"] = 90.0
    table = window_agreement_table(df).set_index("metric")
    assert table.loc["rmssd", "n"] == 30
    assert table.loc["rmssd", "within_pct"] == pytest.approx(100 * 20 / 30)
    assert table.loc["sdnn", "within_pct"] == pytest.approx(100.0)
    assert table.loc["rmssd", "bound"] == 0.10


def test_sync_support_separates_own_and_borrowed_offsets_and_flags_delay_outliers():
    df = _cohort(n_participants=5, windows=4)
    df.loc[df.activity == "a3", "clock_offset_source"] = "neighbour"
    df.loc[(df.participant == "P00") & (df.activity == "a0"), "lag_ms"] = 995.0   # 395 ms from the median
    table = sync_support_table(df).set_index("condition")
    assert table.loc["rest", "own_pct"] == pytest.approx(75.0)
    assert table.loc["rest", "borrowed_pct"] == pytest.approx(25.0)
    assert table.loc["rest", "n_delay_over_250ms"] == 1
    assert table.loc["rest", "n_delay_at_search_limit"] == 1
    assert table.loc["all", "n_windows"] == 20


def test_vendor_heart_rate_is_compared_on_identical_windows():
    df = _cohort(n_participants=6, windows=2)
    missing = df.participant.isin(["P00", "P01"])           # no device output for two participants
    df.loc[missing, ["device_hr", "vendor_hr_error_vs_ecg"]] = np.nan
    df.loc[missing, "hr_error_vs_ecg"] = 9.0                 # their windows must not enter the paired figure
    row = vendor_hr_table(df).iloc[0]
    assert (row.n_windows, row.n_ibi, row.n_hr, row.n_participants_hr) == (12, 8, 8, 4)
    assert row.pipeline_mae == pytest.approx((4 * 9.0 + 8 * 1.0) / 12)
    assert row.pipeline_mae_ibi_windows == pytest.approx(1.0)
    assert row.vendor_ibi_mae == pytest.approx(0.5)
    assert row.vendor_hr_mae == pytest.approx(2.0)           # |72 - 70|


def test_hrv_level_dependence_recovers_an_additive_error():
    rng = np.random.default_rng(0)
    df = _cohort(n_participants=20, windows=6)
    df["ecg_rmssd"] = rng.uniform(15, 60, len(df))
    df["rmssd"] = np.sqrt(df["ecg_rmssd"] ** 2 + 15.0 ** 2)   # additive timing-error term of 15 ms
    row = hrv_level_table(df).iloc[0]
    assert row.rho == pytest.approx(-1.0)
    assert row.ratio_low > row.ratio_mid > row.ratio_high > 1.0
    assert row.n_low + row.n_mid + row.n_high == row.n == 120


def test_compare_runs_lists_exactly_the_windows_that_differ():
    a = _cohort(n_participants=3, windows=2)
    b = a.copy()
    assert compare_runs(a, b).empty
    b.loc[0, "method_used"] = "scipy"
    b.loc[3, "f1_vs_ecg"] = 50.0
    diff = compare_runs(a, b)
    assert len(diff) == 2
    assert set(zip(diff.method_used_a, diff.method_used_b, strict=True)) == {("neurokit2", "scipy"), ("neurokit2", "neurokit2")}


def test_delay_drift_recovers_a_known_clock_drift():
    from analysis.timing_error import window_delay_drift

    rng = np.random.default_rng(1)
    ecg = np.cumsum(rng.normal(0.9, 0.05, 300))
    lag = 0.60
    drift_per_s = 6.0 / 60.0 / 1000.0                       # 6 ms per minute
    detected = ecg + lag + drift_per_s * (ecg - ecg.mean()) + rng.normal(0, 0.004, len(ecg))
    out = window_delay_drift(detected, ecg, lag)
    assert out["n_pairs"] == 300
    assert out["slope_ms_per_min"] == pytest.approx(6.0, abs=0.5)
    assert out["sd_detrended_ms"] < out["sd_ms"]
    assert np.isnan(window_delay_drift(detected[:10], ecg[:10], lag)["slope_ms_per_min"])


def test_clock_step_reports_the_largest_step_and_the_adjacent_windows():
    from analysis.common import ACTIVITY_ORDER
    from analysis.revision import clock_step_table

    rows = []
    for participant, offsets in (("P02", [-5.0, -5.1, -7.6, -7.7]), ("P03", [1.0, 1.0, 1.1, 1.1])):
        for activity, offset, f1 in zip(ACTIVITY_ORDER[:4], offsets, (99.0, 20.0, 30.0, 95.0), strict=True):
            rows.append({"participant": participant, "device": "GalaxyWatch", "activity": activity, "condition": "rest",
                         "clock_offset_s": offset, "f1_vs_ecg": f1})
    row = clock_step_table(pd.DataFrame(rows)).iloc[0]
    assert row.participant == "P02" and row.step_s == pytest.approx(2.5)
    assert (row.activity_before, row.activity_after) == (ACTIVITY_ORDER[1], ACTIVITY_ORDER[2])
    assert (row.f1_before, row.f1_after) == (20.0, 30.0)
    assert row.n_participants_step_over_1s == 1


def test_level_dependence_is_also_reported_without_mathematical_coupling():
    """A reference with independent noise and an unbiased device give a spurious negative correlation of the
    ratio with the reference value, but not with the geometric mean of the two values."""
    rng = np.random.default_rng(3)
    df = _cohort(n_participants=40, windows=6)
    truth = rng.uniform(20, 60, len(df))
    df["ecg_rmssd"] = truth * np.exp(rng.normal(0, 0.25, len(df)))
    df["rmssd"] = truth * np.exp(rng.normal(0, 0.25, len(df)))
    row = hrv_level_table(df).iloc[0]
    assert row.rho < -0.2                       # produced by the division alone
    assert abs(row.rho_gm) < 0.15               # absent when the level does not contain that noise


def test_vendor_intervals_per_ecg_beat():
    df = _cohort(n_participants=4, windows=2).assign(duration_sec=120.0, ecg_hr=60.0, vendor_n_ibis=90.0)
    assert vendor_hr_table(df).iloc[0].vendor_ibi_per_beat_median == pytest.approx(0.75)


def test_vendor_intervals_per_beat_count_silent_windows_only_where_a_stream_exists():
    df = _cohort(n_participants=3, windows=4).assign(duration_sec=60.0, ecg_hr=60.0, vendor_n_ibis=60.0)
    df.loc[(df.participant == "P00") & df.activity.isin(["a0", "a1", "a2"]), "vendor_n_ibis"] = np.nan   # silent windows
    df.loc[df.participant == "P01", "vendor_n_ibis"] = np.nan                                         # no stream at all
    # P00: 0, 0, 0, 1 ; P02: 1, 1, 1, 1 ; P01 excluded  ->  median of [0, 0, 0, 1, 1, 1, 1, 1] = 1
    assert vendor_hr_table(df).iloc[0].vendor_ibi_per_beat_median == pytest.approx(1.0)
    df.loc[(df.participant == "P02") & df.activity.isin(["a0", "a1"]), "vendor_n_ibis"] = 0.0
    assert vendor_hr_table(df).iloc[0].vendor_ibi_per_beat_median == pytest.approx(0.0)


def test_delay_drift_summary_separates_a_rate_difference_from_random_changes():
    from analysis.timing_error import delay_drift_summary

    rng = np.random.default_rng(7)
    cache, rows = {}, []
    for p in range(6):
        windows = {}
        for a in range(4):
            ecg = np.cumsum(rng.normal(0.9, 0.05, 220))
            centred = ecg - ecg.mean()
            # device A: constant rate difference of +6 ms per minute; device B: random sign and size per window
            for device, rate in (("E4", 6.0), ("GalaxyWatch", rng.choice([-1, 1]) * rng.uniform(2, 8))):
                detected = ecg + 0.5 + rate / 60000.0 * centred + rng.normal(0, 0.004, len(ecg))
                windows[(device, f"a{a}")] = {"detected_s": detected, "ecg_s": ecg, "lag_s": 0.5}
                rows.append({"participant": f"P{p:02d}", "device": device, "activity": f"a{a}", "condition": "rest",
                             "lag_ms": 500.0})
        cache[f"P{p:02d}"] = {"windows": windows}
    table = delay_drift_summary(cache, pd.DataFrame(rows)).set_index("device")
    assert table.loc["E4", "n_consistent_sign"] == table.loc["E4", "n_participants"] == 6
    assert table.loc["E4", "signed_slope_median"] == pytest.approx(6.0, abs=0.5)
    assert table.loc["E4", "drift_s_per_hour"] == pytest.approx(0.36, abs=0.03)
    assert table.loc["GalaxyWatch", "n_consistent_sign"] < 6


def test_device_stream_statistics_use_all_windows_of_a_condition():
    df = _cohort(n_participants=3, windows=4, condition="locomotion").assign(
        duration_sec=60.0, ecg_hr=120.0, vendor_n_ibis=np.nan, vendor_ibi_coverage_pct=np.nan)
    df.loc[df.participant == "P00", "vendor_n_ibis"] = [0.0, 0.0, 0.0, 12.0]     # stream, mostly silent
    df.loc[(df.participant == "P00") & (df.activity == "a3"), "vendor_ibi_coverage_pct"] = 10.0
    df.loc[df.participant == "P01", "vendor_n_ibis"] = [0.0, 0.0, np.nan, np.nan]
    df.loc[(df.participant == "P01") & (df.activity == "a0"), "hr_error_vs_ecg"] = np.nan   # no pipeline heart rate
    row = vendor_hr_table(df).iloc[0]
    # P02 has no stream at all and does not count; P00 and P01: 8 windows, 7 of them without an interval
    assert (row.n_stream_windows, row.n_windows_all, row.n_windows) == (8, 12, 11)
    assert row.vendor_ibi_none_pct == pytest.approx(100 * 7 / 8)
    assert row.n_ibi_registered == 1


def test_figures_are_copied_only_when_their_content_changed(tmp_path):
    from analysis.paper_assets import copy_figures

    source, target = tmp_path / "fig", tmp_path / "paper_fig"
    source.mkdir()
    target.mkdir()
    eps = "%!PS-Adobe-3.0 EPSF-3.0\n%%CreationDate: {}\n%%BoundingBox: 0 0 10 10\n{}\n"
    (source / "fig01_a.eps").write_text(eps.format("today", "0 0 moveto"))
    (source / "fig02_b.eps").write_text(eps.format("today", "1 1 lineto"))
    (source / "fig01_a.png").write_bytes(b"preview")
    (source / "notes.txt").write_text("not a figure")
    (target / "fig01_a.eps").write_text(eps.format("last month", "0 0 moveto"))       # same drawing, older date
    (target / "fig02_b.eps").write_text(eps.format("last month", "9 9 lineto"))       # different drawing
    assert copy_figures(str(source), str(target)) == ["fig02_b.eps"]
    assert "last month" in (target / "fig01_a.eps").read_text()                       # left untouched
    assert "1 1 lineto" in (target / "fig02_b.eps").read_text()
    assert not (target / "fig01_a.png").exists()                                      # no previews in an EPS-only folder
    (target / "old_preview.png").write_bytes(b"x")
    assert copy_figures(str(source), str(target)) == ["fig01_a.png"]


def test_drift_summary_gives_the_time_until_the_delay_leaves_the_search_range():
    from analysis.timing_error import delay_drift_summary

    rng = np.random.default_rng(11)
    cache, rows = {}, []
    for p in range(4):
        windows = {}
        for a in range(3):
            ecg = np.cumsum(rng.normal(0.9, 0.04, 240))
            # delay +700 ms, growing by 6 ms per minute: 300 ms of room to the +1 s limit -> 50 minutes
            detected = ecg + 0.7 + 6.0 / 60000.0 * (ecg - ecg.mean()) + rng.normal(0, 0.003, len(ecg))
            windows[("E4", f"a{a}")] = {"detected_s": detected, "ecg_s": ecg, "lag_s": 0.7}
            rows.append({"participant": f"P{p:02d}", "device": "E4", "activity": f"a{a}", "condition": "rest", "lag_ms": 700.0})
        cache[f"P{p:02d}"] = {"windows": windows}
    row = delay_drift_summary(cache, pd.DataFrame(rows)).iloc[0]
    assert row.n_positive == 4
    assert row.minutes_to_limit_median == pytest.approx(50.0, rel=0.08)
    # a delay that shrinks has more room: 1700 ms to the lower limit
    negative = {p: {"windows": {k: {**w, "detected_s": 2 * (w["ecg_s"] + 0.7) - w["detected_s"]} for k, w in d["windows"].items()}}
                for p, d in cache.items()}
    row = delay_drift_summary(negative, pd.DataFrame(rows)).iloc[0]
    assert row.n_positive == 0
    assert row.minutes_to_limit_median == pytest.approx(1700.0 / 6.0, rel=0.08)


def test_offset_borrowing_summary_measures_distance_and_longest_stretch():
    from analysis.timing_error import offset_borrowing_summary

    # five consecutive 2-minute windows, one minute apart; the first three have no supported offset of their own
    cache, rows = {"P02": {"windows": {}}}, []
    for i, source in enumerate(["neighbour", "neighbour", "neighbour", "local", "local"]):
        start = i * 180.0
        cache["P02"]["windows"][("E4", f"a{i}")] = {"ecg_s": np.arange(start, start + 120.0, 1.0)}
        rows.append({"participant": "P02", "device": "E4", "activity": f"a{i}", "clock_offset_source": source,
                     "f1_vs_ecg": 90.0 + i, "timing_sd_ms_vs_ecg": 10.0, "lag_ms": 600.0 + 20.0 * i})
    row = offset_borrowing_summary(cache, pd.DataFrame(rows), far_min=5.0).iloc[0]
    assert row.n_borrowed == 3
    assert row.distance_max_min == pytest.approx(9.0)              # window 0 to window 3: three steps of 3 min
    assert (row.n_far, row.n_participants_far) == (2, 1)           # windows 0 and 1 are 9 and 6 minutes away
    assert row.f1_far_median == pytest.approx(90.5)
    assert row.delay_dev_far_max == pytest.approx(40.0)            # 600 against the participant median of 640
    assert row.longest_stretch_max_min == pytest.approx((2 * 180.0 + 119.0) / 60.0)


def test_drift_summary_reports_delay_margin_and_time_for_a_centred_delay():
    from analysis.timing_error import delay_drift_summary

    rng = np.random.default_rng(5)
    cache, rows = {}, []
    for p in range(5):
        windows = {}
        for a in range(3):
            ecg = np.cumsum(rng.normal(0.9, 0.04, 240))
            # delay +680 ms that grows by 5 ms per minute: 320 ms below the +1 s limit
            detected = ecg + 0.68 + 5.0 / 60000.0 * (ecg - ecg.mean()) + rng.normal(0, 0.003, len(ecg))
            windows[("E4", f"a{a}")] = {"detected_s": detected, "ecg_s": ecg, "lag_s": 0.68}
            rows.append({"participant": f"P{p:02d}", "device": "E4", "activity": f"a{a}", "condition": "rest", "lag_ms": 680.0})
        cache[f"P{p:02d}"] = {"windows": windows}
    row = delay_drift_summary(cache, pd.DataFrame(rows)).iloc[0]
    assert row.delay_median_ms == pytest.approx(680.0)
    assert row.margin_median_ms == pytest.approx(320.0)
    assert row.minutes_to_limit_median == pytest.approx(320.0 / 5.0, rel=0.08)          # about one hour
    assert row.hours_to_limit_centred == pytest.approx(1000.0 / 5.0 / 60.0, rel=0.08)   # about three hours
    # the two times differ only by the ratio of the margin to the half-range
    assert row.minutes_to_limit_median / (60.0 * row.hours_to_limit_centred) == pytest.approx(0.32, rel=0.08)


def _mode_frames():
    """Two cohort runs that differ in the detector of the moderate-motion windows of the Galaxy Watch."""
    rows = []
    for participant, walking_class in (("P02", "moderate"), ("P03", "moderate"), ("P04", "low")):
        for device in ("E4", "GalaxyWatch"):
            for activity, motion in (("walking", walking_class), ("jogging", "severe"), ("running", "severe"),
                                     ("baseline", "low")):
                rows.append({"participant": participant, "device": device, "activity": activity,
                             "motion_level": motion if device == "GalaxyWatch" else "low",
                             "method_used": "scipy", "f1_vs_ecg": 50.0})
    loso = pd.DataFrame(rows)
    fixed = loso.copy()
    moderate = (fixed["device"] == "GalaxyWatch") & (fixed["motion_level"] == "moderate")
    fixed.loc[moderate, "method_used"] = "neurokit2"
    return loso, fixed


def test_motion_class_numbers_link_the_tied_cell_to_the_walking_windows():
    from analysis.paper_assets import Macros
    from analysis.paper_assets_r1 import _New, motion_class_macros

    loso, fixed = _mode_frames()
    macros = Macros()
    motion_class_macros(_New(macros), loso, fixed)
    assert macros.items["numGModerateWindows"] == "2"       # the two windows that differ between the modes
    assert macros.items["numGWalkingWindows"] == "3"        # one walking window is classified as low motion


def test_motion_class_numbers_refuse_data_that_contradict_the_text():
    from analysis.paper_assets import Macros
    from analysis.paper_assets_r1 import _New, motion_class_macros

    loso, fixed = _mode_frames()
    # a moderate-motion window that is not a walking window
    wrong = loso.copy()
    wrong.loc[(wrong["device"] == "GalaxyWatch") & (wrong["activity"] == "baseline") & (wrong["participant"] == "P02"),
              "motion_level"] = "moderate"
    with pytest.raises(ValueError, match="not all walking"):
        motion_class_macros(_New(Macros()), wrong, fixed)
    # a jogging window that is not classified as severe
    wrong = loso.copy()
    wrong.loc[(wrong["device"] == "GalaxyWatch") & (wrong["activity"] == "jogging") & (wrong["participant"] == "P04"),
              "motion_level"] = "low"
    with pytest.raises(ValueError, match="severe"):
        motion_class_macros(_New(Macros()), wrong, fixed)
    # the modes differ in a window outside the moderate-motion class
    other = fixed.copy()
    other.loc[(other["device"] == "E4") & (other["activity"] == "baseline") & (other["participant"] == "P03"),
              "method_used"] = "slope"
    with pytest.raises(ValueError, match="differ between the evaluation modes"):
        motion_class_macros(_New(Macros()), loso, other)
