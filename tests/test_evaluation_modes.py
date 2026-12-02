"""Tests for the detector-priority derivation used by the evaluation modes (LOSO, development-fixed)."""

from __future__ import annotations

import pandas as pd
import pytest

from run_all_participants import fixed_priority_config, loso_config
from run_method_selection import derive_priority, priority_differences, summarise_scores

CONFIG = {
    "detection": {"priority": {"E4": {"low": ["a", "b"]}, "GalaxyWatch": {"low": ["a", "b"]}}},
    "evaluation": {"dev_participants": ["P02", "P03"], "test_participants": ["P17"]},
}


def _scores(rows: list[tuple[str, str, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["participant", "device", "method", "f1", "beat_ibi_mae_ms"]).assign(
        motion_level="low")


@pytest.fixture
def score_file(tmp_path):
    def write(rows):
        path = tmp_path / "scores.csv"
        _scores(rows).to_csv(path, index=False)
        return str(path)
    return write


def test_ranking_uses_mean_f1_then_ibi_error():
    scores = _scores([("P02", "E4", "a", 80.0, 10.0), ("P03", "E4", "a", 90.0, 10.0),
                      ("P02", "E4", "b", 85.0, 5.0), ("P03", "E4", "b", 85.0, 5.0),
                      ("P02", "E4", "c", 99.0, 50.0), ("P03", "E4", "c", 60.0, 50.0)])
    summary = summarise_scores(scores)
    assert summary.set_index("method").loc["a", "f1"] == pytest.approx(85.0)
    # a and b tie on mean F1 (85): the lower beat-IBI error (b) ranks first; c (79.5) is last
    assert derive_priority(summary, {})["E4"]["low"] == ["b", "a", "c"]


def test_priority_differences_reports_only_changed_cells():
    configured = {"E4": {"low": ["a", "b"], "moderate": ["a", "b"]}, "GalaxyWatch": {"low": ["a", "b"]}}
    derived = {"E4": {"low": ["a", "b"], "moderate": ["a", "b"]}, "GalaxyWatch": {"low": ["b", "a"]}}
    cells = priority_differences(derived, configured)
    assert [(c["device"], c["motion_level"], c["first_differs"]) for c in cells] == [("GalaxyWatch", "low", True)]
    assert priority_differences(configured, configured) == []


def test_fixed_priority_is_derived_from_the_score_file_only(score_file):
    path = score_file([("P02", "E4", "a", 60.0, 9.0), ("P02", "E4", "b", 90.0, 9.0),
                       ("P03", "E4", "a", 60.0, 9.0), ("P03", "E4", "b", 90.0, 9.0)])
    fixed = fixed_priority_config(CONFIG, path, forbid=CONFIG["evaluation"]["test_participants"])
    assert fixed["detection"]["priority"]["E4"]["low"] == ["b", "a"]
    assert fixed["_evaluation_mode"] == "devfixed"
    # cells without scores keep the configured order; the input configuration is not modified
    assert fixed["detection"]["priority"]["GalaxyWatch"]["low"] == ["a", "b"]
    assert CONFIG["detection"]["priority"]["E4"]["low"] == ["a", "b"] and "_evaluation_mode" not in CONFIG


def test_fixed_priority_refuses_scores_of_held_out_participants(score_file):
    path = score_file([("P02", "E4", "a", 60.0, 9.0), ("P17", "E4", "b", 90.0, 9.0)])
    with pytest.raises(ValueError, match="P17"):
        fixed_priority_config(CONFIG, path, forbid=CONFIG["evaluation"]["test_participants"])


def test_loso_priority_ignores_the_left_out_participant(score_file):
    # P03 alone makes detector b look best; without P03, a ranks first
    path = score_file([("P02", "E4", "a", 80.0, 9.0), ("P02", "E4", "b", 70.0, 9.0),
                       ("P17", "E4", "a", 80.0, 9.0), ("P17", "E4", "b", 70.0, 9.0),
                       ("P03", "E4", "a", 10.0, 9.0), ("P03", "E4", "b", 99.0, 9.0)])
    assert loso_config(CONFIG, path, "P03")["detection"]["priority"]["E4"]["low"] == ["a", "b"]
    assert loso_config(CONFIG, path, "P02")["detection"]["priority"]["E4"]["low"] == ["b", "a"]
    assert loso_config(CONFIG, path, "P02")["_evaluation_mode"] == "loso"


def test_column_order_of_the_cohort_table_does_not_depend_on_frame_order(tmp_path):
    from run_all_participants import canonical_columns

    schema = tmp_path / "columns.txt"
    schema.write_text("# comment\nparticipant\ndevice\nf1\nrmssd\n", encoding="utf-8")
    a = pd.DataFrame([{"participant": "P02", "device": "E4", "rmssd": 30.0, "zeta": 1, "f1": 99.0}])
    b = pd.DataFrame([{"device": "E4", "alpha": 2, "participant": "P03", "f1": 90.0}])
    orders = [list(pd.concat(frames, ignore_index=True).columns) for frames in ([a, b], [b, a])]
    assert orders[0] != orders[1]                       # concatenation alone depends on the order
    fixed = [canonical_columns(o, str(schema)) for o in orders]
    assert fixed[0] == fixed[1] == ["participant", "device", "f1", "rmssd", "alpha", "zeta"]
    # without a schema file the order is still deterministic (alphabetical)
    assert canonical_columns(orders[0], str(tmp_path / "missing.txt")) == sorted(orders[0])


def test_result_schema_is_consistent():
    from run_all_participants import RESULT_COLUMNS_FILE, canonical_columns

    with open(RESULT_COLUMNS_FILE, encoding="utf-8") as handle:
        names = [line.strip() for line in handle if line.strip() and not line.startswith("#")]
    assert len(names) == len(set(names)) > 100
    assert names[:3] == ["participant", "split", "evaluation"]
    assert canonical_columns(reversed(names)) == names
