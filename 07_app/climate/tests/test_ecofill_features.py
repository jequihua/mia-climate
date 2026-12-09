"""Synthetic reference completion, temperature-panel permissions and lag ancestry."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from lib.ecofill_temperature import correction_context, temperature_features


ORIGIN = datetime(2024, 1, 1, tzinfo=UTC)
SOURCES = {"target": "tower", "reference": "sensor", "alias": "sensor", "upstream": "probe"}


def at(hours):
    return ORIGIN + timedelta(hours=hours)


def utc(hours):
    return at(hours).isoformat().replace("+00:00", "Z")


def reference(hours, values):
    n = len(hours)
    return dict(source_id="station-table", utc=list(map(at, hours)), values_c=values,
                source_present=[True] * n, authenticated=[True] * n, permitted=[True] * n,
                kind=["supplied"] * n, origin=["station_observation"] * n)


def context(target="target", **exclusions):
    return dict(target_id=target, reference_id="reference", physical_sources=SOURCES, scope="evaluation",
                **dict(dict(parents={}, confirmation=[], inner_block=[], outer_block=[]), **exclusions))


def era(ctx):
    fit = correction_context(**ctx, policy="constant", timestamps=[at(-2), at(-1)],
                             era_raw_c=[5, 6], original_reference_c=[7, 8],
                             original_value_id="station-table", source_id="hourly-asset", grid_id="grid",
                             alignment_id="instant", authenticated=[True] * 2, fit_rows=[True] * 2,
                             choice_rows=[False] * 2)
    return dict(hourly_utc=[at(h) for h in range(-24, 49)], era_raw_c=list(range(-24, 49)),
                cadence_minutes=30, convention="instant", fit=fit, calibration_id=fit["calibration_id"],
                source_id="hourly-asset", grid_id="grid", alignment_id="instant")


@pytest.mark.parametrize("panel,columns", [
    ("C0", set()), ("C1", {"E_c"}), ("C2", {"T_c"}),
    ("C3", {"E_c", "T_c", "T_lag1h_c", "T_lag24h_c"}),
    ("C4", {"E_c", "T_c", "T_lag1h_c", "T_lag24h_c"}),
])
def test_panel_columns_and_era_permission(panel, columns):
    ctx = context()
    result = temperature_features(**ctx, panel=panel, query_utc=[at(4), at(8)],
                                  reference=reference([4], [101]), era=era(ctx))
    assert set(result["lineage"]) == columns
    assert {key for key in result if key.endswith("_c")} == columns
    if "E_c" in columns:
        assert result["E_c"] == [6, 10]
    if "T_c" in columns:
        assert result["T_c"] == ([101, None] if panel == "C2" else [101, 10])
        assert result["T_origin"] == (["supplied", "unavailable"] if panel == "C2" else ["supplied", "ERA"])
    if "T_lag24h_c" in columns:
        assert result["T_lag1h_c"] == [5, 9]
        assert result["T_lag24h_c"] == [-18, -14]
        assert result["lineage"]["T_lag24h_c"][0] == {
            "origin": "ERA", "cause": None, "source_utc": utc(-20),
            "parents": [{"utc": utc(-20), "calibration_id": era(ctx)["calibration_id"]}],
        }


@pytest.mark.parametrize("target", ["reference", "alias"])
def test_self_and_alias_drop_all_t_but_keep_permissibly_fitted_e(target):
    ctx = context(target, inner_block=[("alias", at(-2))])
    product = temperature_features(**ctx, query_utc=[at(1)], panel="C3",
                                   reference=reference([1], [800]), era=era(ctx))
    assert set(product["lineage"]) == {"E_c"}
    assert product["E_c"] == [3]
    assert product["omitted"] == dict.fromkeys(["T_c", "T_lag1h_c", "T_lag24h_c"], "self_or_alias_reference")


def test_elapsed_lin_and_lags_use_parent_instants_outside_irregular_query_grid():
    ref = reference([0, 3, 24.5], [0, 12, 31])
    ref["authenticated"][1] = False
    ref["origin"][1] = "station_qc_value"
    result = temperature_features(**context(), query_utc=[at(24.5), at(1.75), at(25.5)], panel="C3",
                                  reference=ref)
    assert result["T_c"] == [31, 7, None]
    assert result["T_lag1h_c"] == [None, 3, 31]
    assert result["T_lag24h_c"] == [2, None, 6]
    assert result["T_origin"] == ["supplied", "LIN", "unavailable"]
    expected_parents = [
        {"source_id": "station-table", "utc": utc(0), "origin": "station_observation",
         "source_present": True, "authenticated": True},
        {"source_id": "station-table", "utc": utc(3), "origin": "station_qc_value",
         "source_present": True, "authenticated": False},
    ]
    for name, row, source_hour in [("T_c", 1, 1.75), ("T_lag1h_c", 1, 0.75), ("T_lag24h_c", 0, 0.5)]:
        assert result["lineage"][name][row] == dict(origin="LIN", source_utc=utc(source_hour),
                                                    parents=expected_parents, cause=None)
    assert result["lineage"]["T_lag1h_c"][0]["cause"] == "reference_gap_over_3h"
    assert result["lineage"]["T_lag1h_c"][0]["era_cause"] == "missing_era"
    assert result["lineage"]["T_lag24h_c"][1]["cause"] == "no_bracketing_reference"
    ref["utc"][1] += timedelta(microseconds=1)
    too_long = temperature_features(**context(), query_utc=[at(1.75)], panel="C2", reference=ref)
    assert too_long["T_c"] == [None]
    assert too_long["lineage"]["T_c"][0]["cause"] == "reference_gap_over_3h"


def test_predictions_absence_and_truth_are_independent():
    ref = reference([0, 1, 2, 8, 10], [0, 999, 8, 800, 700])
    ref["kind"][1] = ref["kind"][4] = "prediction"
    ref["source_present"][3] = False
    ref["origin"][2] = "operator_supplied"
    ref["authenticated"][2] = False
    result = temperature_features(**context(), panel="C2", query_utc=list(map(at, [1, 1.5, 2, 8, 10])),
                                  reference=ref)
    assert result["T_c"] == [4, 6, 8, None, None]
    assert result["T_origin"] == ["LIN", "LIN", "supplied", "unavailable", "unavailable"]
    direct = result["lineage"]["T_c"][2]["parents"][0]
    assert direct["origin"] == "operator_supplied"
    assert direct["authenticated"] is False
    assert direct["source_present"] is True
    assert result["lineage"]["T_c"][3]["cause"] == "reference_source_absent"
    assert result["lineage"]["T_c"][4]["cause"] == "prediction_not_admitted"


def test_hidden_alias_and_descendant_perturbations_preserve_t_and_lags():
    ctx = context(confirmation=[("alias", at(1))], outer_block=[("probe", at(-3))],
                  inner_block=[("sensor", at(25))],
                  parents={("alias", at(2)): [("upstream", at(-3))],
                           ("reference", at(24)): [("sensor", at(2))]})
    ref = reference([0, 1, 2, 3, 24, 25, 30], np.array([3, 900, 20, 9, 600, 500, 48], dtype=float))
    ref["permitted"] = np.ma.array([True] * 7, mask=[False] * 6 + [True])
    climate = era(ctx)

    def build():
        return temperature_features(**ctx, reference=ref, era=climate, panel="C3",
                                    query_utc=list(map(at, [1, 2, 2.5, 24, 25, 25.5, 30])))

    before = build()
    assert before["T_c"] == [5, 7, 8, 26, 27, 27.5, 32]
    assert before["T_lag1h_c"][1] == 5
    assert before["T_lag24h_c"][5] == 6
    ref["values_c"][[1, 2, 4, 5, 6]] = [-1200, 1000, -700, 5000, 62]
    assert before == build()
    with pytest.raises(ValueError, match="exclusion context mismatch"):
        temperature_features(**ctx, panel="C3", query_utc=[at(1)], reference=ref, era=era(context()))
    with pytest.raises(ValueError, match="grid_id mismatch"):
        temperature_features(**ctx, panel="C3", query_utc=[at(1)], reference=ref,
                             era=dict(climate, grid_id="other-grid"))


@pytest.mark.parametrize("forbidden", ["prediction", "permission"])
def test_forbidden_reference_cannot_return_as_a_supplied_descendant(forbidden):
    ref = reference([0, 1, 2, 3], [3, 80, 90, 9])
    if forbidden == "prediction":
        ref["kind"][1] = "prediction"
    else:
        ref["permitted"][1] = False
    ctx = context(parents={("reference", at(2)): [("alias", at(1))]})
    result = temperature_features(**ctx, panel="C2", query_utc=[at(2)], reference=ref)
    assert result["T_c"] == [7]
    assert result["T_origin"] == ["LIN"]
    assert [p["utc"] for p in result["lineage"]["T_c"][0]["parents"]] == [utc(0), utc(3)]
