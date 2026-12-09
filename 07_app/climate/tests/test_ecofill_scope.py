"""Synthetic physical exclusions, development choice and context-bound fits."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from lib.ecofill_temperature import apply_correction, correction_context


ORIGIN = datetime(2024, 1, 1, tzinfo=UTC)


def inputs(residual, fit_count):
    n = len(residual)
    return dict(target_id="target-A", reference_id="reference", original_value_id="originals",
                timestamps=[ORIGIN + timedelta(days=30 * i) for i in range(n)],
                era_raw_c=np.full(n, 2.0), original_reference_c=np.asarray(residual, dtype=float) + 2.0,
                source_id="hourly-asset", grid_id="mapping", alignment_id="instant-hour",
                scope="evaluation", policy="development_mae", authenticated=[True] * n,
                fit_rows=np.arange(n) < fit_count, choice_rows=np.arange(n) >= fit_count,
                physical_sources={"reference": "sensor", "target-A": "sensor", "alias": "sensor",
                                  "target-B": "tower", "upstream": "probe", "derived": "derived"},
                parents={}, confirmation=[], outer_block=[], inner_block=[])


def apply(fit, options, indices):
    return apply_correction(options["target_id"], [options["timestamps"][i] for i in indices],
                            options["era_raw_c"][indices], fit, calibration_id=fit["calibration_id"],
                            expected_scope=options["scope"])


@pytest.mark.parametrize("target", ["target-A", "target-B"])
def test_hidden_physical_rows_and_descendants_do_not_affect_shared_reference_targets(target):
    options = inputs([2] * 12, 6)
    dates = options["timestamps"]
    options.update(target_id=target,
                   confirmation=[("alias", dates[0])],
                   outer_block=[("target-A", dates[1])],
                   inner_block=[("probe", dates[4])],
                   parents={("sensor", dates[6]): [("alias", dates[0])],
                            ("reference", dates[7]): [("sensor", dates[1])],
                            ("derived", dates[3]): [("upstream", dates[4])],
                            ("reference", dates[2]): [("derived", dates[3])],
                            ("alias", dates[8]): [("derived", dates[3])]})
    before = correction_context(**options)
    assert before["fit_start_utc"] == dates[3].strftime("%Y-%m-%dT%H:%M:%SZ")
    assert before["pair_count"] == 3
    assert before["choice_count"] == 3
    assert before["requested_kind"] == "constant"
    assert before["coefficients"] == [2]
    keep = [3, 4, 5, 9, 10, 11]
    prediction = apply(before, options, keep)
    hidden = [0, 1, 2, 6, 7, 8]
    options["original_reference_c"][hidden] = [-1e5, 0, 1e4, 0, -9, 200]
    options["era_raw_c"][hidden] = -1e3
    after = correction_context(**options)
    assert after == before
    assert apply(after, options, keep) == prediction
    assert prediction["E_c"] == [4] * 6


@pytest.mark.parametrize("residual,selected,raw_mae,constant_mae", [
    ([10, 10, 0, 10, 10], "constant", 20 / 3, 10 / 3),
    ([0, 0, 5, 5, 5], "raw", 5.0, 5.0),
])
def test_pooled_choice_and_exact_tie_order(residual, selected, raw_mae, constant_mae):
    # Two fit rows make seasonal fall back to constant. Each of the three
    # development rows counts once, including the two with the same residual.
    fit = correction_context(**inputs(residual, 2))
    assert fit["requested_kind"] == selected
    assert fit["choice_mae"] == {"raw": raw_mae, "constant": constant_mae, "seasonal": constant_mae}
    assert fit["choice_reason"] is None


def test_seasonal_choice_and_empty_authenticated_choice():
    options = inputs([4, 2, -4, -2, 4, 2], 4)
    options["timestamps"] = [ORIGIN + timedelta(seconds=i * 7_889_238) for i in range(6)]
    seasonal = correction_context(**options)
    assert seasonal["requested_kind"] == "seasonal"
    assert seasonal["choice_mae"]["seasonal"] == pytest.approx(0, abs=1e-14)
    options["authenticated"] = np.ma.array([True] * 6, mask=[False] * 4 + [True, False])
    options["confirmation"] = [("alias", options["timestamps"][-1])]
    empty = correction_context(**options)
    assert empty["requested_kind"] == "raw"
    assert empty["choice_reason"] == "unvalidated_no_development_truth"
    assert empty["choice_count"] == 0
    assert empty["choice_mae"] == {}


@pytest.mark.parametrize("field,value", [
    ("source_id", "revised-asset"), ("grid_id", "other-grid"), ("alignment_id", "left-mean"),
    ("original_value_id", "independent-original"), ("policy", "constant"), ("target_id", "target-B"),
    ("choice_rows", [False, False, False, True, False]), ("fit_rows", [False, True, False, False, False]),
    ("original_reference_c", [5, 4, 4, 4, 4]), ("original_reference_c", [4, 4, 3, 4, 4]),
])
def test_context_identity_binds_inputs_and_evidence(field, value):
    options = inputs([2] * 5, 2)
    before = correction_context(**options)
    after = correction_context(**dict(options, **{field: value}))
    assert before["calibration_id"] != after["calibration_id"]
    if field == "choice_rows" or (field == "original_reference_c" and value[0] == 4):
        assert before["fit_rows_id"] == after["fit_rows_id"]
        assert before["choice_rows_id"] != after["choice_rows_id"]


def test_inner_block_refit_and_scope_gate():
    options = inputs([2, 3, 4, 5, 6], 4)
    options["policy"] = "seasonal"
    outer = correction_context(**options)
    assert outer["effective_kind"] == "seasonal"
    dates = options["timestamps"]
    inner = correction_context(**dict(options, inner_block=[("alias", dates[2]), ("target-A", dates[3])]))
    assert inner["reduced_block"] is True
    assert inner["requested_kind"] == "seasonal"
    assert inner["reason"] == "insufficient_pairs"
    assert inner["effective_kind"] == "raw"
    assert inner["pair_count"] == 2
    assert outer["fit_rows_id"] != inner["fit_rows_id"]
    assert outer["exclusions_id"] != inner["exclusions_id"]
    assert apply(inner, options, [4])["E_c"] == [2]
    app_options = dict(options, scope="application")
    application = correction_context(**app_options)
    assert outer["calibration_id"] != application["calibration_id"]
    with pytest.raises(ValueError, match="scope mismatch"):
        apply(application, options, [4])
    with pytest.raises(ValueError, match="scope mismatch"):
        apply(outer, app_options, [4])
    with pytest.raises(ValueError, match="requires evaluation scope"):
        correction_context(**dict(app_options, policy="development_mae"))


def test_unknown_source_in_exclusion_fails_closed():
    options = inputs([1, 3], 1)
    with pytest.raises(ValueError, match="missing physical source"):
        correction_context(**dict(options, outer_block=[("unknown", ORIGIN)]))


@pytest.mark.parametrize("block", ["outer_block", "inner_block"])
def test_frozen_application_policy_rejects_artificial_blocks(block):
    options = dict(inputs([2, 4, 6], 2), scope="application", policy="constant")
    application = correction_context(**options)
    assert application["coefficients"] == [3]
    assert apply(application, options, [2])["E_c"] == [5]
    with pytest.raises(ValueError, match="artificial blocks require evaluation scope"):
        correction_context(**dict(options, **{block: iter([("alias", ORIGIN)])}))
