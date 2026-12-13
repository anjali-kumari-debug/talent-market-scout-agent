"""The evaluation harness's mocked scenarios run as part of the normal suite (regression guard)."""

from __future__ import annotations

import pytest

from evals.harness import fixture_posting, oracle, run_mocked

pytestmark = pytest.mark.mocked


def test_oracle_is_independent_and_sane():
    o = oracle(list(range(20)))
    assert o["n_relevant"] == 20 and o["n_predicted_excluded"] == 2      # ids 0 and 10
    assert o["n_disclosed"] == 20 - 2 - 2                                 # minus predicted, minus 7 and 14 (missing)
    assert fixture_posting(7)["salary_min"] is None and fixture_posting(10)["salary_is_predicted"] == "1"


def test_every_mocked_scenario_passes():
    outcomes = run_mocked()
    failed = {o.name: [c for c in o.checks if not c["ok"]] for o in outcomes if o.status != "passed"}
    assert not failed, failed
    assert len(outcomes) == 12
