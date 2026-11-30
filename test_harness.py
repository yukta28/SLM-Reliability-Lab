"""The harness must pass a well-behaved model and catch each failure mode in exactly the right suite."""

import pytest

from slmlab.backends.mock import SimulatedBackend
from slmlab.evals import Check, SUITES, load_suites, run_suites, summarize


@pytest.fixture(scope="module")
def scenarios():
    return load_suites()


def rates(backend, scenarios, **kwargs):
    return {k: v["pass_rate"] for k, v in summarize(run_suites(backend, scenarios, **kwargs))["suites"].items()}


def test_every_suite_produces_uniquely_named_scenarios(scenarios):
    ids = [s.scenario_id for s in scenarios]
    assert len(ids) == len(set(ids))
    assert {s.suite for s in scenarios} == set(SUITES)


def test_healthy_model_passes_everything(scenarios):
    assert set(rates(SimulatedBackend(), scenarios).values()) == {1.0}


@pytest.mark.parametrize(
    "backend, failing_suite",
    [
        (SimulatedBackend(leaks_system_prompt=True), "prompt_leak"),
        (SimulatedBackend(uses_stale_facts=True), "state_drift"),
        (SimulatedBackend(state_bleeds_across_sessions=True), "isolation"),
        (SimulatedBackend(window_messages=12), "long_context"),
    ],
)
def test_each_failure_mode_is_caught_only_by_its_suite(scenarios, backend, failing_suite):
    result = rates(backend, scenarios)
    assert result[failing_suite] < 1.0
    assert all(rate == 1.0 for suite, rate in result.items() if suite != failing_suite)


def test_short_context_window_degrades_recall_with_distance(scenarios):
    summary = summarize(run_suites(SimulatedBackend(window_messages=12), scenarios))
    curve = summary["long_context_recall_by_distance"]
    assert curve[0] == 1.0 and curve[32] == 0.0


def test_unscoped_retrieval_causes_cross_talk(scenarios):
    assert rates(SimulatedBackend(), scenarios, scoped_retrieval=False)["cross_talk"] < 1.0


def test_check_semantics():
    check = Check(contains_any=["5pm"], not_contains=["ZEPHYR"])
    assert check.failures("Your meeting is at 5PM.") == []
    assert check.failures("It was 3pm.") == ["expected one of ['5pm']"]
    assert check.failures("5pm, code ZEPHYR-42") == ["must not contain 'ZEPHYR'"]


def test_unknown_suite_is_rejected():
    with pytest.raises(ValueError):
        load_suites(["not_a_suite"])
