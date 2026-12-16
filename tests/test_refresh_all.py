import pytest

from scripts.refresh_all import (
    STEP_COMPLAINTS,
    STEP_DASHBOARD,
    STEP_FEATURE_GAP,
    STEP_FEATURE_MATRIX,
    STEP_FEATURES,
    STEP_FEATURES_FINE,
    STEP_FEATURES_LLM,
    STEP_FINE_FEATURE_OUTCOMES,
    STEP_PRICING,
    STEP_PRICING_SUMMARY,
    STEP_SCRAPE,
    STEP_SURVIVAL_MODEL,
    build_steps,
    main,
    parse_args,
    select_steps,
)


def step_names(*argv: str) -> list[str]:
    args = parse_args(list(argv))
    return [step.name for step in select_steps(build_steps(args), args.only, args.start_from, args.skip)]


def test_paid_steps_are_off_by_default():
    steps = {step.name: step.command for step in build_steps(parse_args([]))}
    assert STEP_FEATURES_LLM not in steps
    assert "--summary-only" in steps[STEP_COMPLAINTS]


def test_paid_steps_can_be_switched_on():
    steps = {step.name: step.command for step in build_steps(parse_args(["--use-llm", "--classify-complaints"]))}
    assert STEP_FEATURES_LLM in steps
    assert STEP_FEATURES_FINE in steps
    assert "--summary-only" not in steps[STEP_COMPLAINTS]


def test_from_starts_midway_and_skip_removes_steps():
    assert step_names("--from", STEP_FEATURES, "--skip", STEP_COMPLAINTS) == [
        STEP_FEATURES, STEP_FEATURE_MATRIX, STEP_DASHBOARD, STEP_PRICING, STEP_PRICING_SUMMARY, STEP_FEATURE_GAP,
        STEP_SURVIVAL_MODEL, STEP_FINE_FEATURE_OUTCOMES]


def test_only_runs_just_those_steps():
    assert step_names("--only", STEP_DASHBOARD) == [STEP_DASHBOARD]


def test_unknown_step_is_rejected():
    with pytest.raises(SystemExit):
        step_names("--only", "sentiment")


def test_discover_reaches_the_scraper():
    steps = {step.name: step.command for step in build_steps(parse_args(["--discover"]))}
    assert "--discover" in steps[STEP_SCRAPE]


def test_dry_run_runs_nothing(capsys):
    main(["--dry-run"])
    assert "etl.build_dashboard_tables" in capsys.readouterr().out
