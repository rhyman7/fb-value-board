"""Fix T4 (Dec 15, 2026): quick and backtest NFL builds fit DvP and the Questionable multiplier
on the same boosted projections, so they give the same player board from the same inputs."""
import inspect

from nflmodel import config as C, pipeline


def test_boosted_step_starts_at_holdout_on_every_build():
    assert pipeline.boosted_first() == C.HOLDOUT_FROM


def test_boosted_step_does_not_depend_on_build_type():
    src = inspect.getsource(pipeline.run)
    line = next(l for l in src.splitlines() if "players_ml.walk_forward(" in l)
    assert "boosted_first()" in line and "with_backtest" not in line
