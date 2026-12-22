"""A pilot that misses its limit by less than the printed precision shows the difference."""

from pathlib import Path

from tests.test_validation_report import BASE, CANDIDATE, answers, report
from webench.validation.gate import gate
from webench.validation.thresholds import Thresholds


def test_a_pilot_just_under_its_limit_prints_a_value_unlike_the_limit(tmp_path: Path) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE, 6.0), stage="pilot")
    assert made.pooled is not None
    near = made.model_copy(update={"pooled": made.pooled.model_copy(update={"mean_diff": -0.2902})})
    failures = gate(near, Thresholds(pilot_min_diff=-0.29)).failures
    assert failures == ["pilot: candidate minus base is -29.02 points over 4 pairs, under -29.0"]
