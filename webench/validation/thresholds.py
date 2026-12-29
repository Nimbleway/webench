"""What the validation gate holds a stage to: ``[validation.gate]`` in the release file."""

from pydantic import Field

from webench.models import Record


class Thresholds(Record):
    min_answered: float = Field(default=0.95, ge=0, le=1)  # of the questions asked of an agent config
    min_judged: float = Field(default=0.95, ge=0, le=1)  # of the questions asked of an agent config
    # mean web spend per question, over the budget per question
    max_web_spend_of_budget: float = Field(default=1.10, gt=0, allow_inf_nan=False)
    # candidate minus base at the pilot: below this is a clear regression
    pilot_min_diff: float = Field(default=-0.05, ge=-1, le=1)
    # candidate minus alone, pooled over the models, at the full stage; None: the lift isn't checked
    min_lift: float | None = Field(default=None, ge=-1, le=1)
    # How much worse the candidate may be than base (``validation/limits.py``), past the pilot; None: not checked
    max_quality_loss: float | None = Field(default=None, gt=0, le=1)  # 0.02 is two points
    max_cost_rise: float | None = Field(default=None, gt=0, allow_inf_nan=False)  # 0.1 is 10% dearer
    max_time_rise: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    min_questions: int = Field(default=2, ge=2)  # fewer questions than this never show that a limit is kept
    # fewer questions with an answer on both sides than this never show that a limit is broken
    min_group_questions: int = Field(default=20, ge=2)
