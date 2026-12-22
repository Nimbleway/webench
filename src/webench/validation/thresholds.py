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
