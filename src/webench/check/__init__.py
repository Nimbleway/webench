"""`webench check`: is a run healthy, does effort pay, and do its questions separate providers. Reads only.

The gates are a table (``gates.GATES``) over per-config health (``health.config_health``), so other commands can
gate their own configs the same way.
"""

from webench.check.data import CheckData, load_check
from webench.check.gates import GATES, GateResult, run_gates
from webench.check.health import ConfigHealth, config_health
from webench.check.markdown import render_check
from webench.check.quality import is_saturated
from webench.check.report import CHECK_JSON, CHECK_MD, CheckReport, check_of, write_check
from webench.check.thresholds import CheckOverrides, CheckRelease, CheckThresholds
from webench.rules import fully_correct

__all__ = [
    "CHECK_JSON",
    "CHECK_MD",
    "GATES",
    "CheckData",
    "CheckOverrides",
    "CheckRelease",
    "CheckReport",
    "CheckThresholds",
    "ConfigHealth",
    "GateResult",
    "check_of",
    "config_health",
    "fully_correct",
    "is_saturated",
    "load_check",
    "render_check",
    "run_gates",
    "write_check",
]
