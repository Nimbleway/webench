"""``webench release report``: one verdict over every validation stage a release run's folder holds.

``release run`` writes ``release_result.json`` after the pilot. The half and full stages run after it, with
``webench validate`` into the same validation folder, and each writes its ``outcome.json`` last. This command reads
them in stage order and writes ``release_result.json`` and ``run_report.json`` again: ``passed`` only when every
stage through full passed; else the first stage that didn't finish (``incomplete``) or didn't pass (``gate_failed``)
decides. It asks and spends nothing, so running it again changes nothing.

It speaks only for the candidate in the folder: when the result is about another one, or a file of this one is damaged,
it is refused and leaves both files and the upload as they were.
"""

from pathlib import Path

from webench.api.release_build import check_undamaged, id_on_disk
from webench.api.release_models import ReleaseResult, ReleaseRunOutcome
from webench.api.release_record import RECORD_FILE
from webench.api.release_run import RELEASE_OWNER, check_later_stages, combined_result, upload_run, write_result
from webench.api.run_report import CANDIDATE_FOLDER, RESULT_FILE
from webench.api.validation import validation_runtime
from webench.errors import ResultOfAnotherCandidate, RunReportSourceMissing
from webench.storage.results import check_results_destination
from webench.store import FileLock, read_json_record
from webench.validation.commands import ValidationRuntime

__all__ = ["release_report"]


def release_report(
    out: Path, *, results: str | None = None, runtime: ValidationRuntime | None = None
) -> ReleaseRunOutcome:
    """Write ``release_result.json`` and ``run_report.json`` over every stage in ``out``, and upload the folder to
    ``results`` when given. RunReportSourceMissing when ``release run`` hasn't written a result there,
    ReleaseCandidateDamaged when a file of the candidate there isn't as built, StageMismatch when a later stage ran on
    another candidate, ResultOfAnotherCandidate when the result is about another."""
    runtime = runtime or validation_runtime()
    store = runtime.builds.store
    if results is not None:
        check_results_destination(out, results)
    with FileLock(out / RECORD_FILE, owner=RELEASE_OWNER, clock=runtime.clock):
        if (pilot := read_json_record(out / RESULT_FILE, ReleaseResult)) is None:
            raise RunReportSourceMissing(f"{out / RESULT_FILE}: no result there; run webench release run first")
        candidate = out / CANDIDATE_FOLDER
        check_undamaged(candidate)
        check_later_stages(out, pilot.baseline)
        on_disk = id_on_disk(candidate, pilot.baseline)
        if pilot.candidate_id is not None and pilot.candidate_id != on_disk:
            raise ResultOfAnotherCandidate(str(out / RESULT_FILE), pilot.candidate_id, str(candidate), on_disk)
        result = write_result(out, pilot if pilot.result == "unchanged" else combined_result(out, pilot))
        upload_run(out, results, store, complete=True)
        return ReleaseRunOutcome(out=out, result=result)
