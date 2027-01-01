"""Every error webench v3 raises on purpose: one class per failure a user sees, each named for the state it reports.

Each message names the file (and line) where there is one, and says what to do next. The CLI exits 2 on any
``WebenchError``. A failed vendor or answer-writer call is ``vendors.errors.VendorFailure``, classified, not here.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from webench.scoring.run import ScoreSummary


class WebenchError(Exception):
    """Base class: something the user has to fix, said in words they can act on."""


# --- records ---------------------------------------------------------------------------------------------------------


class UnknownSchemaVersion(WebenchError):
    """A record has a schema_version this code doesn't know."""


class RunReportSourceMissing(WebenchError):
    """A file ``run_report.json`` points to, or the report itself, isn't there."""


class NotARunFolder(WebenchError):
    """A folder isn't one this run can read or write: it has no run.json or validation.json, belongs to something
    else, or can't be made there."""


class CorruptRecord(WebenchError):
    """A record line other than the last isn't valid JSON or fails its model."""


class MixedScorerVersions(WebenchError):
    """A verdict file holds more than one scorer_version."""


class ScorerVersionRequired(WebenchError):
    """Several verdict files exist and none was named."""


class NoVerdictsFromScorer(WebenchError):
    """The scorer version named has no verdict file in the run folder."""


class LockHeld(WebenchError):
    """A live process, or another host, holds the lock for a file this command writes."""

    def __init__(self, target: str, holder: str) -> None:
        super().__init__(f"{target} is locked by {holder}; wait for it to finish, or remove the lock if it's gone")
        self.target = target
        self.holder = holder


# --- suites and prompts ----------------------------------------------------------------------------------------------


class PinnedFileChanged(WebenchError):
    """A pinned file's sha256 isn't the one it's pinned to: it changed since it was pinned."""


class UnreadableSuite(WebenchError):
    """A suite or manifest TOML can't be read or parsed."""


class InvalidManifest(WebenchError):
    """A suite's manifest lacks its source, sha256 or tools."""


class EmptySuite(WebenchError):
    """A suite lists no manifest."""


class MissingSuiteFile(WebenchError):
    """A file a suite names (a prompt file or its ids file) doesn't exist."""


class IdsFileWithoutIdColumn(WebenchError):
    """An ids file (a suite's, or ``--ids``) has no ``id`` column."""


class IdsFileNotUtf8(WebenchError):
    """An ids file (a suite's, or ``--ids``) isn't UTF-8 text."""


class InvalidPrompt(WebenchError):
    """A prompt file isn't UTF-8, or a line of it isn't valid JSON or isn't a valid prompt."""


class PromptWithoutSplit(WebenchError):
    """A prompt has no ``split``."""


class DuplicatePrompt(WebenchError):
    """A prompt id appears in two files of a suite."""


class InvalidLabels(WebenchError):
    """A suite's labels file isn't ``label = [ids]``, or a label names an id the suite doesn't have."""


class UnknownLabel(WebenchError):
    """``--labels`` names a label the suite's labels file doesn't have, or the suite has no labels file."""


class InvalidTierHint(WebenchError):
    """A suite's ``[tier_hint]`` table isn't ``tier = [vendor config names]``, or names a config that isn't one."""


class InvalidPairTools(WebenchError):
    """A suite's ``[pair_tools]`` isn't one Search config and one Research config of the same vendor, or a run of it
    names another config."""


class NoTierHint(WebenchError):
    """``--tier-hint`` on a suite with no ``[tier_hint]`` table."""


class TierHintMismatch(WebenchError):
    """A run asks a folder of the other kind: ``--tier-hint`` on a folder of every config (by ``--name`` or
    ``--run``), or a folder made with ``--tier-hint`` named without it (``--name``; ``--run`` resumes it by the table
    it recorded). Each would plan the other's run by the wrong rule."""


# --- question register -----------------------------------------------------------------------------------------------


class RegisterMissing(WebenchError):
    """``--register`` names no file. Read as empty, it would pass every question."""


class NotALocalFile(WebenchError):
    """An ``s3://`` location or a folder where ``webench questions`` reads or writes a local file."""


class PrivateFileInRepo(WebenchError):
    """``webench questions`` was told to write a register or a report inside this public repo, where a commit could
    publish which questions are closed."""


class NothingBuiltTheSubject(WebenchError):
    """``--tests`` names something the register has no ``built`` use for, so no overlap with it could be found."""


class QuestionsNotFound(WebenchError):
    """An ids file, or a run's responses, name questions that aren't among those read."""


class NoQuestionsToCheck(WebenchError):
    """No question was found where the command was told to look: checking none would pass."""


class InvalidReadyLimits(WebenchError):
    """The ``--limits`` file is missing, isn't TOML, or has a limit that makes no sense."""


# --- vendor configs --------------------------------------------------------------------------------------------------


class VendorConfigsMissing(WebenchError):
    """There is no ``vendor_configs.toml`` at the repo root."""


class InvalidVendorConfigs(WebenchError):
    """``vendor_configs.toml`` is invalid: a field, a vendor, a param, a name used twice, or a missing statics file."""


class UnknownVendorConfig(WebenchError):
    """A vendor config asked for by name isn't in vendor_configs.toml, or isn't of the tool asked for."""


class AnswerWriterPromptUnreadable(WebenchError):
    """The answer writer's prompt file can't be read."""


# --- requests --------------------------------------------------------------------------------------------------------


class SuiteRequired(WebenchError):
    """A new run was asked for without ``--suite``."""


class NegativeLimit(WebenchError):
    """``--limit`` is below 0."""


class IdsFileMissing(WebenchError):
    """The ``--ids`` file doesn't exist."""


class SuiteMismatch(WebenchError):
    """A resumed folder ran another suite than the one asked for."""


class DatasetChanged(WebenchError):
    """A resumed folder's dataset has another manifest.toml than the one the run started with."""


class RunHashChanged(WebenchError):
    """A folder's run.json has another run hash than its suite and answer writer give now."""


class VendorKeysMissing(WebenchError):
    """A selected vendor config has no key set: the run stops before any call rather than leave that config out."""


class ScorerNotConfigured(WebenchError):
    """The scorer's ``check()`` failed: a key is missing or refused, or the model settings are invalid."""


class RepeatSampleChanged(WebenchError):
    """A repeat judge pass resumed with another sample size or seed than its fixed sample was drawn with."""


class ComparerWroteAnswer(WebenchError):
    """``judge-check pairwise``: the comparing model is of a family that wrote one of the answers it would compare."""


class ModelKeyMissing(WebenchError):
    """A model to ask (a judge check's, or the agent's in a validation) has no key in the environment: nothing was
    called."""


class InvalidRunName(WebenchError):
    """A judge check's run folder name (from its suite's name and ``--name``) isn't one folder name: it has a path
    separator in it, or is ``.`` or ``..``. Nothing was written."""


class NothingToCheck(WebenchError):
    """A judge check found nothing it can check in the run: no scored answers of the kind it needs."""


class ScoringStopped(WebenchError):
    """A billing or auth failure mid-run. Carries the reason and the summary so far."""

    def __init__(self, reason: str, summary: "ScoreSummary") -> None:
        super().__init__(reason)
        self.reason = reason
        self.summary = summary


class BaseNotPinned(WebenchError):
    """``--baseline`` isn't one exact version: the base's build is in its agent config's hash, so a range could
    resolve to another build on resume, under the same hash."""


class InvalidEvidencePolicy(WebenchError):
    """The evidence policy leaves out a vendor the judge doesn't know, or every vendor it has: nothing could be
    judged under it."""


class NoNeutralEvidenceVendor(WebenchError):
    """Every evidence vendor of the scorer is behind the answer: the vendor that answered, or the vendors an agent's
    answer was written from (then ``answering_vendor`` lists them, comma-separated)."""

    def __init__(self, answering_vendor: str, allowed: tuple[str, ...]) -> None:
        super().__init__(f"no evidence vendor other than {answering_vendor!r} among {list(allowed)}")
        self.answering_vendor = answering_vendor
        self.allowed = allowed


# --- keys and storage ------------------------------------------------------------------------------------------------


class MissingKeys(WebenchError):
    """Keys a command needs aren't set. Names them all at once; never holds a value."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__(f"missing keys: {', '.join(names)}; set them in the environment or the repo's .env")
        self.names = names


class InvalidLocation(WebenchError):
    """A location is neither a local path nor ``s3://<bucket>/<prefix>`` (another scheme, or a ``.``/``..`` segment)."""

    def __init__(self, uri: str, reason: str) -> None:
        super().__init__(f"{uri}: {reason}; give a local path or s3://<bucket>/<prefix>")
        self.uri = uri


class S3Unavailable(WebenchError):
    """An ``s3://`` location was given, but boto3 isn't installed."""

    def __init__(self) -> None:
        super().__init__("s3:// locations need boto3: install webench with the `s3` extra (uv sync --extra s3)")


class S3CredentialsMissing(WebenchError):
    """No AWS credentials were found in the standard chain."""

    def __init__(self) -> None:
        super().__init__(
            "s3:// needs AWS credentials and none were found: set AWS_PROFILE (after `aws sso login` if it uses SSO) "
            "or AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
        )


class S3AccessDenied(WebenchError):
    """S3 refused a read or write. For a read it is also what S3 says for a missing object you can't list."""

    def __init__(self, uri: str) -> None:
        super().__init__(
            f"{uri}: access denied; check the path (without s3:ListBucket, S3 says this for a missing object too), "
            "then that your AWS credentials allow s3:GetObject, s3:PutObject and s3:DeleteObject there"
        )
        self.uri = uri


class S3BucketMissing(WebenchError):
    """The bucket of an ``s3://`` location doesn't exist."""

    def __init__(self, bucket: str) -> None:
        super().__init__(f"s3://{bucket}: no such bucket; check the bucket name and the AWS region")
        self.bucket = bucket


class S3Unreachable(WebenchError):
    """S3 didn't answer within the connect or read timeout."""

    def __init__(self, uri: str) -> None:
        super().__init__(f"{uri}: S3 didn't answer in time; check your network (or VPN) and run the command again")
        self.uri = uri


class DatasetManifestMissing(WebenchError):
    """A dataset location has no ``manifest.toml``."""

    def __init__(self, where: str) -> None:
        super().__init__(f"{where}: not found; a dataset needs a manifest.toml naming each file with its sha256")
        self.where = where


class InvalidDatasetManifest(WebenchError):
    """A dataset's ``manifest.toml`` is unreadable, lacks a field every file needs, or names a file outside it."""

    def __init__(self, where: str, reason: str) -> None:
        super().__init__(
            f"{where}: {reason}; every [[files]] entry needs name (a relative path inside the dataset folder), "
            "sha256 (64 hex characters), source and license"
        )
        self.where = where


class DatasetFileMissing(WebenchError):
    """The manifest names a file the dataset's location doesn't have."""

    def __init__(self, where: str, manifest: str) -> None:
        super().__init__(f"{where}: {manifest} names it, but it isn't there; add the file or fix the manifest")
        self.where = where


class NotInManifest(WebenchError):
    """Code asked a dataset for a file its manifest doesn't name: only pinned files are read."""

    def __init__(self, name: str, manifest: str) -> None:
        super().__init__(f"{name}: not in {manifest}; add it there with its sha256 to use it")
        self.name = name


class UploadOntoItself(WebenchError):
    """An upload's local target is the folder being uploaded, or inside it."""

    def __init__(self, folder: str, target: str) -> None:
        super().__init__(f"{target}: it is {folder} or inside it; upload to another folder or an s3:// location")
        self.folder = folder
        self.target = target


# --- router build ----------------------------------------------------------------------------------------------------


class UnreadableRelease(WebenchError):
    """release.toml is missing, isn't TOML, or holds a key or value its schema doesn't allow."""

    def __init__(self, path: str, reason: str, next_step: str = "fix it, or pass --release <file>") -> None:
        super().__init__(f"{path}: {reason}; {next_step}")
        self.path = path


class MissingTrainingInput(WebenchError):
    """A training input file the release names isn't pinned by the dataset's manifest."""

    def __init__(self, names: tuple[str, ...], manifest: str, setting: str) -> None:
        super().__init__(
            f"{', '.join(names)}: release.toml's {setting} names it, but {manifest} doesn't; "
            "point --datasets at the dataset that has it, or add it to that manifest with its sha256"
        )
        self.names = names


class UnreadableTrainingRow(WebenchError):
    """A training row isn't UTF-8, isn't valid JSON or fails the row's schema. Never holds the row: rows may name
    people."""

    def __init__(self, *, path: str, line: int, field: str, error_type: str) -> None:
        super().__init__(f"{path}:{line}: {field}: {error_type}; fix that row in the dataset (and its manifest sha256)")
        self.path = path
        self.line = line
        self.field = field
        self.error_type = error_type


class UnknownTrainingLabel(WebenchError):
    """A kept training row's label isn't one of the release's labels. Names the row by file and line only: the label
    of a malformed row may be any of its text."""

    def __init__(self, *, path: str, line: int, field: str, labels: tuple[str, ...]) -> None:
        super().__init__(
            f"{path}:{line}: {field}: not one of {list(labels)}; relabel that row in the dataset (and its manifest "
            "sha256), or add its label to the release's labels"
        )
        self.path = path
        self.line = line


class NoTrainingRows(WebenchError):
    """No row is left once the release's split, slice, extra and excluded sources have been applied."""

    def __init__(self) -> None:
        super().__init__(
            "no training row is left after release.toml's benchmark_slice, extra_sources and excluded_sources; "
            "check those against the dataset"
        )


class ReleaseTargetMissing(WebenchError):
    """release.toml has no table for the target being built."""

    def __init__(self, path: str, table: str) -> None:
        super().__init__(f"{path}: no [{table}] table; add it, or pass --release <file> with one")
        self.path = path
        self.table = table


class TrainExtraMissing(WebenchError):
    """A model is to be fitted, but scikit-learn (or numpy, scipy) isn't installed."""

    def __init__(self, module: str) -> None:
        super().__init__(
            f"fitting the model needs {module}: install webench with the `train` extra (uv sync --extra train)"
        )
        self.module = module


class Stage2FitFailed(WebenchError):
    """The inputs or settings cannot produce a fitted depth model."""


class Stage2SelfCheckFailed(WebenchError):
    """The exported model, loaded by web_router, doesn't score a training row as the fit did: training and routing
    would read a request differently. Names the row by its position only: rows may name people."""

    def __init__(self, *, row: int, gap: float, bound: float) -> None:
        super().__init__(
            f"training row {row}: web_router scores the exported model {gap:.3g} away from the fit (bound {bound:g}); "
            "the build wrote nothing. Check that the installed web_router splits and featurizes text as at fit time"
        )
        self.row = row
        self.gap = gap


class UnknownTrainingSource(WebenchError):
    """A training row's source has no entry in release.toml, so its version and licence can't be recorded."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__(
            f"training source {', '.join(names)} has no [tool_table.sources] entry in release.toml; add its version"
        )
        self.names = names


class UnreadableCandidate(WebenchError):
    """The out folder's candidate.json can't be read, or has a schema_version this code doesn't read."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}; move it away, or build into a new --out folder")
        self.path = path


class CandidateFileChanged(WebenchError):
    """Another artifact's file in the out folder no longer has the sha256 candidate.json recorded for it."""

    def __init__(self, path: str, artifact: str) -> None:
        super().__init__(
            f"{path}: changed since candidate.json recorded it as {artifact}'s file; rebuild {artifact} into this "
            "folder, or build into a new --out folder"
        )
        self.path = path
        self.artifact = artifact


class NotACandidate(WebenchError):
    """A folder to evaluate has no candidate.json, or no tool table recorded in it."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}; build it first: webench router build plan-tools --out {path}")
        self.path = path


class CandidateReleaseMismatch(WebenchError):
    """A candidate's file was built under other settings than the release it is evaluated with."""

    def __init__(self, path: str, settings: tuple[str, ...]) -> None:
        super().__init__(
            f"{path}: {', '.join(settings)} differs from the supplied release. "
            "Supply this artifact's original build release or rebuild it."
        )
        self.path = path
        self.settings = settings


class CandidateRefitVersionMismatch(WebenchError):
    """A held-out fold must use the same features and fit libraries as the recorded build."""

    def __init__(self, path: str, library: str, built: str | None, installed: str) -> None:
        super().__init__(
            f"{path}: refitting needs the build's {library} version (recorded {built or 'unknown'}, "
            f"installed {installed}). Use the original build environment or rebuild the candidate."
        )


class CandidateInputsMismatch(WebenchError):
    """A candidate's file was built from other input bytes than the dataset it is evaluated with pins, so a table or
    model retrained from that dataset wouldn't be the candidate's."""

    def __init__(self, path: str, inputs: tuple[str, ...]) -> None:
        super().__init__(
            f"{path}: built from other {', '.join(inputs)} than this dataset and release name; pass the --datasets "
            "and --release it was built with, or rebuild it"
        )
        self.path = path
        self.inputs = inputs


class LabelsNotScored(WebenchError):
    """The release's tool_table.labels can't be scored: one has no place on the ordinal scale, or the depth model's
    two tools aren't both among them."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: tool_table.labels {reason}")
        self.path = path


class NoRowsToScore(WebenchError):
    """A set to score has no row: its files are empty, or no row is in the benchmark slice's test split."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"set {name}: no row to score; check its files in the dataset (for the benchmark's, "
            "tool_table.benchmark_slice and the rows' split)"
        )
        self.name = name


class ReservedSetName(WebenchError):
    """A requested set uses a name already defined by the release or the benchmark."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__(
            f"--sets {', '.join(names)}: a benchmark or release set already uses that name; rename the file"
        )
        self.names = names


class NotAPairedRun(WebenchError):
    """``router e2e`` on a run without exactly one Search and one Research config of one vendor to pair."""


class ThresholdSweepUnavailable(WebenchError):
    """``router e2e --threshold-sweep`` needs a candidate with a depth model and valid thresholds."""


class ReportOverwritesInput(WebenchError):
    """The report destination aliases an input used to compute it."""


# --- router build: plan-providers (method table) ---------------------------------------------------------------------


class UnreadableBoard(WebenchError):
    """A board given to ``plan-providers`` is missing or isn't a board.json."""

    def __init__(self, where: str, reason: str) -> None:
        super().__init__(f"{where}: {reason}; give a board.json, or a run folder holding one")
        self.where = where


class BoardNotUsable(WebenchError):
    """A board isn't of the test split, or was written with no scorer: its numbers can't rank a release."""

    def __init__(self, where: str, reason: str) -> None:
        super().__init__(f"{where}: {reason}; build the board from a judged test-split run (`webench board`)")
        self.where = where


class BoardsOfTwoScorers(WebenchError):
    """The boards were judged by different scorer versions, so their qualities aren't on one scale."""

    def __init__(self, scorers: dict[str, str]) -> None:
        listed = ", ".join(f"{where} ({version})" for where, version in scorers.items())
        super().__init__(f"the boards were judged by different scorer versions: {listed}; give boards of one scorer")
        self.scorers = scorers


class BoardsOfTwoRuns(WebenchError):
    """One tool's rows come from runs of different questions or answer writers, so their qualities don't compare."""

    def __init__(self, tool: str, runs: dict[str, str]) -> None:
        listed = ", ".join(f"{where} ({run_hash})" for where, run_hash in runs.items())
        super().__init__(
            f"the {tool} rows come from boards of different runs: {listed}; "
            f"measure every {tool} tier on one suite and answer writer"
        )
        self.tool = tool
        self.runs = runs


class MethodRowsUnmeasured(WebenchError):
    """Rows release.toml lists that the boards don't measure fully: each named with what it lacks."""

    def __init__(self, problems: dict[str, str]) -> None:
        listed = "; ".join(f"{arm}: {why}" for arm, why in problems.items())
        super().__init__(f"the boards can't fill these method-table rows: {listed}")
        self.problems = problems


class ModeNotSendable(WebenchError):
    """A measured config's request is one no WebRouter mode sends, so its row could never run as measured."""

    def __init__(self, problems: dict[str, str]) -> None:
        listed = "; ".join(f"{arm}: {why}" for arm, why in problems.items())
        super().__init__(f"no WebRouter mode sends what these configs measured: {listed}")
        self.problems = problems


class UnreadablePreviousTable(WebenchError):
    """The previous release's method table can't be read, or has no rows for a tool the release carries."""

    def __init__(self, where: str, reason: str) -> None:
        super().__init__(f"{where}: {reason}; pass --previous <the last release's method_table.json>")
        self.where = where


class MethodTableRefused(WebenchError):
    """WebRouter's own loader refused the method table built: nothing is written."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"WebRouter's loader refused the method table, so nothing was written: {reason}")


# --- validation ------------------------------------------------------------------------------------------------------


class InvalidAgentConfigs(WebenchError):
    """The agent settings file is missing, isn't valid TOML, or names a setting webench can't use."""


class CandidateCheckoutMismatch(WebenchError):
    """The checkout a candidate build would be installed from isn't the commit its agent config names, has
    uncommitted changes, would get some from the run's own --out, or wasn't given: its answers wouldn't be the
    candidate's."""


class CandidateSourceAmbiguous(WebenchError):
    """``validate`` was given both candidate inputs, or neither; or a flag that only one of them takes."""


class UploadedFolderNotFinished(WebenchError):
    """An ``s3://`` folder has no ``index.json``: the upload that wrote it never finished, so it isn't read."""

    def __init__(self, uri: str) -> None:
        super().__init__(f"{uri}: no index.json, so the upload that wrote it didn't finish; build and upload it again")
        self.uri = uri


class UploadedFileChanged(WebenchError):
    """A file of an uploaded folder is missing, or doesn't match the sha256 its ``index.json`` gives."""

    def __init__(self, where: str) -> None:
        super().__init__(f"{where}: missing or not the file index.json names; upload the folder again")
        self.where = where


class CandidateFolderUnusable(WebenchError):
    """A candidate folder has no ``candidate.json``, or a file doesn't match the sha256 it records."""

    def __init__(self, where: str, reason: str) -> None:
        super().__init__(f"{where}: {reason}; rebuild it with `webench router build`")
        self.where = where


class BaselineUnavailable(WebenchError):
    """The baseline WebRouter release can't be had from PyPI: no such version, no sdist, a wrong sha256, or no
    network."""


class BaselineCannotRead(WebenchError):
    """The candidate has a file the baseline release's manifest doesn't name: that WebRouter can't read it."""

    def __init__(self, name: str, version: str) -> None:
        super().__init__(
            f"{name}: webrouter {version} doesn't read this file, so the run would test nothing; validate against a "
            "release that reads it (--baseline), or use --candidate-checkout"
        )
        self.name = name


class BaselineIgnoresArrivals(WebenchError):
    """The candidate's method table has arrival times, which the baseline release's router code doesn't rank by."""

    def __init__(self, version: str) -> None:
        super().__init__(
            f"method_table.json has arrival times (arrivals_s), which webrouter {version}'s router ignores, so the run "
            "would test an order that never ships; validate against a release that ranks by them (--baseline), or use "
            "--candidate-checkout"
        )


class IdenticalCandidate(WebenchError):
    """Every candidate file is byte for byte the baseline's: there is nothing to validate."""

    def __init__(self, version: str) -> None:
        super().__init__(
            f"every candidate file is the same as webrouter {version}'s, so there is nothing to validate; pass "
            "--allow-identical to run it as an A/A check"
        )


class CandidateBuildFailed(WebenchError):
    """The candidate WebRouter couldn't be built, or the built package failed its smoke check."""


class ReplayPlannerFailed(WebenchError):
    """A replay's planner ended before it answered: its WebRouter build didn't install, or didn't import."""

    def __init__(self, webrouter: str, log: object, tail: str) -> None:
        super().__init__(f"the replay planner for {webrouter} ended without answering; its log ({log}) ends:\n{tail}")


class ReplayPlannerTimedOut(WebenchError):
    """A replay's planner wrote nothing by its deadline: it was stopped, and nothing was reported."""

    def __init__(self, webrouter: str, log: object, seconds: float) -> None:
        super().__init__(
            f"the replay planner for {webrouter} said nothing for {seconds:g} s and was stopped; see {log}"
        )


class StageNeedsInput(WebenchError):
    """A ``validate`` stage was given without its input (``--suite`` for a paid stage, ``--calls`` for replay), or
    with a flag of the other kind of stage."""


class NoLoggedCalls(WebenchError):
    """``validate replay --calls`` names a validation folder whose answers logged no web call."""


class BenchmarkOverCap(WebenchError):
    """What a benchmark still has to ask and judge, with the reserve, doesn't fit its ``--max-usd``, or can't be
    priced: nothing is asked."""


class BenchmarkUnfinished(WebenchError):
    """A benchmark folder given to ``release run`` has no complete result or lacks a board it names: its boards
    aren't used, and no other boards stand in for them."""


class BoardsAndBenchmark(WebenchError):
    """``release run`` was given boards and a benchmark: the provider table is built from one or the other."""


class OtherWebRouterInstalled(WebenchError):
    """``router compare-depth`` was given a release or a depth model of another WebRouter than the installed one, whose
    code does the routing: its picks may not be the ones that WebRouter makes."""

    def __init__(self, what: str, version: str, installed: str, *, or_else: str = "") -> None:
        super().__init__(
            f"{what} is webrouter {version}'s, but the installed {installed} would route it and may pick other tools; "
            f"run this where webrouter {version} is installed{or_else}"
        )


class DepthAndDepthModel(WebenchError):
    """``release run`` was asked to train a depth model and given one: the candidate has one or the other."""


class DepthModelOutdated(WebenchError):
    """A depth model given to ``release run`` was trained under other inputs than the run's, so the run can't score
    it as it scores what it builds."""

    def __init__(self, folder: str, changed: list[str]) -> None:
        super().__init__(
            f"{folder}: this depth model was trained under other inputs ({', '.join(changed)}); train it again with "
            "`webench router build plan-depth` and compare it again"
        )


class BenchmarkNotReady(WebenchError):
    """A benchmark check says NO (a key, the answer writer, the judge, the suite): nothing is asked."""


class SpendCapMissing(WebenchError):
    """No ``--max-usd`` and no default for the stage in ``release.toml``: a run is never uncapped."""


class ReleaseInputsChanged(WebenchError):
    """A release run's folder was started with other inputs: continuing it would mix two candidates."""

    def __init__(self, record: str, changed: list[str]) -> None:
        super().__init__(
            f"{record}: this folder was started with other inputs ({', '.join(changed)}); put them back as they were, "
            "or give a new --out folder"
        )


# --- check -----------------------------------------------------------------------------------------------------------


class UnknownCheckStage(WebenchError):
    """``webench check --stage`` names a stage release.toml has no ``[check.stages.<name>]`` table for."""

    def __init__(self, stage: str, known: list[str]) -> None:
        have = f"it has: {', '.join(known)}" if known else "it has none"
        super().__init__(f"release.toml has no [check.stages.{stage}]; {have}")
        self.stage = stage


class RepeatVerdictsMissing(WebenchError):
    """``webench check --repeat-verdicts`` names a file that isn't there. Read as empty, it would look like a run
    with no repeat pass."""

    def __init__(self, path: str) -> None:
        super().__init__(f"{path}: no repeat verdicts file there; fix the path, or leave --repeat-verdicts out")
        self.path = path


# --- harness ---------------------------------------------------------------------------------------------------------


class InvalidHarnessSettings(WebenchError):
    """The harness settings file is missing, isn't TOML, or has a setting webench doesn't know."""


class BudgetsChanged(WebenchError):
    """A run folder's budgets were drawn from another reference run or seed than the command now gives."""


class NoReferenceAnswers(WebenchError):
    """A reference run (``--budgets-from``) has no ok no-budget Nimble MCP answers to take a typical value from."""


class HarnessCliMissing(WebenchError):
    """The coding-agent CLI a harness run needs isn't installed, or doesn't say its version."""


class MismatchedRuns(WebenchError):
    """Harness runs compared together differ in suite, harness, model or scorer version: their answers don't pair."""


class ProvidersFailing(WebenchError):
    """The provider check found backends failing that aren't on the known-fail list: a run would measure them broken."""


class ProviderCheckDidNotFinish(WebenchError):
    """The provider check ran past its time limit or ended without writing its results: no backend was confirmed."""


class HarnessConfigChanged(WebenchError):
    """A harness run folder holds its config's name under another hash (a new CLI version, say): resuming it would
    add a second config and ask every question again."""


class HarnessEnvironmentFailed(WebenchError):
    """The WebRouter build's environment a harness run uses couldn't be made or read: nothing was asked."""


class SiteExportRefused(WebenchError):
    """``webench site export`` can't write the site file from what it was given: the reason says what to change."""


class StageMismatch(WebenchError):
    """A validation stage in a release run's folder ran on another candidate or baseline than its pilot: no verdict
    covers stages of different builds."""


class OldRunFolder(WebenchError):
    """A release run's folder from before validation stages: its result names no stage, and its pilot's files are
    where this version doesn't read them. Start a new run folder."""


class StagesOutOfOrder(WebenchError):
    """A validation folder whose stages didn't run in order from the pilot, such as full without half. Run the
    missing stage first."""
