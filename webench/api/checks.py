"""The dry-run checks: vendor keys, answer writer, judge, judge keys, suite, run folder.

They name keys, never their values. A check that can't be made says NO with the reason.
"""

import importlib
from pathlib import Path

from webench import config, datasets, llm
from webench.answer_writer import key_env, wire_model
from webench.api.layout import VENDOR_CONFIGS_FILE, data_sets_dir, load_configs
from webench.api.models import Check, Env, RunRequest
from webench.api.setup import KEYS_ADVICE, missing_vendor_keys, run_setup
from webench.errors import InvalidPairTools, WebenchError
from webench.models import uses_answer_writer
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.secrets import redactor
from webench.store import RunFolder, read_manifest
from webench.vendors.keys import judge_keys, missing_judge_keys, secret_values


def selected(root: Path, configs: config.VendorConfigs, request: RunRequest) -> list[config.VendorConfig]:
    """The configs ``run`` would select (``run_setup``'s, so the opt-in ones of the tier table the run asks by);
    when the run can't be set up (no suite, say: its own check says why), those named or not opt-in."""
    try:
        return list(run_setup(root, request).selected)
    except InvalidPairTools:
        raise
    except WebenchError:
        return configs.select(request.vendor_configs, tool=request.tool)


def _vendor_keys_check(root: Path, configs: config.VendorConfigs, request: RunRequest, env: Env) -> Check:
    """Every selected config needs its key, named or not: ``run`` refuses to start without one (VendorKeysMissing)."""
    try:
        picked = selected(root, configs, request)
    except WebenchError as error:
        return Check(name="vendor keys", ok=False, detail=str(error))
    if missing := missing_vendor_keys(picked, env):
        return Check(name="vendor keys", ok=False, detail=f"missing: {missing} ({KEYS_ADVICE})")
    detail = ", ".join(chosen.name for chosen in picked) or "no vendor config selected"
    return Check(name="vendor keys", ok=bool(picked), detail=detail)


def _needs_answer_writer(root: Path, configs: config.VendorConfigs | None, request: RunRequest) -> bool:
    """Whether a selected config uses the answer writer (``VendorConfig.uses_answer_writer``): every search, and
    research only by search. When the selection can't be read, as the tool does."""
    if configs is None:
        return uses_answer_writer(request.tool)
    try:
        return any(chosen.uses_answer_writer for chosen in selected(root, configs, request))
    except WebenchError:
        return uses_answer_writer(request.tool)


def _answer_writer_check(configs: config.VendorConfigs | None, env: Env) -> Check:
    if configs is None:
        return Check(name="answer writer", ok=False, detail=f"needs a valid {VENDOR_CONFIGS_FILE}")
    answer_writer = configs.answer_writer
    key = key_env(answer_writer.vendor)
    prompt_ok = (config.STATICS / answer_writer.prompt).is_file()  # its sha256 was checked when the configs loaded
    problems = [f"{key} missing"] if not env.get(key, "").strip() else []
    problems += [] if prompt_ok else [f"prompt file {answer_writer.prompt} missing"]
    refused = llm.refused_params(
        wire_model(answer_writer), temperature=answer_writer.temperature, max_tokens=answer_writer.max_tokens
    )
    problems += [f"{refused.rstrip('.')}: fix [answer_writer] in {VENDOR_CONFIGS_FILE}"] if refused else []
    ready = f"{answer_writer.vendor}/{answer_writer.model}, {key} set, prompt sha256 ok"
    detail = "; ".join(problems) or f"{ready}, reads results as {answer_writer.results_as}"
    return Check(name="answer writer", ok=not problems, detail=detail)


def _judge_check() -> Check:
    try:
        web_evals = importlib.import_module("web_evals")  # judge/'s package, when installed
    except ImportError as error:
        return Check(name="judge", ok=False, detail=f"web_evals doesn't import ({error}); you can run, but not judge")
    return Check(name="judge", ok=True, detail=f"web_evals {getattr(web_evals, '__version__', 'unknown')}")


def _judge_keys_check(env: Env, evidence: EvidencePolicy) -> Check:
    if missing := missing_judge_keys(env, evidence.exclude):
        return Check(name="judge keys", ok=False, detail=f"missing: {', '.join(missing)} (you can run, but not judge)")
    return Check(name="judge keys", ok=True, detail=", ".join(judge_keys(evidence.exclude)) + " set")


def _suite_check(root: Path, suite_name: str | None) -> tuple[Check, str | None]:
    """The suite's check, and the name of the suite once it loads (None when it doesn't)."""
    if not suite_name:
        return Check(name="suite", ok=False, detail="no --suite given"), None
    try:
        suite = datasets.load_suite(suite_name, data_sets=data_sets_dir(root))
    except (WebenchError, OSError) as error:
        return Check(name="suite", ok=False, detail=str(error)), None
    return Check(name="suite", ok=True, detail=f"{suite.name}: {len(suite.files)} files, sha256 ok"), suite.name


def _run_folder_and_suite_checks(root: Path, request: RunRequest) -> list[Check]:
    """The resumed folder's check (with ``--run``), then the suite's: the one asked for, else the folder's. The
    folder ran the suite asked for when their names match (``--suite`` also takes a path, which is never the name);
    a suite that doesn't load is the suite check's NO, not the folder's."""
    if request.run is None:
        return [_suite_check(root, request.suite)[0]]
    try:
        manifest = read_manifest(RunFolder(request.run))
    except (WebenchError, OSError) as error:
        folder_check = Check(name="run folder", ok=False, detail=f"{request.run}: {error}")
        return [folder_check, _suite_check(root, request.suite)[0]]
    suite_ref = request.suite or datasets.run_suite_ref(manifest, data_sets_dir(root))  # run.json's path, as run_setup
    suite_check, asked = _suite_check(root, suite_ref)
    ok = asked is None or asked == manifest.suite
    detail = f"{request.run}: suite {manifest.suite}" + ("" if ok else f", not {asked}")
    return [Check(name="run folder", ok=ok, detail=detail), suite_check]


def checks(root: Path, request: RunRequest, env: Env, evidence: EvidencePolicy = DEFAULT_POLICY) -> list[Check]:
    """The dry-run checks: vendor keys, answer writer, judge, judge keys (of a judge under ``evidence``), suite, run
    folder."""
    configs: config.VendorConfigs | None = None
    try:
        configs = load_configs(root)
        vendor_keys = _vendor_keys_check(root, configs, request, env)
    except WebenchError as error:
        vendor_keys = Check(name="vendor keys", ok=False, detail=str(error))
    found = [
        vendor_keys,
        *([_answer_writer_check(configs, env)] if _needs_answer_writer(root, configs, request) else []),
        _judge_check(),
        _judge_keys_check(env, evidence),
        *_run_folder_and_suite_checks(root, request),
    ]
    redact = redactor(secret_values(env))
    return [check.model_copy(update={"detail": redact(check.detail)}) for check in found]
