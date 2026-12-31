"""What ``webench run`` and ``webench judge`` print about a result, and what they say to do next."""

from webench.api import JudgeOutcome, JudgeWithout, Plan, RunOutcome

ERROR_CHARS = 300  # how much of a failed call's error to print: a vendor's can be a whole page


def _one_line(error: str) -> str:
    return " ".join(error.split())[:ERROR_CHARS]


def print_run_dir(out: Plan | RunOutcome) -> None:
    """The run's folder, and a note when it isn't the one ``--name`` asked for."""
    print(out.run_dir)
    if out.named_folder:
        print(
            f"note: not {out.named_folder}: {out.run_dir.name} already has this suite and answer writer, so it is "
            "resumed and no answer is paid for twice"
        )


def print_run(out: RunOutcome) -> None:
    """What a run did: per vendor config, why calls failed, and what to do about it."""
    print_run_dir(out)
    counts = out.counts
    print(f"{counts.ok} ok, {counts.vendor_error} vendor_error, {counts.our_error} our_error, {counts.pending} pending")
    for row in out.rows:
        counts = row.counts
        print(
            f"  {row.vendor_config:28} {counts.ok} ok, {counts.vendor_error} vendor_error, {counts.our_error} our_error"
        )
        if row.first_our_error:
            print(f"    first our_error: {_one_line(row.first_our_error)}")
    if out.stopped:
        print(f"stopped: {out.stopped}")
    if out.not_run:
        print(f"{out.not_run} not run (the run was cancelled or stopped at its cap, or their vendor was paused)")
    if out.counts.our_error > out.needs_retry_failed:
        print(
            "Fix the cause of each our_error first: a refused key or an account out of credit fails again. Then "
            "run the same command with --run <folder> to resume."
        )
    elif out.counts.pending or out.not_run:
        print("Some vendor calls ended pending or never ran: run the same command with --run <folder> to resume.")
    if out.first_blank_error:
        print(
            f"{out.needs_retry_failed} blank answer-writer replies aren't asked again by a plain resume. The "
            f"first: {_one_line(out.first_blank_error)}\n"
            "If it names max_tokens, raise it in vendor_configs.toml and start a new run: this folder can't be "
            "resumed with another max_tokens. If not, resume with --run <folder> --retry-failed, which asks "
            "vendor_error calls again too."
        )


def print_judge(out: JudgeOutcome) -> None:
    """What a judge pass did, why answers stayed unscored, and what to do about it."""
    print(out.run_dir)
    print(f"{out.scorer_version} {out.judge_pass} pass: {out.scored} scored, {out.unscored} not scored")
    if out.unscored:
        print(f"first reason: {out.first_error}")
        print("Fix the cause (often a judge or evidence vendor out of credit) and run `webench judge` again.")
    if out.without_refused:
        _print_judge_without(out.without_refused)


def _print_judge_without(option: JudgeWithout) -> None:
    """How to go on without the evidence vendors that can't be used, and what that costs."""
    print(
        "Or judge without the evidence vendors that refused or have no key: add --exclude-evidence "
        f"{' '.join(option.exclude_evidence)}. It judges "
        f"{option.answers} answers into a verdict file of their own, not comparable with the full set's."
    )
    if option.scored_again:
        print(f"  {option.scored_again} of them are already scored and are paid for again; --max-usd caps it.")
    if option.no_neutral:
        print(f"  {option.no_neutral} more answers stay unscored: the only evidence vendor left wrote them.")
    if option.other_scorer_versions:
        print(
            f"  This folder also has verdicts from {', '.join(option.other_scorer_versions)}, so `webench board` "
            "then needs --scorer-version."
        )
