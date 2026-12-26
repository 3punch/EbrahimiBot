"""CLI entry point.

Modes:
- ``check``: lightweight poll (stdlib only, no torch). Replies to /start
  and /help, and reports ``has_work=true/false`` via $GITHUB_OUTPUT so the
  workflow only installs torch + loads the model when a prompt is pending.
- ``run``: one poll + process cycle (up to MAX_PER_RUN images, honoring
  RUN_DEADLINE_MINUTES). Used by the workflow's manual "once" mode and for
  one-shot local runs.
- ``loop``: supervisor-style always-on mode (see ``Poller.run_loop``):
  long-polls, loads the model once and reuses it, retries transient Bale
  failures with backoff, exits cleanly at LOOP_MAX_MINUTES (0 = forever,
  the local default) or when new code lands on the remote main branch.
  This is the mode the GitHub Actions workflow runs 24/7-style: hourly
  cron starts/replaces a ~340-minute job, the next job queues behind it.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .client import BaleClient, BaleError
from .poller import Poller, PollerConfig

BOT_COMMIT_PREFIX = "chore(bot): advance bale offset"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float = 0.0) -> float:
    raw = os.environ.get(name)
    return default if raw in (None, "") else float(raw)


def _git(args: list[str], repo_dir: str | Path = ".") -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return result.stdout


def _git_commit_state(state_file: Path, repo_dir: str | Path = ".") -> None:
    """Commit + push bot_state.json (best-effort; used by the long-lived
    Actions job so a hard-killed job only loses work since the last prompt,
    not since the job started). Raises on failure -- callers swallow/log."""
    if not _git(["status", "--porcelain", "--", str(state_file)], repo_dir).strip():
        return
    _git(["add", str(state_file)], repo_dir)
    _git(["commit", "-m", f"{BOT_COMMIT_PREFIX} [skip ci]"], repo_dir)
    ref = os.environ.get("GITHUB_REF_NAME", "main")
    _git(["fetch", "origin", ref], repo_dir)
    _git(["rebase", "FETCH_HEAD"], repo_dir)
    _git(["push", "origin", f"HEAD:{ref}"], repo_dir)


def _make_remote_changed_checker(repo_dir: str | Path = ".", every_calls: int = 20):
    """Return a ``should_stop`` callable for ``run_loop``: every
    ``every_calls`` polls (~10 min at a 30s long-poll), check whether main
    gained a *code* commit since this job started (``$GITHUB_SHA``) and
    exit cleanly so the queued successor job deploys it -- the
    ``remote_changed`` idea from ircbot's run_bot.sh.

    Unlike ircbot we must ignore our own offset commits (they also move
    main forward), so commits whose subject starts with
    ``BOT_COMMIT_PREFIX`` don't count. Any git failure -> keep running.
    Only active on main inside Actions (needs GITHUB_SHA + CHECK_REMOTE_MAIN).
    """
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        if calls["n"] % every_calls != 0:
            return False
        sha = os.environ.get("GITHUB_SHA", "")
        if not sha or os.environ.get("GITHUB_REF_NAME", "") != "main":
            return False
        try:
            _git(["fetch", "-q", "origin", "main"], repo_dir)
            subjects = _git(
                ["log", "--format=%s", f"{sha}..FETCH_HEAD"], repo_dir
            ).splitlines()
        except Exception:
            return False
        return any(
            subject.strip() and not subject.startswith(BOT_COMMIT_PREFIX)
            for subject in subjects
        )

    return should_stop


def _build_poller() -> Poller:
    config = PollerConfig.from_env()
    if not config.token:
        raise BaleError(
            "BALE_BOT_TOKEN is not set. Create a bot via @botfather in Bale, "
            "then set the token (GitHub secret or environment variable)."
        )
    state_hook = None
    if _env_bool("STATE_COMMIT_EVERY_PROMPT"):
        state_hook = lambda: _git_commit_state(config.state_file)  # noqa: E731
    return Poller(
        BaleClient(config.token, base_url=config.api_base_url),
        config,
        state_hook=state_hook,
    )


def _fmt(summary) -> str:
    return (
        f"fetched={summary.fetched} processed={summary.processed} "
        f"skipped={summary.skipped} help={summary.help_replied} "
        f"attempted={summary.attempted} generated={summary.generated} "
        f"errors={summary.errors} has_work={str(summary.has_work).lower()}"
    )


def _write_github_output(has_work: bool) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"has_work={'true' if has_work else 'false'}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bale_bot", description="Bale image-generation bot")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check", help="poll only; report whether image work is pending")
    sub.add_parser("run", help="poll once and process pending prompts")
    sub.add_parser("loop", help="local always-on long-polling loop (supervisor-style)")
    args = parser.parse_args(argv)

    try:
        poller = _build_poller()
        if args.mode == "check":
            summary = poller.run_once(check_only=True, poll_timeout=0)
            print(f"[check] {_fmt(summary)}", flush=True)
            _write_github_output(summary.has_work)
        elif args.mode == "run":
            summary = poller.run_once(check_only=False, poll_timeout=0)
            print(f"[run] {_fmt(summary)}", flush=True)
        else:  # loop
            print("[loop] running (Ctrl+C to stop)…", flush=True)
            should_stop = (
                _make_remote_changed_checker() if _env_bool("CHECK_REMOTE_MAIN") else None
            )
            summary = poller.run_loop(
                max_minutes=_env_float("LOOP_MAX_MINUTES"),
                poll_timeout=30,
                should_stop=should_stop,
            )
            print(f"[loop] exited cleanly: {_fmt(summary)}", flush=True)
    except BaleError as exc:
        print(f"[error] {exc}", file=sys.stderr, flush=True)
        return 2
    except ValueError as exc:
        print(f"[error] invalid configuration: {exc}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        print("[loop] stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
