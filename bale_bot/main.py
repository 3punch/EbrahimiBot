"""CLI entry point.

Modes:
- ``check``: lightweight poll (stdlib only, no torch). Replies to /start
  and /help, and reports ``has_work=true/false`` via $GITHUB_OUTPUT so the
  workflow only installs torch + loads the model when a prompt is pending.
- ``run``: one poll + process cycle (up to MAX_PER_RUN images). Used by
  GitHub Actions after a positive ``check``, and handy for one-shot local runs.
- ``loop``: local always-on mode. Long-polls forever and loads the model
  once, reusing it for every prompt. This is the mode to use on your own
  machine/server if you outgrow GitHub Actions' latency.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from .client import BaleClient, BaleError
from .poller import Poller, PollerConfig


def _build_poller() -> Poller:
    config = PollerConfig.from_env()
    if not config.token:
        raise BaleError(
            "BALE_BOT_TOKEN is not set. Create a bot via @botfather in Bale, "
            "then set the token (GitHub secret or environment variable)."
        )
    return Poller(BaleClient(config.token), config)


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
    sub.add_parser("loop", help="local always-on long-polling loop")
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
            while True:
                summary = poller.run_once(check_only=False, poll_timeout=30)
                if summary.fetched:
                    print(f"[loop] {_fmt(summary)}", flush=True)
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
