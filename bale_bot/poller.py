"""Update processing: turn Bale messages into generated images.

Offset semantics (Bale/Telegram style): ``state.offset`` is the id of the
first update we still want to see. After an update is fully handled we set
``offset = update_id + 1`` and persist it to ``bot_state.json``. On GitHub
Actions the workflow commits that file back to the repo, which is how the
ephemeral runner remembers where it stopped.

Poison-proofing: if generation/sending a single prompt fails, we reply with
an error and still advance the offset, so one bad prompt can never block
the queue forever. The trade-off is at-most-once delivery for that prompt.
"""

from __future__ import annotations

import io
import json
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from .generator import PRESETS, CpuImageGenerator, GeneratorConfig, preset_config

HELP_TEXT = (
    "سلام! 🎨\n"
    "پرامپتت رو برام بفرست تا برات تصویر بسازم.\n\n"
    "مثال:\n"
    "a red fox standing in fresh snow, golden hour, photorealistic\n\n"
    "یا با دستور:\n"
    "/generate a cozy cabin in the mountains at night\n\n"
    "برای کلیپ ویدیویی (عکس شروع و عکس پایان):\n"
    "/cinema a lake at sunrise, wide shot | same lake, close to the water, golden light\n\n"
    "⚠️ مدل روی CPU اجرا می‌شه و انگلیسی‌فهمه؛ پرامپت انگلیسی نتیجه‌ی خیلی بهتری می‌ده.\n"
    "هر تصویر بسته به مدل چند دقیقه طول می‌کشه."
)
EMPTY_PROMPT_TEXT = "پرامپت خالیه! بعد از /generate بنویس چی می‌خوای، مثلاً:\n/generate a cat astronaut"
EMPTY_CINEMA_TEXT = "پرامپت خالیه! بعد از /cinema بنویس چی می‌خوای، مثلاً:\n/cinema a lake at sunrise | same lake at sunset"
GENERATING_TEXT = "🎨 در حال تولید تصویر… چند لحظه صبر کن."
CINEMA_GENERATING_TEXT = "🎬 در حال ساخت کلیپ سینمایی… اول و آخر کار جنریت می‌شه، بعد فریم‌های میانی بینشون ساخته می‌شه؛ چند دقیقه طول می‌کشه."
ERROR_TEXT = "متأسفانه تولید این تصویر ناموفق بود 😕 پرامپت دیگه‌ای امتحان کن."
CINEMA_ERROR_TEXT = "متأسفانه ساخت این کلیپ ناموفق بود 😕 پرامپت دیگه‌ای امتحان کن."

GENERATE_COMMANDS = {"/generate", "/gen", "/imagine", "/img"}
CINEMA_COMMANDS = {"/cinema", "/photo2video"}
HELP_COMMANDS = {"/start", "/help"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw in (None, "") else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw in (None, "") else float(raw)


def _env_int_or_none(name: str) -> int | None:
    raw = os.environ.get(name)
    return None if raw in (None, "") else int(raw)


def _env_float_or_none(name: str) -> float | None:
    raw = os.environ.get(name)
    return None if raw in (None, "") else float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class PollerConfig:
    token: str = ""
    api_base_url: str = "https://tapi.bale.ai/bot"
    state_file: Path = Path("bot_state.json")
    # Model preset ("sd15" | "ssd1b", see generator.PRESETS). The fields
    # below are explicit overrides; None/""/0 means "take it from the preset".
    model_preset: str = "ssd1b"
    model_id: str | None = None
    lora_id: str | None = None  # "none" env -> "" (disable the LCM-LoRA)
    image_size: int | None = None
    num_steps: int | None = None
    guidance_scale: float | None = None
    negative_prompt: str = ""
    max_per_run: int = 3
    max_prompt_chars: int = 500
    respond_plain_in_groups: bool = False
    # Soft deadline for one-shot `run` invocations (minutes, 0 = no
    # deadline). Checked between prompts: when exceeded, run_once stops
    # cleanly with the offset pointing at the next pending prompt, instead
    # of being hard-killed by the workflow timeout mid-generation (which
    # would skip the offset-commit step and duplicate replies).
    run_deadline_minutes: float = 0.0

    def validate(self) -> None:
        if self.model_preset not in PRESETS:
            raise ValueError(
                f"MODEL_PRESET must be one of {sorted(PRESETS)}, got {self.model_preset!r}"
            )
        if self.image_size is not None and (self.image_size <= 0 or self.image_size % 8 != 0):
            raise ValueError(f"IMAGE_SIZE must be a positive multiple of 8, got {self.image_size}")
        if self.num_steps is not None and self.num_steps < 1:
            raise ValueError(f"IMAGE_STEPS must be >= 1, got {self.num_steps}")
        if self.max_per_run < 1:
            raise ValueError(f"MAX_PER_RUN must be >= 1, got {self.max_per_run}")
        if self.run_deadline_minutes < 0:
            raise ValueError(f"RUN_DEADLINE_MINUTES must be >= 0, got {self.run_deadline_minutes}")

    @classmethod
    def from_env(cls) -> "PollerConfig":
        raw_lora = os.environ.get("LORA_ID")
        if raw_lora in (None, ""):
            lora_id = None  # from preset
        elif raw_lora.strip().lower() in ("none", "off", "no"):
            lora_id = ""  # explicitly disabled
        else:
            lora_id = raw_lora
        cfg = cls(
            token=os.environ.get("BALE_BOT_TOKEN", ""),
            api_base_url=os.environ.get("BALE_API_BASE_URL", cls.api_base_url),
            state_file=Path(os.environ.get("STATE_FILE", "bot_state.json")),
            model_preset=os.environ.get("MODEL_PRESET") or cls.model_preset,
            model_id=os.environ.get("MODEL_ID") or None,
            lora_id=lora_id,
            image_size=_env_int_or_none("IMAGE_SIZE"),
            num_steps=_env_int_or_none("IMAGE_STEPS"),
            guidance_scale=_env_float_or_none("IMAGE_GUIDANCE"),
            negative_prompt=os.environ.get("NEGATIVE_PROMPT", ""),
            max_per_run=_env_int("MAX_PER_RUN", cls.max_per_run),
            max_prompt_chars=_env_int("MAX_PROMPT_CHARS", cls.max_prompt_chars),
            respond_plain_in_groups=_env_bool("RESPOND_TO_PLAIN_TEXT_IN_GROUPS", False),
            run_deadline_minutes=_env_float("RUN_DEADLINE_MINUTES", cls.run_deadline_minutes),
        )
        cfg.validate()
        return cfg

    def generator_config(self) -> GeneratorConfig:
        """Resolve preset + explicit overrides into a concrete config."""
        base = preset_config(self.model_preset)
        overrides = {}
        if self.model_id is not None:
            overrides["model_id"] = self.model_id
        if self.lora_id is not None:
            overrides["lora_id"] = self.lora_id
        if self.image_size is not None:
            overrides["image_size"] = self.image_size
        if self.num_steps is not None:
            overrides["num_steps"] = self.num_steps
        if self.guidance_scale is not None:
            overrides["guidance_scale"] = self.guidance_scale
        return replace(base, **overrides)


@dataclass
class State:
    offset: int | None = None

    @classmethod
    def load(cls, path: Path) -> "State":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            offset = data.get("offset")
            return cls(offset=int(offset) if offset is not None else None)
        except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
            # Missing/corrupt state = start from the oldest unconfirmed
            # update. Worst case a /start help reply is duplicated.
            return cls()

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps({"offset": self.offset}, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)


@dataclass
class ParsedMessage:
    kind: str  # "help" | "prompt" | "cinema" | "ignore"
    chat_id: object = None
    message_id: int | None = None
    prompt: str = ""
    prompt_end: str = ""  # /cinema only: text after "|" (end-state prompt)


def parse_message(message: dict | None, config: PollerConfig) -> ParsedMessage:
    """Classify one Bale ``message`` object.

    Private chats: any text is treated as a prompt (personal-bot UX).
    Groups/channels: only explicit commands are answered (unless
    ``respond_plain_in_groups`` is set), so the bot doesn't spam group chats.
    """
    if not message:
        return ParsedMessage(kind="ignore")
    sender = message.get("from") or {}
    if sender.get("is_bot"):
        return ParsedMessage(kind="ignore")
    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    text = (message.get("text") or "").strip()
    if chat_id is None or not text:
        return ParsedMessage(kind="ignore")

    first_token = text.split(maxsplit=1)[0]
    command = first_token.lower().split("@")[0]  # strip "/cmd@BotName"
    base = ParsedMessage(kind="ignore", chat_id=chat_id, message_id=message.get("message_id"))

    if command in HELP_COMMANDS:
        base.kind = "help"
        return base
    if command in GENERATE_COMMANDS:
        base.kind = "prompt"
        base.prompt = text[len(first_token):].strip()[: config.max_prompt_chars]
        return base
    if command in CINEMA_COMMANDS:
        base.kind = "cinema"
        # "/cinema <start prompt> | <end prompt>" — the pipe separates the
        # opening frame description from the closing frame description.
        start_part, sep, end_part = text[len(first_token):].strip().partition("|")
        base.prompt = start_part.strip()[: config.max_prompt_chars]
        base.prompt_end = end_part.strip()[: config.max_prompt_chars] if sep else ""
        return base

    is_group = chat.get("type") in ("group", "supergroup", "channel")
    if is_group and not config.respond_plain_in_groups:
        return base
    base.kind = "prompt"
    base.prompt = text[: config.max_prompt_chars]
    return base


@dataclass
class RunSummary:
    fetched: int = 0
    processed: int = 0
    skipped: int = 0
    help_replied: int = 0
    attempted: int = 0
    generated: int = 0
    errors: int = 0
    has_work: bool = False  # True if any image-generation work was found


def _default_cinema_renderer(generator, start_prompt: str, end_prompt: str, seed: int) -> bytes:
    """Lazy import: cinema pulls in PIL/imageio, which the cheap check
    phase and plain text-to-image runs should never pay for."""
    from .cinema import render_cinema_video

    return render_cinema_video(generator, start_prompt, end_prompt, seed)


class Poller:
    def __init__(
        self,
        client,
        config: PollerConfig,
        generator_factory=None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        state_hook: Callable[[], None] | None = None,
        cinema_renderer=None,
    ) -> None:
        self._client = client
        self._config = config
        self._state = State.load(config.state_file)
        self._gen_config = config.generator_config()
        self._generator_factory = generator_factory or (
            lambda: CpuImageGenerator(self._gen_config)
        )
        self._generator = None
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        # Called after every persisted offset (e.g. git-commit the state
        # file from inside a long-lived GitHub Actions job). Best-effort:
        # hook failures are logged, never fatal to polling.
        self._state_hook = state_hook
        self._cinema_renderer = cinema_renderer or _default_cinema_renderer

    @property
    def state(self) -> State:
        return self._state

    def _save_state(self) -> None:
        self._state.save(self._config.state_file)
        if self._state_hook is not None:
            try:
                self._state_hook()
            except Exception as exc:  # noqa: BLE001 - hook is best-effort
                print(f"[bot] state hook failed (non-fatal): {exc!r}", flush=True)

    def _generator_once(self):
        if self._generator is None:
            self._generator = self._generator_factory()
        return self._generator

    # ------------------------------------------------------------ one prompt
    def _handle_prompt(self, parsed: ParsedMessage) -> bool:
        """Generate + send one image. Returns True on success."""
        if not parsed.prompt:
            self._client.send_message(parsed.chat_id, EMPTY_PROMPT_TEXT, parsed.message_id)
            return False
        try:
            self._client.send_message(parsed.chat_id, GENERATING_TEXT, parsed.message_id)
        except Exception:
            pass  # cosmetic only
        try:
            self._client.send_chat_action(parsed.chat_id, "upload_photo")
        except Exception:
            pass  # cosmetic only

        seed = secrets.randbelow(2**31)
        image = self._generator_once().generate(
            parsed.prompt, seed, negative_prompt=self._config.negative_prompt
        )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        caption = (
            f"🎨 {parsed.prompt}\n"
            f"seed: {seed} | {self._gen_config.image_size}px | {self._gen_config.num_steps} steps"
        )
        self._client.send_photo(
            parsed.chat_id,
            buffer.getvalue(),
            filename=f"image-{seed}.jpg",
            caption=caption,
            reply_to_message_id=parsed.message_id,
        )
        return True

    def _handle_cinema(self, parsed: ParsedMessage) -> bool:
        """Generate start/end frames + morph intermediates, send as video."""
        if not parsed.prompt:
            self._client.send_message(parsed.chat_id, EMPTY_CINEMA_TEXT, parsed.message_id)
            return False
        try:
            self._client.send_message(parsed.chat_id, CINEMA_GENERATING_TEXT, parsed.message_id)
        except Exception:
            pass  # cosmetic only
        try:
            self._client.send_chat_action(parsed.chat_id, "upload_video")
        except Exception:
            pass  # cosmetic only

        seed = secrets.randbelow(2**31)
        generator = self._generator_once()
        video_bytes = self._cinema_renderer(generator, parsed.prompt, parsed.prompt_end, seed)
        caption = (
            f"🎬 {parsed.prompt}\n"
            f"seed: {seed} | cinema start→end generated frames"
        )
        self._client.send_video(
            parsed.chat_id,
            video_bytes,
            filename=f"cinema-{seed}.mp4",
            caption=caption,
            reply_to_message_id=parsed.message_id,
        )
        return True

    # ------------------------------------------------------------------ run
    def run_once(
        self,
        check_only: bool = False,
        poll_timeout: int = 0,
        deadline_seconds: float | None = None,
    ) -> RunSummary:
        """Fetch one batch of updates and handle them in order.

        ``check_only=True`` (used by the GitHub Actions "check" step): reply
        to /start//help and skip non-image updates that come *before* the
        first image prompt, but stop at the first image prompt without
        advancing past it. That tells the workflow "the heavy model is
        needed" while the offset still points at the pending prompt, so the
        follow-up ``run`` step re-fetches it reliably from Bale.

        ``deadline_seconds`` (defaults to ``RUN_DEADLINE_MINUTES`` from the
        config; 0 = no deadline): checked *between* prompts. Once exceeded,
        stop with the offset pointing at the next pending prompt so the
        caller can exit cleanly. A single in-flight generation cannot be
        interrupted, so it may overrun the deadline by one image.
        """
        if deadline_seconds is None:
            deadline_seconds = self._config.run_deadline_minutes * 60 or None
        started = self._clock()
        summary = RunSummary()
        updates = self._client.get_updates(
            offset=self._state.offset, limit=100, timeout=poll_timeout
        )
        summary.fetched = len(updates)

        for update in updates:
            update_id = update.get("update_id")
            if update_id is None:
                continue
            parsed = parse_message(update.get("message"), self._config)

            if parsed.kind in ("prompt", "cinema"):
                summary.has_work = True
                if check_only:
                    break  # leave offset at this update for the run step
                if summary.attempted >= self._config.max_per_run:
                    break  # queue the rest for the next invocation
                if deadline_seconds and self._clock() - started >= deadline_seconds:
                    break  # soft deadline: exit cleanly, prompt stays queued
                summary.attempted += 1
                handler = self._handle_prompt if parsed.kind == "prompt" else self._handle_cinema
                error_text = ERROR_TEXT if parsed.kind == "prompt" else CINEMA_ERROR_TEXT
                try:
                    if handler(parsed):
                        summary.generated += 1
                except Exception as exc:  # noqa: BLE001 - one bad prompt must not block the queue
                    summary.errors += 1
                    print(f"[bot] {parsed.kind} failed for update {update_id}: {exc}", flush=True)
                    try:
                        self._client.send_message(parsed.chat_id, error_text, parsed.message_id)
                    except Exception:
                        pass
            elif parsed.kind == "help":
                # If Bale is unreachable here, let it raise: the offset is
                # not advanced, so the next run retries this update.
                self._client.send_message(parsed.chat_id, HELP_TEXT, parsed.message_id)
                summary.help_replied += 1
            else:
                summary.skipped += 1

            self._state.offset = int(update_id) + 1
            self._save_state()
            summary.processed += 1

        return summary

    # ------------------------------------------------------------- supervisor
    def run_loop(
        self,
        max_minutes: float = 0,
        poll_timeout: int = 30,
        should_stop: Callable[[], bool] | None = None,
    ) -> RunSummary:
        """Supervisor-style polling loop (the ``run_bot.sh`` pattern from
        3punch/ircbot, in-process): poll until the soft deadline, retry
        transient Bale/network failures with exponential backoff instead of
        dying, and exit cleanly when ``should_stop`` fires (e.g. a new code
        commit landed on main and the queued successor job should take
        over). ``max_minutes=0`` means run forever (local use).
        """
        aggregate = RunSummary()
        started = self._clock()
        deadline = started + max_minutes * 60 if max_minutes > 0 else None
        failures = 0
        while deadline is None or self._clock() < deadline:
            if should_stop is not None and should_stop():
                print("[loop] stop requested (new code on remote?); exiting cleanly", flush=True)
                break
            try:
                summary = self.run_once(poll_timeout=poll_timeout)
            except Exception as exc:  # noqa: BLE001 - supervisor must survive poll failures
                failures += 1
                wait = min(120, 5 * 2 ** (failures - 1))  # 5s, 10s, 20s ... cap 120s
                print(f"[loop] poll failed ({exc!r}); retry in {wait}s", flush=True)
                self._sleep(wait)
                continue
            failures = 0
            aggregate.fetched += summary.fetched
            aggregate.processed += summary.processed
            aggregate.skipped += summary.skipped
            aggregate.help_replied += summary.help_replied
            aggregate.attempted += summary.attempted
            aggregate.generated += summary.generated
            aggregate.errors += summary.errors
            aggregate.has_work = aggregate.has_work or summary.has_work
            if summary.fetched:
                print(
                    f"[loop] fetched={summary.fetched} processed={summary.processed} "
                    f"attempted={summary.attempted} generated={summary.generated} "
                    f"errors={summary.errors}",
                    flush=True,
                )
            if poll_timeout == 0:
                self._sleep(0.1)  # avoid a busy spin against instant fake/empty polls
        return aggregate
