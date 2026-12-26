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
from dataclasses import dataclass, field
from pathlib import Path

from .generator import CpuImageGenerator, GeneratorConfig

HELP_TEXT = (
    "سلام! 🎨\n"
    "پرامپتت رو برام بفرست تا برات تصویر بسازم.\n\n"
    "مثال:\n"
    "a red fox standing in fresh snow, golden hour, photorealistic\n\n"
    "یا با دستور:\n"
    "/generate a cozy cabin in the mountains at night\n\n"
    "⚠️ مدل روی CPU اجرا می‌شه و انگلیسی‌فهمه؛ پرامپت انگلیسی نتیجه‌ی خیلی بهتری می‌ده.\n"
    "هر تصویر حدود ۱ تا ۲ دقیقه طول می‌کشه و بات روی GitHub Actions هر چند دقیقه یک‌بار صف رو چک می‌کنه."
)
EMPTY_PROMPT_TEXT = "پرامپت خالیه! بعد از /generate بنویس چی می‌خوای، مثلاً:\n/generate a cat astronaut"
GENERATING_TEXT = "🎨 در حال تولید تصویر… چند لحظه صبر کن."
ERROR_TEXT = "متأسفانه تولید این تصویر ناموفق بود 😕 پرامپت دیگه‌ای امتحان کن."

GENERATE_COMMANDS = {"/generate", "/gen", "/imagine", "/img"}
HELP_COMMANDS = {"/start", "/help"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw in (None, "") else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw in (None, "") else float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class PollerConfig:
    token: str = ""
    state_file: Path = Path("bot_state.json")
    model_id: str = "runwayml/stable-diffusion-v1-5"
    lora_id: str = "latent-consistency/lcm-lora-sdv1-5"
    image_size: int = 512
    num_steps: int = 8
    guidance_scale: float = 1.0
    negative_prompt: str = ""
    max_per_run: int = 3
    max_prompt_chars: int = 500
    respond_plain_in_groups: bool = False

    def validate(self) -> None:
        if self.image_size <= 0 or self.image_size % 8 != 0:
            raise ValueError(f"IMAGE_SIZE must be a positive multiple of 8, got {self.image_size}")
        if self.num_steps < 1:
            raise ValueError(f"IMAGE_STEPS must be >= 1, got {self.num_steps}")
        if self.max_per_run < 1:
            raise ValueError(f"MAX_PER_RUN must be >= 1, got {self.max_per_run}")

    @classmethod
    def from_env(cls) -> "PollerConfig":
        cfg = cls(
            token=os.environ.get("BALE_BOT_TOKEN", ""),
            state_file=Path(os.environ.get("STATE_FILE", "bot_state.json")),
            model_id=os.environ.get("MODEL_ID", cls.model_id),
            lora_id=os.environ.get("LORA_ID", cls.lora_id),
            image_size=_env_int("IMAGE_SIZE", cls.image_size),
            num_steps=_env_int("IMAGE_STEPS", cls.num_steps),
            guidance_scale=_env_float("IMAGE_GUIDANCE", cls.guidance_scale),
            negative_prompt=os.environ.get("NEGATIVE_PROMPT", ""),
            max_per_run=_env_int("MAX_PER_RUN", cls.max_per_run),
            max_prompt_chars=_env_int("MAX_PROMPT_CHARS", cls.max_prompt_chars),
            respond_plain_in_groups=_env_bool("RESPOND_TO_PLAIN_TEXT_IN_GROUPS", False),
        )
        cfg.validate()
        return cfg

    def generator_config(self) -> GeneratorConfig:
        return GeneratorConfig(
            model_id=self.model_id,
            lora_id=self.lora_id,
            image_size=self.image_size,
            num_steps=self.num_steps,
            guidance_scale=self.guidance_scale,
        )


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
    kind: str  # "help" | "prompt" | "ignore"
    chat_id: object = None
    message_id: int | None = None
    prompt: str = ""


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


class Poller:
    def __init__(self, client, config: PollerConfig, generator_factory=None) -> None:
        self._client = client
        self._config = config
        self._state = State.load(config.state_file)
        self._generator_factory = generator_factory or (
            lambda: CpuImageGenerator(config.generator_config())
        )
        self._generator = None

    @property
    def state(self) -> State:
        return self._state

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
            f"seed: {seed} | {self._config.image_size}px | {self._config.num_steps} steps"
        )
        self._client.send_photo(
            parsed.chat_id,
            buffer.getvalue(),
            filename=f"image-{seed}.jpg",
            caption=caption,
            reply_to_message_id=parsed.message_id,
        )
        return True

    # ------------------------------------------------------------------ run
    def run_once(self, check_only: bool = False, poll_timeout: int = 0) -> RunSummary:
        """Fetch one batch of updates and handle them in order.

        ``check_only=True`` (used by the GitHub Actions "check" step): reply
        to /start//help and skip non-image updates that come *before* the
        first image prompt, but stop at the first image prompt without
        advancing past it. That tells the workflow "the heavy model is
        needed" while the offset still points at the pending prompt, so the
        follow-up ``run`` step re-fetches it reliably from Bale.
        """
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

            if parsed.kind == "prompt":
                summary.has_work = True
                if check_only:
                    break  # leave offset at this update for the run step
                if summary.attempted >= self._config.max_per_run:
                    break  # queue the rest for the next invocation
                summary.attempted += 1
                try:
                    if self._handle_prompt(parsed):
                        summary.generated += 1
                except Exception as exc:  # noqa: BLE001 - one bad prompt must not block the queue
                    summary.errors += 1
                    print(f"[bot] generation failed for update {update_id}: {exc}", flush=True)
                    try:
                        self._client.send_message(parsed.chat_id, ERROR_TEXT, parsed.message_id)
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
            self._state.save(self._config.state_file)
            summary.processed += 1

        return summary
