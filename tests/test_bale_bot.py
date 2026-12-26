"""Unit tests with a fake Bale client + fake generator.

Run with:  python3 -m unittest discover -s tests -v
No torch, no network, no Bale token needed.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from bale_bot.client import BaleError, BaleClient
from bale_bot.generator import _load_base_pipeline
from bale_bot.main import BOT_COMMIT_PREFIX, _git_commit_state, _make_remote_changed_checker
from bale_bot.poller import HELP_TEXT, Poller, PollerConfig, parse_message


class FakeImage:
    def save(self, fp, format=None, quality=None):
        fp.write(b"JPEGDATA")


class FakeGenerator:
    def __init__(self, fail_substring=None):
        self.prompts = []
        self.fail_substring = fail_substring

    def generate(self, prompt, seed, negative_prompt=""):
        self.prompts.append((prompt, seed))
        if self.fail_substring and self.fail_substring in prompt:
            raise RuntimeError("boom")
        return FakeImage()


class FakeClient:
    def __init__(self, updates):
        self.updates = updates
        self.messages = []  # (chat_id, text, reply_to)
        self.photos = []  # (chat_id, bytes, filename, caption, reply_to)
        self.chat_actions = []

    def get_updates(self, offset=None, limit=100, timeout=0):
        ready = [u for u in self.updates if offset is None or u["update_id"] >= offset]
        return ready[:limit]

    def send_message(self, chat_id, text, reply_to_message_id=None):
        self.messages.append((chat_id, text, reply_to_message_id))

    def send_chat_action(self, chat_id, action="upload_photo"):
        self.chat_actions.append((chat_id, action))

    def send_photo(self, chat_id, photo_bytes, filename="image.jpg", caption=None, reply_to_message_id=None):
        self.photos.append((chat_id, photo_bytes, filename, caption, reply_to_message_id))


def upd(update_id, text="hi", chat_id=42, chat_type="private", is_bot=False, message_id=None):
    msg = {
        "message_id": message_id if message_id is not None else update_id * 10,
        "from": {"id": 7, "is_bot": is_bot},
        "chat": {"id": chat_id, "type": chat_type},
    }
    if text is not None:
        msg["text"] = text
    return {"update_id": update_id, "message": msg}


class PollerFixtures:
    """Shared tmp-state + poller factory (not a test class itself)."""


    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state_file = Path(self.tmp.name) / "bot_state.json"

    def tearDown(self):
        self.tmp.cleanup()

    def make_poller(
        self, updates, config=None, generator=None, client=None, clock=None, sleep=None, state_hook=None
    ):
        cfg = config or PollerConfig(state_file=self.state_file)
        client = client or FakeClient(updates)
        gen = generator or FakeGenerator()
        factory_calls = []

        def factory():
            factory_calls.append(1)
            return gen

        poller = Poller(
            client,
            cfg,
            generator_factory=factory,
            clock=clock,
            sleep=sleep,
            state_hook=state_hook,
        )
        return poller, client, gen, factory_calls

class PollerTestCase(PollerFixtures, unittest.TestCase):
    # --------------------------------------------------------------- parsing
    def test_parse_generate_command_strips_prefix(self):
        cfg = PollerConfig()
        parsed = parse_message(upd(1, "/generate a cat")["message"], cfg)
        self.assertEqual(parsed.kind, "prompt")
        self.assertEqual(parsed.prompt, "a cat")

        parsed = parse_message(upd(1, "/gen@MyBot a dog")["message"], cfg)
        self.assertEqual(parsed.prompt, "a dog")

    def test_parse_group_plain_text_ignored_but_command_works(self):
        cfg = PollerConfig()
        msg = upd(1, "hello group", chat_type="group")["message"]
        self.assertEqual(parse_message(msg, cfg).kind, "ignore")
        msg = upd(1, "/generate a cat", chat_type="group")["message"]
        self.assertEqual(parse_message(msg, cfg).kind, "prompt")

    # ----------------------------------------------------------------- flows
    def test_start_replies_help_without_loading_model(self):
        poller, client, gen, factory_calls = self.make_poller([upd(1, "/start")])
        summary = poller.run_once()
        self.assertEqual(factory_calls, [])  # model never loaded
        self.assertEqual(gen.prompts, [])
        self.assertEqual(client.messages, [(42, HELP_TEXT, 10)])
        self.assertEqual(poller.state.offset, 2)
        self.assertFalse(summary.has_work)

    def test_plain_text_generates_photo_and_advances(self):
        poller, client, gen, _ = self.make_poller([upd(10, "a red fox")])
        summary = poller.run_once()
        self.assertEqual(summary.generated, 1)
        self.assertTrue(summary.has_work)
        self.assertEqual(gen.prompts[0][0], "a red fox")
        self.assertEqual(len(client.photos), 1)
        chat_id, data, filename, caption, reply_to = client.photos[0]
        self.assertEqual(data, b"JPEGDATA")
        self.assertIn("a red fox", caption)
        self.assertEqual(reply_to, 100)
        self.assertEqual(poller.state.offset, 11)

    def test_check_only_stops_at_first_prompt(self):
        updates = [upd(1, "/start"), upd(2, "first prompt"), upd(3, "second prompt")]
        poller, client, gen, factory_calls = self.make_poller(updates)
        summary = poller.run_once(check_only=True)
        self.assertTrue(summary.has_work)
        self.assertEqual(factory_calls, [])  # check step must stay model-free
        self.assertEqual(len(client.messages), 1)  # only the /start reply
        self.assertEqual(poller.state.offset, 2)  # points at first prompt

        # The follow-up run step re-fetches from offset=2 and processes both.
        summary = poller.run_once()
        self.assertEqual(summary.generated, 2)
        self.assertEqual(poller.state.offset, 4)

    def test_check_only_no_updates(self):
        poller, _, _, _ = self.make_poller([])
        summary = poller.run_once(check_only=True)
        self.assertFalse(summary.has_work)
        self.assertEqual(summary.fetched, 0)

    def test_max_per_run_leaves_rest_queued(self):
        cfg = PollerConfig(state_file=self.state_file, max_per_run=1)
        updates = [upd(1, "one"), upd(2, "two")]
        poller, client, gen, _ = self.make_poller(updates, config=cfg)
        summary = poller.run_once()
        self.assertEqual(summary.generated, 1)
        self.assertEqual(poller.state.offset, 2)
        summary = poller.run_once()
        self.assertEqual(summary.generated, 1)
        self.assertEqual(poller.state.offset, 3)

    def test_generation_failure_replies_error_and_advances(self):
        gen = FakeGenerator(fail_substring="bad")
        updates = [upd(1, "a bad prompt"), upd(2, "a good prompt")]
        poller, client, gen, _ = self.make_poller(updates, generator=gen)
        summary = poller.run_once()
        self.assertEqual(summary.errors, 1)
        self.assertEqual(summary.generated, 1)  # second prompt still processed
        self.assertEqual(poller.state.offset, 3)
        texts = [m[1] for m in client.messages]
        self.assertTrue(any("ناموفق" in t for t in texts))

    def test_empty_generate_command_sends_usage(self):
        poller, client, gen, factory_calls = self.make_poller([upd(1, "/generate")])
        poller.run_once()
        self.assertEqual(factory_calls, [])
        self.assertEqual(client.photos, [])
        self.assertEqual(poller.state.offset, 2)

    def test_non_text_and_bot_messages_skipped(self):
        updates = [
            upd(1, None),  # photo/sticker message, no text
            upd(2, "hello", is_bot=True),
            {"update_id": 3},  # no message at all (e.g. callback query)
        ]
        poller, client, gen, _ = self.make_poller(updates)
        summary = poller.run_once()
        self.assertEqual(summary.skipped, 3)
        self.assertEqual(client.photos, [])
        self.assertEqual(poller.state.offset, 4)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def advance(self, seconds):
        self.now += seconds


class SlowGenerator(FakeGenerator):
    """Each generation advances the fake clock (simulated inference time)."""

    def __init__(self, clock, advance_by):
        super().__init__()
        self._clock = clock
        self._advance_by = advance_by

    def generate(self, prompt, seed, negative_prompt=""):
        self._clock.advance(self._advance_by)
        return super().generate(prompt, seed, negative_prompt)


class DeadlineAndLoopTestCase(PollerFixtures, unittest.TestCase):
    def test_soft_deadline_stops_between_prompts(self):
        clock = FakeClock()
        gen = SlowGenerator(clock, advance_by=100)
        updates = [upd(1, "one"), upd(2, "two"), upd(3, "three")]
        poller, client, gen, _ = self.make_poller(updates, generator=gen, clock=clock)
        summary = poller.run_once(deadline_seconds=150)
        self.assertEqual(summary.generated, 2)
        self.assertEqual(len(gen.prompts), 2)
        self.assertEqual(poller.state.offset, 3)  # third prompt still queued

    def test_config_deadline_from_minutes(self):
        clock = FakeClock()
        gen = SlowGenerator(clock, advance_by=100)
        cfg = PollerConfig(state_file=self.state_file, run_deadline_minutes=1)  # 60s
        updates = [upd(1, "one"), upd(2, "two")]
        poller, _, gen, _ = self.make_poller(updates, config=cfg, generator=gen, clock=clock)
        summary = poller.run_once()
        self.assertEqual(summary.generated, 1)  # second starts at t=100 >= 60

    def test_negative_deadline_rejected(self):
        with self.assertRaises(ValueError):
            PollerConfig(run_deadline_minutes=-1).validate()

    def test_state_hook_called_after_each_save(self):
        calls = []
        updates = [upd(1, "/start"), upd(2, "a prompt")]
        poller, _, _, _ = self.make_poller(updates, state_hook=lambda: calls.append(1))
        poller.run_once()
        self.assertEqual(len(calls), 2)

    def test_run_loop_survives_transient_bale_failures(self):
        clock = FakeClock()

        class FlakyClient(FakeClient):
            def __init__(self, updates):
                super().__init__(updates)
                self.failures_left = 2

            def get_updates(self, offset=None, limit=100, timeout=0):
                if self.failures_left:
                    self.failures_left -= 1
                    raise BaleError("simulated network blip")
                clock.advance(10)
                return super().get_updates(offset=offset, limit=limit, timeout=timeout)

        client = FlakyClient([upd(1, "hello loop")])
        poller, _, gen, _ = self.make_poller([], client=client, clock=clock, sleep=clock.sleep)
        summary = poller.run_loop(max_minutes=1, poll_timeout=0)  # 60 fake seconds
        self.assertEqual(client.failures_left, 0)
        self.assertEqual(summary.generated, 1)
        self.assertEqual(poller.state.offset, 2)

    def test_run_loop_exits_at_deadline(self):
        clock = FakeClock()
        poller, client, _, _ = self.make_poller([], clock=clock, sleep=clock.sleep)
        calls = {"n": 0}
        original = client.get_updates

        def counting_get_updates(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)

        client.get_updates = counting_get_updates
        summary = poller.run_loop(max_minutes=0.001, poll_timeout=0)  # 0.06 fake seconds
        self.assertGreaterEqual(calls["n"], 1)  # polled at least once, then exited
        self.assertEqual(summary.generated, 0)
        self.assertGreaterEqual(clock.now, 0.06)

    def test_run_loop_should_stop_exits(self):
        clock = FakeClock()
        calls = {"n": 0}

        def should_stop():
            calls["n"] += 1
            return calls["n"] >= 3

        poller, _, _, _ = self.make_poller([], clock=clock, sleep=clock.sleep)
        poller.run_loop(max_minutes=0, poll_timeout=0, should_stop=should_stop)
        self.assertEqual(calls["n"], 3)


class GeneratorLoadTestCase(unittest.TestCase):
    def test_fp16_variant_fallback(self):
        class NoFp16Pipe:
            calls = []

            @classmethod
            def from_pretrained(cls, model_id, variant=None, **kwargs):
                cls.calls.append((model_id, variant, kwargs))
                if variant == "fp16":
                    raise RuntimeError("no fp16 variant in this checkpoint")
                return "PIPE"

        result = _load_base_pipeline(NoFp16Pipe, "some/model", "fp32")
        self.assertEqual(result, "PIPE")
        self.assertEqual([c[1] for c in NoFp16Pipe.calls], ["fp16", None])
        self.assertTrue(all(c[2]["torch_dtype"] == "fp32" for c in NoFp16Pipe.calls))

    def test_fp16_variant_used_when_available(self):
        class Fp16Pipe:
            calls = []

            @classmethod
            def from_pretrained(cls, model_id, variant=None, **kwargs):
                cls.calls.append(variant)
                return "PIPE16"

        self.assertEqual(_load_base_pipeline(Fp16Pipe, "m", "fp32"), "PIPE16")
        self.assertEqual(Fp16Pipe.calls, ["fp16"])


@unittest.skipUnless(shutil.which("git"), "git not available")
class GitStateTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.remote = self.root / "remote.git"
        self.repo = self.root / "work"
        self._run(["git", "init", "--bare", str(self.remote)])
        self._run(["git", "clone", str(self.remote), str(self.repo)])
        self._run(["git", "-C", str(self.repo), "checkout", "-b", "main"])
        self._run(["git", "-C", str(self.repo), "config", "user.email", "t@example.com"])
        self._run(["git", "-C", str(self.repo), "config", "user.name", "Test"])
        (self.repo / "bot_state.json").write_text('{"offset": 1}\n')
        (self.repo / "code.txt").write_text("v1\n")
        self._commit_push("initial code")
        self.sha1 = self._run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"]
        ).strip()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, cmd):
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

    def _commit_push(self, subject):
        self._run(["git", "-C", str(self.repo), "add", "-A"])
        self._run(["git", "-C", str(self.repo), "commit", "-m", subject])
        self._run(["git", "-C", str(self.repo), "push", "origin", "main"])

    def test_git_commit_state_pushes_offset(self):
        (self.repo / "bot_state.json").write_text('{"offset": 42}\n')
        with mock.patch.dict(os.environ, {"GITHUB_REF_NAME": "main"}):
            _git_commit_state(self.repo / "bot_state.json", self.repo)
        remote_subjects = self._run(
            ["git", "-C", str(self.remote), "log", "--format=%s", "main"]
        )
        self.assertIn(BOT_COMMIT_PREFIX, remote_subjects)
        remote_state = self._run(["git", "-C", str(self.remote), "show", "main:bot_state.json"])
        self.assertIn('"offset": 42', remote_state)

    def test_remote_checker_ignores_own_bot_commits_but_not_code(self):
        env = {"GITHUB_SHA": self.sha1, "GITHUB_REF_NAME": "main"}
        with mock.patch.dict(os.environ, env):
            checker = _make_remote_changed_checker(repo_dir=self.repo, every_calls=1)
            self.assertFalse(checker())  # nothing new yet
            (self.repo / "bot_state.json").write_text('{"offset": 7}\n')
            self._commit_push(f"{BOT_COMMIT_PREFIX} [skip ci]")
            self.assertFalse(checker())  # only our own offset commit -> keep running
            (self.repo / "code.txt").write_text("v2\n")
            self._commit_push("feat: real code change")
            self.assertTrue(checker())  # code changed -> hand over to successor job


class HttpIntegrationTestCase(PollerFixtures, unittest.TestCase):
    """End-to-end: real BaleClient over real HTTP against a fake Bale server."""

    def test_poll_generate_send_photo_over_http(self):
        received = {"messages": [], "photos": [], "get_updates": []}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, result):
                body = json.dumps({"ok": True, "result": result}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                method = self.path.rstrip("/").split("/")[-1]
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if method == "getUpdates":
                    payload = json.loads(body)
                    received["get_updates"].append(payload)
                    offset = payload.get("offset")
                    updates = [
                        u
                        for u in self.server.updates
                        if offset is None or u["update_id"] >= offset
                    ]
                    self._reply(updates)
                elif method == "sendPhoto":
                    received["photos"].append(body)
                    self._reply({"message_id": 99})
                elif method in ("sendMessage", "sendChatAction"):
                    received["messages"].append(json.loads(body))
                    self._reply({})
                else:
                    self._reply({})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.updates = [upd(5, "a lighthouse at dawn", message_id=55)]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            client = BaleClient("test-token", base_url=f"http://127.0.0.1:{port}/bot")
            cfg = PollerConfig(state_file=self.state_file)
            poller = Poller(client, cfg, generator_factory=lambda: FakeGenerator())
            summary = poller.run_once()
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(summary.generated, 1)
        self.assertEqual(poller.state.offset, 6)
        self.assertEqual(
            json.loads(self.state_file.read_text(encoding="utf-8")), {"offset": 6}
        )
        self.assertEqual(len(received["photos"]), 1)
        photo_body = received["photos"][0]
        self.assertTrue(re.search(rb'filename="image-\d+\.jpg"', photo_body))
        self.assertIn(b"JPEGDATA", photo_body)
        self.assertIn("a lighthouse at dawn".encode("utf-8"), photo_body)
        texts = [m.get("text", "") for m in received["messages"]]
        self.assertTrue(any("در حال تولید" in t for t in texts))
        self.assertTrue(
            any(m.get("action") == "upload_photo" for m in received["messages"])
        )


class MultipartTestCase(unittest.TestCase):
    def test_encode_multipart_contains_fields_and_bytes(self):
        body, content_type = BaleClient._encode_multipart(
            {"chat_id": "42", "caption": "سلام 🎨"},
            "photo",
            "image-1.jpg",
            b"\xff\xd8jpeg-bytes",
        )
        self.assertIn("multipart/form-data; boundary=", content_type)
        self.assertIn(b'name="chat_id"', body)
        self.assertIn("سلام 🎨".encode("utf-8"), body)
        self.assertIn(b'filename="image-1.jpg"', body)
        self.assertIn(b"\xff\xd8jpeg-bytes", body)


if __name__ == "__main__":
    unittest.main()
