"""Unit tests with a fake Bale client + fake generator.

Run with:  python3 -m unittest discover -s tests -v
No torch, no network, no Bale token needed.
"""

import tempfile
import unittest
from pathlib import Path

from bale_bot.client import BaleClient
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


class PollerTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state_file = Path(self.tmp.name) / "bot_state.json"

    def tearDown(self):
        self.tmp.cleanup()

    def make_poller(self, updates, config=None, generator=None):
        cfg = config or PollerConfig(state_file=self.state_file)
        client = FakeClient(updates)
        gen = generator or FakeGenerator()
        factory_calls = []

        def factory():
            factory_calls.append(1)
            return gen

        return Poller(client, cfg, generator_factory=factory), client, gen, factory_calls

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
        summary = poller.run_once()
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
