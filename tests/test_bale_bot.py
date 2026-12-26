"""Unit tests with a fake Bale client + fake generator.

Run with:  python3 -m unittest discover -s tests -v
No torch, no network, no Bale token needed.
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from bale_bot.client import BaleError, BaleClient
from bale_bot.generator import CpuImageGenerator, _load_base_pipeline, preset_config
from bale_bot.main import BOT_COMMIT_PREFIX, _git_commit_state, _make_remote_changed_checker
from bale_bot.poller import HELP_TEXT, Poller, PollerConfig, parse_message


class FakeImage:
    def save(self, fp, format=None, quality=None):
        fp.write(b"JPEGDATA")


class FakeGenerator:
    def __init__(self, fail_substring=None):
        self.prompts = []
        self.img2img_calls = []
        self.fail_substring = fail_substring

    def generate(self, prompt, seed, negative_prompt="", size=None):
        self.prompts.append((prompt, seed))
        if self.fail_substring and self.fail_substring in prompt:
            raise RuntimeError("boom")
        return FakeImage()

    def generate_img2img(
        self, image, prompt, seed, strength=0.35, negative_prompt="", size=None, num_steps=None
    ):
        self.img2img_calls.append((prompt, seed, strength))
        return FakeImage()


class FakeClient:
    def __init__(self, updates):
        self.updates = updates
        self.messages = []  # (chat_id, text, reply_to)
        self.photos = []  # (chat_id, bytes, filename, caption, reply_to)
        self.videos = []  # same shape as photos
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

    def send_video(self, chat_id, video_bytes, filename="cinema.mp4", caption=None, reply_to_message_id=None):
        self.videos.append((chat_id, video_bytes, filename, caption, reply_to_message_id))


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
        self, updates, config=None, generator=None, client=None, clock=None, sleep=None,
        state_hook=None, cinema_renderer=None,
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
            cinema_renderer=cinema_renderer,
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

    def test_parse_cinema_command_and_alias(self):
        cfg = PollerConfig()
        parsed = parse_message(upd(1, "/cinema a lake at dawn")["message"], cfg)
        self.assertEqual(parsed.kind, "cinema")
        self.assertEqual(parsed.prompt, "a lake at dawn")
        parsed = parse_message(upd(1, "/photo2video a cat")["message"], cfg)
        self.assertEqual(parsed.kind, "cinema")
        parsed = parse_message(upd(1, "/cinema a cat", chat_type="group")["message"], cfg)
        self.assertEqual(parsed.kind, "cinema")  # command works in groups too
        # "start | end" syntax splits into the two frame prompts.
        parsed = parse_message(upd(1, "/cinema wide lake | close lake water")["message"], cfg)
        self.assertEqual(parsed.prompt, "wide lake")
        self.assertEqual(parsed.prompt_end, "close lake water")
        parsed = parse_message(upd(1, "/cinema a lake")["message"], cfg)
        self.assertEqual(parsed.prompt_end, "")

    def test_cinema_flow_generates_image_and_sends_video(self):
        rendered = {}

        def fake_renderer(generator, start_prompt, end_prompt, seed):
            rendered["generator"] = generator
            rendered["start_prompt"] = start_prompt
            rendered["end_prompt"] = end_prompt
            rendered["seed"] = seed
            return b"MP4DATA"

        poller, client, gen, factory_calls = self.make_poller(
            [upd(1, "/cinema a lake at dawn | same lake, close-up")], cinema_renderer=fake_renderer
        )
        summary = poller.run_once()
        self.assertEqual(summary.generated, 1)
        self.assertTrue(summary.has_work)
        self.assertEqual(len(factory_calls), 1)
        self.assertIs(rendered["generator"], gen)
        self.assertEqual(rendered["start_prompt"], "a lake at dawn")
        self.assertEqual(rendered["end_prompt"], "same lake, close-up")
        self.assertIsInstance(rendered["seed"], int)
        self.assertEqual(len(client.videos), 1)
        chat_id, data, filename, caption, reply_to = client.videos[0]
        self.assertEqual(data, b"MP4DATA")
        self.assertTrue(filename.startswith("cinema-") and filename.endswith(".mp4"))
        self.assertIn("a lake at dawn", caption)
        self.assertIn("cinema", caption)
        self.assertEqual(reply_to, 10)
        self.assertEqual(poller.state.offset, 2)
        texts = [m[1] for m in client.messages]
        self.assertTrue(any("سینمایی" in t for t in texts))

    def test_cinema_empty_prompt_sends_usage_without_model(self):
        called = []
        poller, client, gen, factory_calls = self.make_poller(
            [upd(1, "/cinema")],
            cinema_renderer=lambda generator, start, end, seed: called.append(start),
        )
        poller.run_once()
        self.assertEqual(factory_calls, [])
        self.assertEqual(called, [])
        self.assertEqual(client.videos, [])
        self.assertEqual(poller.state.offset, 2)

    def test_cinema_failure_replies_error_and_advances(self):
        def broken_renderer(generator, start_prompt, end_prompt, seed):
            raise RuntimeError("encode boom")

        poller, client, gen, _ = self.make_poller(
            [upd(1, "/cinema a lake")], cinema_renderer=broken_renderer
        )
        summary = poller.run_once()
        self.assertEqual(summary.errors, 1)
        self.assertEqual(client.videos, [])
        self.assertEqual(poller.state.offset, 2)
        texts = [m[1] for m in client.messages]
        self.assertTrue(any("کلیپ" in t for t in texts))

    def test_check_only_cinema_counts_as_work(self):
        updates = [upd(1, "/start"), upd(2, "/cinema a lake")]
        poller, client, gen, factory_calls = self.make_poller(updates)
        summary = poller.run_once(check_only=True)
        self.assertTrue(summary.has_work)
        self.assertEqual(factory_calls, [])
        self.assertEqual(poller.state.offset, 2)  # stops at the cinema update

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


class PresetConfigTestCase(unittest.TestCase):
    def _from_env(self, **env):
        with mock.patch.dict(os.environ, env, clear=True):
            return PollerConfig.from_env()

    def test_ssd1b_is_default_preset(self):
        gen = self._from_env().generator_config()
        self.assertEqual(gen.model_id, "segmind/SSD-1B")
        self.assertEqual(gen.lora_id, "latent-consistency/lcm-lora-ssd-1b")
        self.assertEqual(gen.image_size, 768)
        self.assertEqual(gen.num_steps, 6)
        self.assertEqual(gen.guidance_scale, 1.0)
        self.assertTrue(gen.enable_attention_slicing)

    def test_sd15_preset_rollback(self):
        gen = self._from_env(MODEL_PRESET="sd15").generator_config()
        self.assertEqual(gen.model_id, "runwayml/stable-diffusion-v1-5")
        self.assertEqual(gen.image_size, 512)
        self.assertEqual(gen.num_steps, 8)
        self.assertFalse(gen.enable_attention_slicing)

    def test_explicit_env_overrides_preset(self):
        gen = self._from_env(
            MODEL_PRESET="ssd1b", IMAGE_SIZE="1024", IMAGE_STEPS="4", IMAGE_GUIDANCE="0"
        ).generator_config()
        self.assertEqual(gen.image_size, 1024)
        self.assertEqual(gen.num_steps, 4)
        self.assertEqual(gen.guidance_scale, 0.0)
        self.assertEqual(gen.model_id, "segmind/SSD-1B")  # untouched preset field

    def test_lora_none_disables_adapter(self):
        gen = self._from_env(LORA_ID="none").generator_config()
        self.assertEqual(gen.lora_id, "")

    def test_unknown_preset_raises(self):
        with self.assertRaises(ValueError):
            self._from_env(MODEL_PRESET="flux")

    def test_direct_config_defaults_to_ssd1b(self):
        self.assertEqual(PollerConfig().generator_config().model_id, "segmind/SSD-1B")


class GeneratorLoadFakeModulesTestCase(unittest.TestCase):
    """Exercise CpuImageGenerator._load with fake torch/diffusers modules."""

    def _fake_modules(self):
        class _Data:
            def __init__(self, owner):
                self.owner = owner

            def to(self, dtype):
                self.owner.converted_to = dtype
                return self

        class _Param:
            def __init__(self, dtype):
                self.dtype = dtype
                self.data = _Data(self)
                self.converted_to = None

        class _Module:
            def __init__(self, params):
                self._params = params

            def parameters(self):
                return iter(self._params)

        class FakePipe:
            CALLS = []

            def __init__(self):
                self.scheduler = SimpleNamespace(config={})
                self.unet = _Module([_Param("fp16")])
                self.text_encoder = _Module([])
                self.text_encoder_2 = _Module([_Param("fp16")])
                self.calls = []

            @classmethod
            def from_pretrained(cls, model_id, variant=None, **kwargs):
                cls.CALLS.append((model_id, variant, kwargs))
                return cls()

            def load_lora_weights(self, adapter_id):
                self.calls.append(("lora", adapter_id))

            def fuse_lora(self, lora_scale=1.0):
                self.calls.append(("fuse", lora_scale))

            def enable_attention_slicing(self):
                self.calls.append(("slicing",))

            def set_progress_bar_config(self, disable=False):
                self.calls.append(("progress", disable))

        class _LCM(str):
            pass

        class FakeLCM:
            @staticmethod
            def from_config(config):
                value = _LCM("LCM-SCHED")
                value.config = config
                return value

        class FakeImg2ImgPipe:
            INIT_KWARGS = []

            def __init__(
                self,
                vae=None,
                text_encoder=None,
                text_encoder_2=None,
                tokenizer=None,
                tokenizer_2=None,
                unet=None,
                scheduler=None,
                safety_checker=None,
                **extra,
            ):
                self.kwargs = dict(
                    vae=vae,
                    text_encoder=text_encoder,
                    text_encoder_2=text_encoder_2,
                    tokenizer=tokenizer,
                    tokenizer_2=tokenizer_2,
                    unet=unet,
                    scheduler=scheduler,
                    safety_checker=safety_checker,
                )
                FakeImg2ImgPipe.INIT_KWARGS.append(self.kwargs)
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(images=["IMG2IMG-RESULT"])

        fake_torch = SimpleNamespace(
            float32="fp32-sentinel",
            set_num_threads=lambda n: None,
            Generator=object,
        )
        fake_diffusers = SimpleNamespace(
            AutoPipelineForText2Image=FakePipe,
            AutoPipelineForImage2Image=FakePipe,
            StableDiffusionImg2ImgPipeline=FakeImg2ImgPipe,
            StableDiffusionXLImg2ImgPipeline=FakeImg2ImgPipe,
            LCMScheduler=FakeLCM,
        )
        return fake_torch, fake_diffusers, FakePipe

    def _load_with_fakes(self, preset_name):
        fake_torch, fake_diffusers, FakePipe = self._fake_modules()
        gen = CpuImageGenerator(preset_config(preset_name))
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers}):
            pipe = gen._load()
        return pipe, FakePipe

    def test_ssd1b_load_casts_both_text_encoders_and_slices_attention(self):
        pipe, FakePipe = self._load_with_fakes("ssd1b")
        model_id, variant, kwargs = FakePipe.CALLS[0]
        self.assertEqual(model_id, "segmind/SSD-1B")
        self.assertEqual(variant, "fp16")
        self.assertEqual(kwargs["torch_dtype"], "fp32-sentinel")
        self.assertIsNone(kwargs["safety_checker"])
        self.assertEqual(pipe.scheduler, "LCM-SCHED")
        self.assertIn(("lora", "latent-consistency/lcm-lora-ssd-1b"), pipe.calls)
        self.assertIn(("fuse", 1.0), pipe.calls)
        self.assertIn(("slicing",), pipe.calls)
        self.assertEqual(pipe.unet._params[0].converted_to, "fp32-sentinel")
        self.assertEqual(pipe.text_encoder_2._params[0].converted_to, "fp32-sentinel")

    def test_sd15_load_does_not_slice_attention(self):
        pipe, _ = self._load_with_fakes("sd15")
        self.assertNotIn(("slicing",), pipe.calls)
        self.assertIn(("lora", "latent-consistency/lcm-lora-sdv1-5"), pipe.calls)

    def test_img2img_pipe_shares_components_and_clamps_strength(self):
        fake_torch, fake_diffusers, _ = self._fake_modules()
        fake_torch.Generator = lambda device=None: SimpleNamespace(
            manual_seed=lambda s: ("gen", s)
        )
        gen = CpuImageGenerator(preset_config("ssd1b"))
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers}):
            txt_pipe = gen._load()
            result = gen.generate_img2img(
                "INPUTIMG", "end prompt", 5, strength=1.7, size=256
            )
            img_pipe = gen._img2img_pipe
        self.assertEqual(result, "IMG2IMG-RESULT")
        init = fake_diffusers.StableDiffusionXLImg2ImgPipeline.INIT_KWARGS[-1]
        self.assertIs(init["unet"], txt_pipe.unet)  # weights shared, not reloaded
        self.assertIs(init["text_encoder_2"], txt_pipe.text_encoder_2)
        self.assertEqual(init["scheduler"], "LCM-SCHED")
        call = img_pipe.calls[-1]
        self.assertEqual(call["image"], "INPUTIMG")
        self.assertEqual(call["prompt"], "end prompt")
        self.assertEqual(call["strength"], 1.0)  # clamped from 1.7
        self.assertEqual((call["height"], call["width"]), (256, 256))
        self.assertEqual(call["num_inference_steps"], 6)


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


@unittest.skipUnless(
    all(importlib.util.find_spec(m) is not None for m in ("PIL", "imageio")),
    "cinema light deps (PIL/imageio) not installed",
)
class CinemaRenderTestCase(unittest.TestCase):
    class _SeqGenerator:
        """Fake generator recording calls and returning distinct PIL images."""

        def __init__(self):
            from PIL import Image

            self._Image = Image
            self.txt_calls = []
            self.img_calls = []
            self.produced = []

        def _img(self, shade):
            img = self._Image.new("RGB", (64, 48), shade)
            self.produced.append(img)
            return img

        def generate(self, prompt, seed, negative_prompt="", size=None):
            self.txt_calls.append((prompt, seed, size))
            return self._img((190, 60, 60))

        def generate_img2img(
            self, image, prompt, seed, strength=0.35, negative_prompt="", size=None, num_steps=None
        ):
            self.img_calls.append(
                dict(
                    image=image,
                    prompt=prompt,
                    seed=seed,
                    strength=strength,
                    size=size,
                    num_steps=num_steps,
                )
            )
            return self._img((60, 60, 190))

    def test_frame_sequence_start_end_and_strength_ramp(self):
        from bale_bot.cinema import END_STRENGTH, IMG2IMG_STEPS, generate_frame_sequence

        gen = self._SeqGenerator()
        frames = generate_frame_sequence(
            gen, "start scene", "end scene", 42, total_frames=6, size=64
        )
        self.assertEqual(len(frames), 6)
        self.assertEqual(gen.txt_calls, [("start scene", 42, 64)])
        # First img2img call builds the end frame; intermediates then ramp up.
        self.assertEqual(len(gen.img_calls), 5)
        self.assertEqual(gen.img_calls[0]["strength"], END_STRENGTH)
        ramp = [c["strength"] for c in gen.img_calls[1:]]
        self.assertEqual(ramp, sorted(ramp))
        self.assertTrue(all(0 < s < END_STRENGTH for s in ramp))
        for call in gen.img_calls:
            self.assertEqual(call["prompt"], "end scene")
            self.assertEqual(call["seed"], 42)
            self.assertEqual(call["size"], 64)
            self.assertEqual(call["num_steps"], IMG2IMG_STEPS)
            self.assertIs(call["image"], frames[0])  # anchored to the start frame
        self.assertIs(frames[0], gen.produced[0])  # text2img start frame first
        self.assertIs(frames[-1], gen.produced[1])  # generated end frame last
        self.assertIs(frames[1], gen.produced[2])

    def test_auto_end_prompt_when_missing(self):
        from bale_bot.cinema import auto_end_prompt, generate_frame_sequence

        gen = self._SeqGenerator()
        frames = generate_frame_sequence(gen, "a lake", "", 7, total_frames=3, size=64)
        self.assertEqual(len(frames), 3)
        expected = auto_end_prompt("a lake")
        self.assertTrue(all(c["prompt"] == expected for c in gen.img_calls))

    def test_default_constants(self):
        from bale_bot.cinema import CINEMA_FPS, CINEMA_SIZE, CINEMA_TOTAL_FRAMES

        self.assertEqual(CINEMA_TOTAL_FRAMES, 24)
        self.assertEqual(CINEMA_FPS, 16)
        self.assertEqual(CINEMA_SIZE, 512)

    def test_encode_mp4_and_full_pipeline_with_fake_generator(self):
        from PIL import Image

        from bale_bot.cinema import encode_mp4, render_cinema_video

        frames = [Image.new("RGB", (64, 48), (i * 40, 30, 30)) for i in (1, 2, 3)]
        data = encode_mp4(frames, fps=12)
        self.assertEqual(data[4:8], b"ftyp")  # MP4 container signature
        self.assertGreater(len(data), 500)
        gen = self._SeqGenerator()
        full = render_cinema_video(gen, "start", "end", 1, total_frames=3, size=64)
        self.assertEqual(full[4:8], b"ftyp")


class SendVideoHttpTestCase(unittest.TestCase):
    def test_send_video_multipart_over_http(self):
        received = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                received["path"] = self.path
                received["body"] = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body = json.dumps({"ok": True, "result": {"message_id": 7}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = BaleClient(
                "test-token", base_url=f"http://127.0.0.1:{server.server_address[1]}/bot"
            )
            result = client.send_video(
                42, b"VIDEOBYTES", filename="cinema-1.mp4",
                caption="سلام 🎬", reply_to_message_id=5,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(result, {"message_id": 7})
        self.assertTrue(received["path"].endswith("/sendVideo"))
        body = received["body"]
        self.assertIn(b'name="video"', body)
        self.assertIn(b'filename="cinema-1.mp4"', body)
        self.assertIn(b"VIDEOBYTES", body)
        self.assertIn("سلام 🎬".encode("utf-8"), body)
        self.assertIn(b'name="reply_to_message_id"', body)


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
