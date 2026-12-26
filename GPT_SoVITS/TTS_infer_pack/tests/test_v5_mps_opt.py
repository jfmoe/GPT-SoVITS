#!/usr/bin/env python3
"""Unit tests for V5 heterogeneous MPS offload and reference feature caching.

Run from GPT-SoVITS/:
    PYTHONPATH=.:GPT_SoVITS pixi run python -m unittest discover -s GPT_SoVITS/TTS_infer_pack/tests -v
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "GPT_SoVITS")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from GPT_SoVITS.TTS_infer_pack import TTS as tts_mod  # noqa: E402
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, resolve_acoustic_runtime  # noqa: E402


class _FakeVitsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.version = "v5turbo"
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.ref_decode_calls = 0
        self.target_decode_calls = 0
        self.extract_latent_inputs = []

    def decode_encp(self, codes, text, refer, ge=None, speed=1.0):
        if ge is None:
            self.ref_decode_calls += 1
            fea = torch.ones((1, 512, 16), device=refer.device, dtype=refer.dtype)
            ge_out = torch.ones((1, 256, 1), device=refer.device, dtype=refer.dtype)
            return fea, ge_out
        self.target_decode_calls += 1
        fea = torch.ones((1, 512, max(4, codes.shape[-1] * 4)), device=refer.device, dtype=refer.dtype)
        return fea, ge

    def extract_latent(self, x):
        self.extract_latent_inputs.append((x.device, x.dtype))
        return torch.zeros((1, 1, 10), dtype=torch.long)

    def load_state_dict(self, state_dict, strict=False):
        return "ok"


class _FakeVocoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, mel):
        self.calls += 1
        return torch.zeros((1, 1, mel.shape[-1] * 10), device=mel.device, dtype=mel.dtype)


def _make_stub_tts(version="v5turbo", acoustic_device="cpu", acoustic_precision=torch.float32):
    tts = TTS.__new__(TTS)
    tts.configs = types.SimpleNamespace(
        version=version,
        device=torch.device("cpu"),
        is_half=False,
        sampling_rate=32000,
        filter_length=2048,
        segment_size=20480,
        hop_length=640,
        win_length=2048,
        n_speakers=300,
        semantic_frame_rate="25hz",
        use_vocoder=True,
        vits_weights_path="fake.pth",
        default_configs={
            "v5turbo": {"vits_weights_path": "fake_v5turbo.pth"},
            "v2ProPlus": {"vits_weights_path": "fake_v2pp.pth"},
        },
        update_version=lambda v: setattr(tts.configs, "version", v),
        save_configs=lambda: None,
    )
    tts.precision = torch.float32
    tts.acoustic_device = torch.device(acoustic_device)
    tts.acoustic_precision = acoustic_precision
    tts.is_v2pro = version in {"v2Pro", "v2ProPlus"}
    tts.vits_model = _FakeVitsModel()
    tts.vocoder = _FakeVocoder()
    tts._vocoder_version = version
    tts.sv_model = None
    tts.t2s_accel = None
    tts.t2s_model = None
    tts.bert_model = None
    tts.cnhuhbert_model = None
    tts.sr_model = None
    tts.prompt_cache = {
        "ref_audio_path": "/tmp/ref_a.wav",
        "prompt_semantic": torch.zeros(12, dtype=torch.long),
        "refer_spec": [(torch.ones((1, 1025, 20), dtype=torch.float32), None)],
        "raw_audio": torch.zeros((1, 32000), dtype=torch.float32),
        "raw_sr": 32000,
        "prompt_text": "hello。",
        "prompt_lang": "ja",
        "phones": [1, 2, 3, 4],
        "bert_features": None,
        "norm_text": "hello。",
        "aux_ref_audio_paths": [],
        "v5_ref_features": None,
    }
    return tts


class ResolveAcousticRuntimeTest(unittest.TestCase):
    def test_routing_matrix(self):
        cases = [
            # (version, main_device, main_is_half, mps_avail, env, expected_dev, expected_dtype)
            ("v2ProPlus", "cpu", False, True, {}, "cpu", torch.float32),
            ("v2Pro", "cpu", False, True, {}, "cpu", torch.float32),
            ("v4", "cpu", False, True, {}, "cpu", torch.float32),
            ("v5turbo", "cpu", False, True, {}, "mps", torch.float16),
            ("v5dev", "cpu", False, True, {}, "mps", torch.float16),
            ("v5turbo", "cpu", False, True, {"GSV_V5_MPS": "1"}, "mps", torch.float16),
            ("v5turbo", "cpu", False, True, {"GSV_V5_MPS": "0"}, "cpu", torch.float32),
            ("v5turbo", "cpu", False, True, {"GSV_V5_MPS": "false"}, "cpu", torch.float32),
            ("v5turbo", "cpu", False, False, {"GSV_V5_MPS": "1"}, "cpu", torch.float32),
            ("v5turbo", "cuda", True, True, {"GSV_V5_MPS": "1"}, "cuda", torch.float16),
            ("v5turbo", "cuda", False, True, {"GSV_V5_MPS": "1"}, "cuda", torch.float32),
            ("v2ProPlus", "cuda", True, False, {}, "cuda", torch.float16),
        ]
        for ver, dev, is_half, mps_avail, env, exp_dev, exp_dtype in cases:
            with self.subTest(ver=ver, dev=dev, is_half=is_half, mps=mps_avail, env=env):
                got_dev, got_dtype = resolve_acoustic_runtime(
                    ver, dev, is_half, mps_available=mps_avail, env=env
                )
                self.assertEqual(got_dev, torch.device(exp_dev))
                self.assertEqual(got_dtype, exp_dtype)


class V5RefFeatureCacheTest(unittest.TestCase):
    def test_batched_infer_and_repeat_call_compute_ref_features_once(self):
        tts = _make_stub_tts()
        mel_calls = []

        def fake_mel_fn(audio):
            mel_calls.append(audio.device)
            return torch.zeros((1, 100, 16), device=audio.device, dtype=audio.dtype)

        def fake_synth(model, fea_ref, fea_todo, mel2, steps, cfg):
            return torch.zeros((1, 100, fea_todo.shape[-1]), device=fea_todo.device, dtype=mel2.dtype)

        sem_list = [torch.zeros(20, dtype=torch.long) for _ in range(4)]
        idx_list = [8, 10, 6, 9]
        phones_list = [torch.LongTensor([1, 2, 3]) for _ in range(4)]

        with mock.patch.object(tts_mod, "mel_fn_v4", side_effect=fake_mel_fn), \
             mock.patch.object(tts_mod, "synthesize_v5_mel", side_effect=fake_synth):
            frags = tts.using_vocoder_synthesis_batched_infer(idx_list, sem_list, phones_list)
            self.assertEqual(len(frags), 4)
            self.assertEqual(tts.vits_model.ref_decode_calls, 1)
            self.assertEqual(tts.vits_model.target_decode_calls, 4)
            self.assertEqual(len(mel_calls), 1)
            for frag in frags:
                self.assertEqual(frag.device, torch.device("cpu"))
                self.assertEqual(frag.dtype, torch.float32)

            # A subsequent request with the same reference audio must hit cache.
            tts.using_vocoder_synthesis(
                torch.zeros((1, 1, 7), dtype=torch.long),
                torch.LongTensor([[1, 2, 3]]),
            )
            self.assertEqual(tts.vits_model.ref_decode_calls, 1)
            self.assertEqual(tts.vits_model.target_decode_calls, 5)
            self.assertEqual(len(mel_calls), 1)

    def test_ref_audio_change_and_prompt_text_change_invalidate_cache(self):
        tts = _make_stub_tts()
        mel_calls = 0

        def fake_mel_fn(audio):
            nonlocal mel_calls
            mel_calls += 1
            return torch.zeros((1, 100, 16), device=audio.device, dtype=audio.dtype)

        def fake_synth(model, fea_ref, fea_todo, mel2, steps, cfg):
            return torch.zeros((1, 100, fea_todo.shape[-1]), device=fea_todo.device, dtype=mel2.dtype)

        fake_hubert = types.SimpleNamespace(
            model=lambda wav: {"last_hidden_state": torch.zeros((1, 20, 768), dtype=torch.float32)}
        )
        tts.cnhuhbert_model = fake_hubert

        with mock.patch.object(tts_mod, "mel_fn_v4", side_effect=fake_mel_fn), \
             mock.patch.object(tts_mod, "synthesize_v5_mel", side_effect=fake_synth), \
             mock.patch.object(
                 tts_mod,
                 "load_audio_gpu",
                 return_value=(torch.zeros((1, 64000), dtype=torch.float32), 16000),
             ):
            tts.using_vocoder_synthesis(
                torch.zeros((1, 1, 5), dtype=torch.long), torch.LongTensor([[1, 2]])
            )
            self.assertEqual(tts.vits_model.ref_decode_calls, 1)
            self.assertIsNotNone(tts.prompt_cache["v5_ref_features"])

            # Switching reference via _set_prompt_semantic must invalidate cache
            # and cast hubert features to (acoustic_device, acoustic_precision).
            tts.acoustic_precision = torch.float16
            tts._set_prompt_semantic("/tmp/ref_b.wav")
            self.assertIsNone(tts.prompt_cache["v5_ref_features"])
            self.assertEqual(tts.vits_model.extract_latent_inputs[-1], (torch.device("cpu"), torch.float16))

            tts.acoustic_precision = torch.float32
            tts.using_vocoder_synthesis(
                torch.zeros((1, 1, 5), dtype=torch.long), torch.LongTensor([[1, 2]])
            )
            self.assertEqual(tts.vits_model.ref_decode_calls, 2)
            self.assertEqual(mel_calls, 2)

            # Same audio path but different prompt_text/phones must also miss cache.
            tts.prompt_cache["prompt_text"] = "different。"
            tts.prompt_cache["phones"] = [5, 6, 7]
            tts.using_vocoder_synthesis(
                torch.zeros((1, 1, 5), dtype=torch.long), torch.LongTensor([[1, 2]])
            )
            self.assertEqual(tts.vits_model.ref_decode_calls, 3)

    def test_init_vits_weights_invalidates_cache_and_resets_runtime_on_switch(self):
        tts = _make_stub_tts(version="v5turbo")
        tts.prompt_cache["v5_ref_features"] = {"key": ("stale",), "value": ("stale",)}
        tts.init_sv_model = lambda: None
        tts.init_vocoder = mock.Mock()
        tts.empty_cache = mock.Mock()

        fake_ckpt = {
            "config": {
                "data": {
                    "filter_length": 2048,
                    "sampling_rate": 32000,
                    "hop_length": 640,
                    "win_length": 2048,
                    "n_speakers": 300,
                },
                "train": {"segment_size": 20480},
                "model": {},
            },
            "weight": {"enc_p.text_embedding.weight": torch.zeros((732, 192))},
        }

        # Switch v5turbo -> v2ProPlus: must clear v5 cache, clear ref_audio_path,
        # drop vocoder, and return acoustic runtime to CPU FP32.
        with mock.patch.object(
            tts_mod, "get_sovits_version_from_path_fast", return_value=("v2", "v2ProPlus", False)
        ), mock.patch.object(tts_mod, "load_sovits_new", return_value=fake_ckpt), \
             mock.patch.object(tts_mod, "SynthesizerTrn", side_effect=lambda *a, **k: _FakeVitsModel()):
            tts.init_vits_weights("fake_v2pp.pth")

        self.assertIsNone(tts.prompt_cache["v5_ref_features"])
        self.assertIsNone(tts.prompt_cache["ref_audio_path"])
        self.assertIsNone(tts.vocoder)
        self.assertEqual(tts.acoustic_device, torch.device("cpu"))
        self.assertEqual(tts.acoustic_precision, torch.float32)
        self.assertFalse(tts.configs.use_vocoder)

        # Switch v2ProPlus -> v5turbo with GSV_V5_MPS=0: acoustic stays CPU FP32, vocoder re-inited.
        tts.prompt_cache["v5_ref_features"] = {"key": ("stale2",), "value": ("stale2",)}
        with mock.patch.dict(os.environ, {"GSV_V5_MPS": "0"}), \
             mock.patch.object(
                 tts_mod, "get_sovits_version_from_path_fast", return_value=("v2", "v5turbo", False)
             ), mock.patch.object(tts_mod, "load_sovits_new", return_value=fake_ckpt), \
             mock.patch.object(tts_mod, "SynthesizerTrnV3", side_effect=lambda *a, **k: _FakeVitsModel()):
            tts.init_vits_weights("fake_v5turbo.pth")

        self.assertIsNone(tts.prompt_cache["v5_ref_features"])
        self.assertEqual(tts.acoustic_device, torch.device("cpu"))
        self.assertEqual(tts.acoustic_precision, torch.float32)
        self.assertTrue(tts.configs.use_vocoder)
        tts.init_vocoder.assert_called_once_with("v5turbo")

        # Switch with GSV_V5_MPS=1 and MPS available: acoustic runtime switches to (mps, float16).
        tts.init_vocoder.reset_mock()
        fake_v5 = _FakeVitsModel()
        to_calls = []

        def record_to(*a, **kw):
            to_calls.append(kw)
            return fake_v5

        fake_v5.to = record_to
        with mock.patch.dict(os.environ, {"GSV_V5_MPS": "1"}), \
             mock.patch.object(
                 tts_mod,
                 "resolve_acoustic_runtime",
                 return_value=(torch.device("mps"), torch.float16),
             ), mock.patch.object(
                 tts_mod, "get_sovits_version_from_path_fast", return_value=("v2", "v5turbo", False)
             ), mock.patch.object(tts_mod, "load_sovits_new", return_value=fake_ckpt), \
             mock.patch.object(tts_mod, "SynthesizerTrnV3", return_value=fake_v5):
            tts.init_vits_weights("fake_v5turbo.pth")

        self.assertEqual(tts.acoustic_device, torch.device("mps"))
        self.assertEqual(tts.acoustic_precision, torch.float16)
        self.assertEqual(to_calls, [{"device": torch.device("mps"), "dtype": torch.float16}])
        tts.init_vocoder.assert_called_once_with("v5turbo")


if __name__ == "__main__":
    unittest.main()
