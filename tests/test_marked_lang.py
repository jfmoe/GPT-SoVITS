#!/usr/bin/env python3
"""片段标记解析器 parse_marked_language_text 的单元测试(stdlib unittest)。

voxlab 本地补丁(marked_auto 多语种 TTS)的引擎侧纯函数单测。只测纯解析行为,
不加载模型/不起引擎。直接把 TTS_infer_pack 目录加进 sys.path 按顶层模块导入
marked_lang —— 绕开 TTS_infer_pack/__init__.py(会拉 torch/transformers 重依赖)。

运行: pixi run python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "GPT_SoVITS" / "TTS_infer_pack"))

from marked_lang import parse_marked_language_text  # noqa: E402


class ParseMarkedLanguageTextTest(unittest.TestCase):
    # --- happy path ---

    def test_zh_ja_mixed_splits_and_strips_tags(self):
        # AC:中日整句并存正确切分、标记剥除
        segs = parse_marked_language_text("[[zh]]今天好。[[ja]]次に。")
        self.assertEqual(segs, [("zh", "今天好。"), ("ja", "次に。")])

    def test_zh_ja_en_three_way_mix(self):
        segs = parse_marked_language_text("[[zh]]你好。[[ja]]こんにちは。[[en]]Hello.")
        self.assertEqual(
            segs, [("zh", "你好。"), ("ja", "こんにちは。"), ("en", "Hello.")]
        )

    def test_one_tag_covers_multiple_sentences(self):
        # 一个 [[zh]] 标记管多句:解析在切句之前,标记不会被切散
        segs = parse_marked_language_text("[[zh]]第一句。第二句。[[ja]]最後。")
        self.assertEqual(segs, [("zh", "第一句。第二句。"), ("ja", "最後。")])

    def test_single_segment(self):
        self.assertEqual(parse_marked_language_text("[[ja]]おはよう。"), [("ja", "おはよう。")])

    def test_segment_with_embedded_english_kept_verbatim(self):
        # 段内夹英文不需另标,原样留给下游 zh 分支(其按英文读拉丁文)
        segs = parse_marked_language_text("[[zh]]我在用 GPT 测试。[[ja]]終わり。")
        self.assertEqual(segs, [("zh", "我在用 GPT 测试。"), ("ja", "終わり。")])

    # --- whitespace handling ---

    def test_blank_only_segment_ignored(self):
        # 纯空白片段忽略,不进结果
        segs = parse_marked_language_text("[[zh]]   [[ja]]次に。")
        self.assertEqual(segs, [("ja", "次に。")])

    def test_leading_and_trailing_whitespace_stripped(self):
        segs = parse_marked_language_text("[[zh]]  今天好。  [[ja]]  次に。  ")
        self.assertEqual(segs, [("zh", "今天好。"), ("ja", "次に。")])

    # --- strict failures (raise, never silent fallback) ---

    def test_no_tag_raises(self):
        with self.assertRaises(ValueError):
            parse_marked_language_text("今天好。次に。")

    def test_unknown_language_tag_raises(self):
        with self.assertRaises(ValueError):
            parse_marked_language_text("[[zh]]今天好。[[fr]]Bonjour.")

    def test_unmarked_prefix_raises(self):
        with self.assertRaises(ValueError):
            parse_marked_language_text("开头未标注。[[zh]]今天好。")

    def test_all_blank_segments_raises(self):
        with self.assertRaises(ValueError):
            parse_marked_language_text("[[zh]]   [[ja]]   ")

    def test_leaked_inline_first_line_tag_raises_as_unmarked_prefix(self):
        # 防泄漏:漏剥的首行标记 [[ja|pos-hi]] 含 '|',正则不认 → 落"未标注前缀"报错,
        # 而非被当片段读出来
        with self.assertRaises(ValueError):
            parse_marked_language_text("[[ja|pos-hi]]次に。")


if __name__ == "__main__":
    unittest.main()
