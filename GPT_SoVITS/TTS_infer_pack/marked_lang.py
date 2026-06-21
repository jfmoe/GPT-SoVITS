"""片段标记解析(voxlab 本地补丁,marked_auto 多语种 TTS)。

LLM 在生成时用行内片段标记 `[[zh]]/[[ja]]/[[en]]` 标注每段语言。本模块把这样的
文本切成有序的 (语言, 子文本) 列表并剥掉标记,供 TextPreprocessor 在 `marked_auto`
模式下逐段各自走现有的"切句 + 音素化"流程(方案 B)。

独立新文件 —— upstream 无此文件,rebase 零冲突。只依赖 `re`,可脱离引擎重依赖单测。

设计见 voxlab `docs/specs/2026-06-20-llm-marked-language-tts-design.md`《解析器与错误处理》。
"""

import re
from typing import List, Tuple

# 宽匹配 [a-z] 以便把未知语言识别出来再报错;不含 '|',故漏剥的首行标记
# [[ja|pos-hi]] 不会被当片段标记 —— 它会落到"首个标记前有未标注文本"报错而非出声。
_TAG = re.compile(r"\[\[([a-z]{2,8})\]\]")
_ALLOWED = {"zh", "ja", "en"}  # 后续可加 ko / yue(同步改正则白名单 + v2_languages)


def _snippet(text: str, n: int = 60) -> str:
    """报错带可定位信息:回显触发文本,过长则截断,避免日志被整条回复刷屏。"""
    text = text.strip()
    return text if len(text) <= n else text[:n] + "…"


def parse_marked_language_text(text: str) -> List[Tuple[str, str]]:
    """`'[[zh]]今天好。[[ja]]次に。'` → `[('zh','今天好。'), ('ja','次に。')]`;剥标记 + 校验。

    标签作为片段起点,直到下一个标签或文本结束;不支持嵌套。纯空白片段忽略。

    严格失败、不静默(静默 fallback 会把语言错误藏成"发音怪",难定位):
    无标记 / 首个标记前有未标注文本 / 未知语言 / 解析后无有效片段 → raise ValueError。
    """
    matches = list(_TAG.finditer(text))
    if not matches:
        raise ValueError(f"marked_auto 文本不含任何 [[zh]]/[[ja]]/[[en]] 标记: {_snippet(text)!r}")
    if text[: matches[0].start()].strip():
        raise ValueError(f"首个标记前有未标注文本: {_snippet(text[: matches[0].start()])!r}")
    segments = []
    for i, m in enumerate(matches):
        lang = m.group(1)
        if lang not in _ALLOWED:
            raise ValueError(f"未知语言标记 [[{lang}]]")
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        seg = text[m.end() : end].strip()
        if seg:  # 忽略纯空白片段
            segments.append((lang, seg))
    if not segments:
        raise ValueError(f"marked_auto 解析后无有效片段(全部为空白?): {_snippet(text)!r}")
    return segments
