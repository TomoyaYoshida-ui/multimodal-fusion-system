"""根据查询词从 chunk 中提取更有代表性的预览片段。"""

from __future__ import annotations

import re
from typing import List, Optional


def _tokenize_for_preview(text: str) -> List[str]:
    if not text:
        return []

    tokens: List[str] = []
    for word in re.findall(r"[a-zA-Z0-9]{2,}", text):
        tokens.append(word.lower())
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        tokens.append(segment)

    seen = set()
    unique: List[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        unique.append(token)
    return unique[:20]


def build_snippet_preview(
    content: str,
    query: Optional[str] = None,
    max_length: int = 500,
) -> str:
    """从 chunk 中截取与 query 最相关的窗口，避免总是展示 chunk 开头。"""
    if not content:
        return ""

    normalized = content.strip()
    if len(normalized) <= max_length:
        return normalized

    tokens = _tokenize_for_preview(query or "")
    if not tokens:
        return normalized[:max_length].rstrip() + "…"

    lower_content = normalized.lower()
    anchor = -1
    for token in sorted(tokens, key=len, reverse=True):
        pos = lower_content.find(token)
        if pos >= 0:
            anchor = pos
            break

    if anchor < 0:
        best_pos = 0
        best_score = -1
        step = max(1, max_length // 4)
        for start in range(0, len(normalized) - max_length + 1, step):
            window = lower_content[start : start + max_length]
            score = sum(1 for token in tokens if token in window)
            if score > best_score:
                best_score = score
                best_pos = start
        anchor = best_pos

    lead = max_length // 3
    start = max(0, min(anchor - lead, len(normalized) - max_length))
    end = min(len(normalized), start + max_length)
    excerpt = normalized[start:end].strip()

    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(normalized) else ""
    return f"{prefix}{excerpt}{suffix}"
