"""检索结果 chunk 质量过滤（无 search_service 依赖，避免循环导入）。"""

from __future__ import annotations

import re
from typing import List, TypeVar

_PAGE_ONLY_RE = re.compile(r"^## Page \d+\s*$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")

T = TypeVar("T")

EMBED_MIN_CHARS = 80


def is_page_only_chunk(content: str) -> bool:
    stripped = (content or "").strip()
    if not stripped:
        return True
    return bool(_PAGE_ONLY_RE.fullmatch(stripped))


def is_low_quality_chunk(content: str, min_chars: int = EMBED_MIN_CHARS) -> bool:
    """嵌入/检索前的通用质量门控。"""
    stripped = (content or "").strip()
    if not stripped or is_page_only_chunk(stripped):
        return True
    if len(stripped) < min_chars:
        return True
    alnum = sum(1 for c in stripped if c.isalnum())
    if alnum < min_chars * 0.25:
        return True
    html_tags = len(_HTML_TAG_RE.findall(stripped))
    if html_tags > 8 and html_tags * 10 > len(stripped):
        return True
    return False


def should_embed_chunk(content: str, min_chars: int = EMBED_MIN_CHARS) -> bool:
    return not is_low_quality_chunk(content, min_chars=min_chars)


def is_references_section(section_type: str = "", section_title: str = "") -> bool:
    st = (section_type or "").strip().lower()
    if st == "references":
        return True
    title = (section_title or "").strip().lower()
    return title in {"references", "bibliography", "参考文献"} or "reference" in title


def filter_page_only_chunks(results: List[T]) -> List[T]:
    """丢弃仅含 ``## Page N`` 的空 chunk。"""
    return [r for r in results if not is_page_only_chunk(getattr(r, "content", "") or "")]


def filter_references_chunks(results: List[T]) -> List[T]:
    """丢弃 References 段 chunk（RAG 正文问答默认使用）。"""
    filtered: List[T] = []
    for item in results:
        meta = getattr(item, "metadata", None)
        section_type = getattr(meta, "section_type", None) if meta else None
        section_title = getattr(meta, "section_title", None) if meta else None
        if is_references_section(section_type or "", section_title or ""):
            continue
        filtered.append(item)
    return filtered
