"""文档切块前的 OCR/Markdown 清洗（通用规则，不依赖具体论文）。"""

from __future__ import annotations

import re

_PAGE_LINE_RE = re.compile(r"^##\s+Page\s+\d+\s*$", re.MULTILINE)
_IMAGE_URL_RE = re.compile(
    r"https?://\S*(?:bcebos\.com|amazonaws\.com|img_in_image_box)[^\s]*",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def preprocess_document_text(text: str) -> str:
    """清洗 OCR Markdown：去页码行、图片 URL、HTML 标签，压缩空行。"""
    content = text or ""
    if not content.strip():
        return ""

    content = _IMAGE_URL_RE.sub("", content)
    content = _HTML_TAG_RE.sub(" ", content)

    cleaned_lines: list[str] = []
    for raw in content.splitlines():
        line = raw.rstrip()
        if _PAGE_LINE_RE.fullmatch(line.strip()):
            continue
        if re.fullmatch(r"##\s+Page\s+\d+\s*", line.strip()):
            continue
        cleaned_lines.append(line)

    content = "\n".join(cleaned_lines)
    content = re.sub(r"[ \t]+\n", "\n", content)
    content = re.sub(r"\n{3,}", "\n\n", content)
    return content.strip()
