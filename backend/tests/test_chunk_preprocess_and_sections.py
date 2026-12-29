"""结构感知切块：清洗、章节分类与 references 过滤。"""

import os
import sys

import pytest

_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from services.parser.chunk_preprocess import preprocess_document_text
from services.parser.text_splitter import TextSplitter, classify_section_type
from services.search.chunk_filters import (
    filter_references_chunks,
    is_references_section,
    should_embed_chunk,
)


class _FakeResult:
    def __init__(self, content: str, section_type: str = "", section_title: str = ""):
        self.content = content
        self.metadata = type(
            "M",
            (),
            {"section_type": section_type, "section_title": section_title},
        )()


def test_preprocess_removes_page_lines_and_urls():
    raw = (
        "## Page 1\n"
        "Introduction text here with enough length to pass quality gates.\n\n"
        "https://example.bcebos.com/img_in_image_box/foo.png\n"
        "## Page 2\n"
        "More body content that should remain after preprocessing step."
    )
    cleaned = preprocess_document_text(raw)
    assert "## Page" not in cleaned
    assert "bcebos.com" not in cleaned
    assert "Introduction text" in cleaned
    assert "More body content" in cleaned


def test_classify_section_type():
    assert classify_section_type("References") == "references"
    assert classify_section_type("3. Methodology") == "method"
    assert classify_section_type("Introduction") == "introduction"
    assert classify_section_type("Conclusion") == "conclusion"


def test_splitter_assigns_section_metadata():
    text = (
        "# Introduction\n"
        "This section explains the motivation for the work in sufficient detail.\n\n"
        "# References\n"
        "[1] Author et al. 2020. A very long reference entry that should stay "
        "in the references section without being embedded for RAG retrieval."
    )
    splitter = TextSplitter(chunk_size=200, chunk_overlap=20, use_langchain=False)
    chunks = splitter.split_text_with_metadata(text)
    types = {c.metadata.section_type for c in chunks}
    assert "introduction" in types
    assert "references" in types
    intro = next(c for c in chunks if c.metadata.section_type == "introduction")
    assert intro.metadata.section_title == "Introduction"


def test_should_embed_skips_short_and_page_only():
    assert not should_embed_chunk("## Page 3")
    assert not should_embed_chunk("short")
    assert should_embed_chunk(
        "A sufficiently long paragraph with enough alphanumeric content "
        "for embedding and retrieval quality gates to pass validation."
    )


def test_filter_references_chunks():
    results = [
        _FakeResult("body chunk", section_type="body"),
        _FakeResult("ref chunk", section_type="references"),
        _FakeResult("bib chunk", section_title="Bibliography"),
    ]
    filtered = filter_references_chunks(results)
    assert len(filtered) == 1
    assert filtered[0].content == "body chunk"


def test_is_references_section():
    assert is_references_section("references", "")
    assert is_references_section("", "Bibliography")
    assert not is_references_section("method", "Experiments")
