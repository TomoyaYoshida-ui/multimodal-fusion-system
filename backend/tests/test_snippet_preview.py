from utils.snippet_preview import build_snippet_preview


def test_build_snippet_preview_returns_full_content_when_short():
    content = "RAPTOR uses recursive summarization."
    assert build_snippet_preview(content, "RAPTOR", max_length=100) == content


def test_build_snippet_preview_prefers_query_relevant_window():
    filler = "x" * 300
    content = (
        f"{filler} RAPTOR clusters similar chunks and summarizes them with an LLM. "
        f"{filler}"
    )
    preview = build_snippet_preview(content, "RAPTOR clustering summarization", max_length=160)
    assert "RAPTOR clusters similar chunks" in preview
    assert preview.startswith("…")


def test_build_snippet_preview_falls_back_to_prefix_without_query():
    content = "a" * 600
    preview = build_snippet_preview(content, query=None, max_length=100)
    assert preview.startswith("a" * 100)
    assert preview.endswith("…")
