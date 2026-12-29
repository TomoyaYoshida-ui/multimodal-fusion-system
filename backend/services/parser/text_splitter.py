"""
文本智能切分服务
结构感知切分：清洗 → 按章节 → 章节内长度切分

Requirements: 2.5
"""

import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from services.parser.chunk_preprocess import preprocess_document_text

try:
    from config.settings import settings

    DEFAULT_CHUNK_SIZE = settings.CHUNK_SIZE
    DEFAULT_CHUNK_OVERLAP = settings.CHUNK_OVERLAP
    ENABLE_DYNAMIC_CHUNKING = getattr(settings, "ENABLE_DYNAMIC_CHUNKING", True)
    DEFAULT_DOCUMENT_CHUNK_SIZE = getattr(
        settings, "DOCUMENT_CHUNK_SIZE", DEFAULT_CHUNK_SIZE
    )
    DEFAULT_DOCUMENT_CHUNK_OVERLAP = getattr(
        settings, "DOCUMENT_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP
    )
    DEFAULT_TRANSCRIPT_CHUNK_SIZE = getattr(
        settings, "TRANSCRIPT_CHUNK_SIZE", DEFAULT_CHUNK_SIZE
    )
    DEFAULT_TRANSCRIPT_CHUNK_OVERLAP = getattr(
        settings, "TRANSCRIPT_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP
    )
    DEFAULT_AUDIO_FORMATS = set(getattr(settings, "SUPPORTED_AUDIO_FORMATS", []))
    DEFAULT_VIDEO_FORMATS = set(getattr(settings, "SUPPORTED_VIDEO_FORMATS", []))
except ImportError:
    DEFAULT_CHUNK_SIZE = 500
    DEFAULT_CHUNK_OVERLAP = 50
    ENABLE_DYNAMIC_CHUNKING = True
    DEFAULT_DOCUMENT_CHUNK_SIZE = 700
    DEFAULT_DOCUMENT_CHUNK_OVERLAP = 100
    DEFAULT_TRANSCRIPT_CHUNK_SIZE = 360
    DEFAULT_TRANSCRIPT_CHUNK_OVERLAP = 100
    DEFAULT_AUDIO_FORMATS = {"mp3", "wav", "m4a", "flac", "ogg", "aac"}
    DEFAULT_VIDEO_FORMATS = {"mp4", "avi", "mov", "mkv", "webm", "flv"}

LCMarkdownTextSplitter: Any
try:
    from langchain_text_splitters import MarkdownTextSplitter as _LCMarkdownTextSplitter

    LCMarkdownTextSplitter = _LCMarkdownTextSplitter
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    LCMarkdownTextSplitter = None

SECTION_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
PAGE_PATTERN = re.compile(r"##\s+Page\s+(\d+)")


class ChunkingError(Exception):
    """文本切分错误"""

    pass


def classify_section_type(title: str) -> str:
    lower = (title or "").strip().lower()
    if not lower:
        return "body"
    if lower in {"references", "bibliography", "参考文献"} or "reference" in lower:
        return "references"
    if "abstract" in lower:
        return "abstract"
    if any(
        k in lower
        for k in ("method", "approach", "methodology", "experiment", "evaluation")
    ):
        return "method"
    if any(
        k in lower
        for k in ("introduction", "related work", "background", "preliminar")
    ):
        return "introduction"
    if any(k in lower for k in ("conclusion", "discussion", "future work")):
        return "conclusion"
    return "body"


@dataclass
class ChunkMetadata:
    """文本块元数据"""

    chunk_index: int
    start_char: int
    end_char: int
    heading: Optional[str] = None
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    section_type: Optional[str] = None


@dataclass
class TextChunk:
    """文本块"""

    content: str
    metadata: ChunkMetadata


class TextSplitter:
    """文本智能切分器：Markdown 章节 + 章节内自适应块大小。"""

    @staticmethod
    def _normalize_file_type(file_type: Optional[str]) -> str:
        if not file_type:
            return ""
        normalized = file_type.strip().lower()
        if "." in normalized:
            normalized = normalized.rsplit(".", 1)[-1]
        return normalized

    @classmethod
    def get_chunk_profile(cls, file_type: Optional[str] = None) -> tuple[int, int]:
        if not ENABLE_DYNAMIC_CHUNKING:
            return DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP

        normalized_type = cls._normalize_file_type(file_type)
        if (
            normalized_type in DEFAULT_AUDIO_FORMATS
            or normalized_type in DEFAULT_VIDEO_FORMATS
        ):
            return DEFAULT_TRANSCRIPT_CHUNK_SIZE, DEFAULT_TRANSCRIPT_CHUNK_OVERLAP
        return DEFAULT_DOCUMENT_CHUNK_SIZE, DEFAULT_DOCUMENT_CHUNK_OVERLAP

    @classmethod
    def from_file_type(
        cls, file_type: Optional[str] = None, use_langchain: bool = True
    ) -> "TextSplitter":
        chunk_size, chunk_overlap = cls.get_chunk_profile(file_type=file_type)
        return cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            use_langchain=use_langchain,
        )

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        use_langchain: bool = True,
    ):
        self.chunk_size = chunk_size or DEFAULT_CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or DEFAULT_CHUNK_OVERLAP
        self.use_langchain = use_langchain and LANGCHAIN_AVAILABLE

    def get_section_chunk_profile(self, section_type: str) -> tuple[int, int]:
        st = (section_type or "body").lower()
        if st == "references":
            return max(2000, self.chunk_size), 0
        if st == "abstract":
            return min(500, self.chunk_size), min(50, self.chunk_overlap)
        if st == "method":
            return max(1000, self.chunk_size), max(100, self.chunk_overlap)
        if st == "conclusion":
            return min(500, self.chunk_size), min(50, self.chunk_overlap)
        return self.chunk_size, self.chunk_overlap

    def _get_splitter(self, chunk_size: int, chunk_overlap: int):
        if self.use_langchain and LCMarkdownTextSplitter is not None:
            return LCMarkdownTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        return None

    def split_text(self, text: str) -> List[str]:
        return [chunk.content for chunk in self.split_text_with_metadata(text)]

    def _iter_sections(self, text: str) -> List[Tuple[str, str, str, int]]:
        matches = list(SECTION_HEADING_RE.finditer(text))
        if not matches:
            return [("", "body", text, 0)]

        sections: List[Tuple[str, str, str, int]] = []
        if matches[0].start() > 0:
            preamble = text[: matches[0].start()].strip()
            if preamble:
                sections.append(("", "body", preamble, 0))

        for idx, match in enumerate(matches):
            title = match.group(2).strip()
            body_start = match.end()
            body_end = (
                matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            )
            body = text[body_start:body_end].strip()
            if body:
                sections.append(
                    (title, classify_section_type(title), body, match.start())
                )
        return sections or [("", "body", text, 0)]

    def _split_body(
        self, body: str, chunk_size: int, chunk_overlap: int
    ) -> List[str]:
        if not body or not re.search(r"\S", body):
            return []
        if len(body) <= chunk_size:
            return [body]

        splitter = self._get_splitter(chunk_size, chunk_overlap)
        if splitter is not None:
            parts = splitter.split_text(body)
            return [p for p in parts if re.search(r"\S", p)]

        return self._split_by_length(body, chunk_size, chunk_overlap)

    @staticmethod
    def _split_by_length(
        text: str, chunk_size: int, chunk_overlap: int
    ) -> List[str]:
        if not text:
            return []

        chunks: List[str] = []
        text_len = len(text)
        start = 0

        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk = text[start:end]
            if re.search(r"\S", chunk):
                chunks.append(chunk)
            if end >= text_len:
                break
            if chunk_overlap > 0 and chunk_overlap < chunk_size:
                next_start = end - chunk_overlap
            else:
                next_start = end
            if next_start <= start:
                next_start = start + 1
            start = next_start

        return chunks

    def split_text_with_metadata(self, text: str) -> List[TextChunk]:
        cleaned = preprocess_document_text(text)
        if not cleaned or not re.search(r"\S", cleaned):
            return []

        result: List[TextChunk] = []
        chunk_index = 0

        for section_title, section_type, body, section_offset in self._iter_sections(
            cleaned
        ):
            size, overlap = self.get_section_chunk_profile(section_type)
            parts = self._split_body(body, size, overlap)
            current_page: Optional[int] = None

            for part in parts:
                page_match = PAGE_PATTERN.search(part)
                if page_match:
                    current_page = int(page_match.group(1))

                heading = section_title or None
                heading_match = re.search(
                    r"^(#{1,6})\s+(.+)$", part, re.MULTILINE
                )
                if heading_match:
                    heading = heading_match.group(2).strip()

                search_key = part[: min(50, len(part))]
                start_pos = cleaned.find(search_key, section_offset)
                if start_pos == -1:
                    start_pos = section_offset

                metadata = ChunkMetadata(
                    chunk_index=chunk_index,
                    start_char=start_pos,
                    end_char=start_pos + len(part),
                    heading=heading,
                    page_number=current_page,
                    section_title=section_title or None,
                    section_type=section_type,
                )
                result.append(TextChunk(content=part, metadata=metadata))
                chunk_index += 1

        return result

    def get_chunk_count(self, text: str) -> int:
        return len(self.split_text(text))

    @staticmethod
    def reconstruct_text(chunks: List[str], separator: str = "\n\n") -> str:
        return separator.join(chunks)

    @staticmethod
    def verify_coverage(original: str, chunks: List[str]) -> bool:
        original_words = set(re.findall(r"\S+", original))
        chunk_words: set[str] = set()
        for chunk in chunks:
            chunk_words.update(re.findall(r"\S+", chunk))
        return original_words.issubset(chunk_words)
