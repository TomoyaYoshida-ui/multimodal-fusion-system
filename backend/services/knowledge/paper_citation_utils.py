"""学术论文引用抽取、注册表与规范化工具。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

REF_SECTION_START_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,3}\s*)?(?:references|bibliography|参考文献)\s*:?\s*(?:\n|$)",
    re.IGNORECASE,
)

ET_AL_YEAR_RE = re.compile(
    r"([A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+)?)\s+et\s+al\.?\s*[,]?\s*(\d{4})",
    re.IGNORECASE,
)
AUTHOR_YEAR_RE = re.compile(
    r"([A-Z][A-Za-z\-']+)\s*[,]?\s+(\d{4})",
)
BRACKET_REF_RE = re.compile(r"^\s*\[(\d+)\]\s*(.+)$", re.MULTILINE)
ARXIV_IN_FILENAME_RE = re.compile(r"(\d{4}\.\d{4,5})")

NOISE_PAPER_RE = re.compile(
    r"^(?:ACL|EMNLP|NeurIPS|ICLR|ICML|NAACL|CVPR|AAAI|IJCAI|KDD|WWW|"
    r"Conference|Proceedings|Workshop|Symposium|arXiv|OpenReview|"
    r"International|Annual|Journal|Transactions|Nature|Science)\b",
    re.IGNORECASE,
)

_RUNTIME_REGISTRY: Dict[str, PaperMeta] = {}


def merge_runtime_registry(registry: Dict[str, PaperMeta]) -> None:
    global _RUNTIME_REGISTRY
    _RUNTIME_REGISTRY = dict(registry)


def get_effective_registry() -> Dict[str, PaperMeta]:
    return dict(_RUNTIME_REGISTRY)


# 内置论文种子注册表（与 conftest.py 中 _TEST_REGISTRY 保持同步）
_BUILTIN_SEED_REGISTRY: Dict[str, PaperMeta] = {}


def _init_builtin_seed_registry() -> None:
    """延迟初始化内置种子注册表（避免模块加载顺序问题）"""
    global _BUILTIN_SEED_REGISTRY
    if _BUILTIN_SEED_REGISTRY:
        return
    _BUILTIN_SEED_REGISTRY = {
        "lewis_2020": PaperMeta(
            paper_key="lewis_2020",
            canonical_name="Lewis et al. 2020",
            aliases=["lewis"],
            arxiv_ids=["2005.11401"],
        ),
        "edge_2024": PaperMeta(
            paper_key="edge_2024",
            canonical_name="Edge et al. 2024",
            aliases=["graphrag", "edge"],
            arxiv_ids=["2409.14924"],
        ),
        "sarthi_2024": PaperMeta(
            paper_key="sarthi_2024",
            canonical_name="Sarthi et al. 2024",
            aliases=["raptor", "sarthi"],
            arxiv_ids=["2401.18059"],
        ),
        "yan_2024": PaperMeta(
            paper_key="yan_2024",
            canonical_name="Yan et al. 2024",
            aliases=["crag", "yan"],
            arxiv_ids=["2401.15884"],
        ),
        "li_2026": PaperMeta(
            paper_key="li_2026",
            canonical_name="Li et al. 2026",
            aliases=["star", "li"],
            arxiv_ids=["2605.18765"],
        ),
        "jiang_2023": PaperMeta(
            paper_key="jiang_2023",
            canonical_name="Jiang et al. 2023",
            aliases=["flare", "jiang"],
            arxiv_ids=["2305.06983"],
        ),
        "gupta_2024": PaperMeta(
            paper_key="gupta_2024",
            canonical_name="Gupta et al. 2024",
            aliases=["gupta"],
            arxiv_ids=["2410.12837"],
        ),
        "chinthareddy_2026": PaperMeta(
            paper_key="chinthareddy_2026",
            canonical_name="Chinthareddy 2026",
            aliases=["chinthareddy"],
            arxiv_ids=["2601.08773"],
        ),
    }


def seed_builtin_paper_registry() -> None:
    """将内置论文种子注入运行时注册表（供生产环境使用）。"""
    global _RUNTIME_REGISTRY
    _init_builtin_seed_registry()
    _RUNTIME_REGISTRY.update(_BUILTIN_SEED_REGISTRY)


FULL_TITLE_ALIAS_PREFIX = "full_title:"


@dataclass
class PaperMeta:
    paper_key: str
    canonical_name: str
    aliases: List[str] = field(default_factory=list)
    arxiv_ids: List[str] = field(default_factory=list)
    full_title: str = ""

    def to_source_dict(self) -> Dict[str, Any]:
        payload = {
            "name": self.canonical_name,
            "type": "paper",
            "paper_key": self.paper_key,
            "description": "paper_registry",
        }
        if self.full_title:
            payload["full_title"] = self.full_title
        return payload



def list_registry_papers() -> List[PaperMeta]:
    return list(get_effective_registry().values())


def get_paper_by_key(paper_key: str) -> Optional[PaperMeta]:
    return get_effective_registry().get((paper_key or "").strip())


def is_valid_cite_paper_key(paper_key: str, name: str = "") -> bool:
    key = (paper_key or "").strip()
    if not key or key.startswith("arxiv_"):
        return False
    if key in get_effective_registry():
        return True
    if re.match(r"^[a-z]+_\d{4}$", key):
        return True
    if ET_AL_YEAR_RE.search(name or ""):
        return bool(re.match(r"^[a-z]+_\d{4}$", key))
    if AUTHOR_YEAR_RE.search(name or ""):
        return bool(re.match(r"^[a-z]+_\d{4}$", key))
    return False


def arxiv_id_to_year(arxiv_id: str) -> str:
    m = re.match(r"(\d{2})", (arxiv_id or "").strip())
    if not m:
        return ""
    yy = int(m.group(1))
    return str(1900 + yy if yy >= 90 else 2000 + yy)


def extract_title_acronym(title: str) -> str:
    m = re.match(r"^([A-Z][A-Z0-9\-+]{2,})\s*:", (title or "").strip())
    return m.group(1) if m else ""


def _normalize_header_line(raw: str) -> str:
    line = re.sub(r"^#+\s*", "", (raw or "").strip())
    line = re.sub(r"<[^>]+>", "", line)
    # 移除 PaddleOCR 输出的 LaTeX 上标/脚注标记 ($ ^{1*} $ 等)
    line = re.sub(r"\$\s*\^\{[^}]*\}\s*(?:\*?)\s*\$", "", line)
    return line.strip()


def extract_document_title(head: str) -> str:
    lines: List[str] = []
    for raw in (head or "").splitlines():
        line = _normalize_header_line(raw)
        if not line:
            continue
        lower = line.lower()
        if re.fullmatch(r"page\s+\d+", lower):
            continue
        if lower.startswith(("abstract", "keywords", "contents", "table of")):
            continue
        lines.append(line)

    for line in lines[:8]:
        if extract_title_acronym(line) or len(line) >= 18:
            return line
    return lines[0] if lines else ""


NON_AUTHOR_TOKENS = {
    "china", "university", "institute", "school", "department", "laboratory",
    "lab", "college", "research", "academy", "national", "international",
    "conference", "journal", "arxiv", "proceedings", "cardiffnlp", "engineer",
    "software", "reliable", "abstract", "keywords", "email", "corresponding",
}


def _first_author_surname(author_fragment: str) -> str:
    fragment = (author_fragment or "").strip()
    if not fragment:
        return ""
    first_person = fragment.split(",")[0].strip()
    tokens = [t for t in first_person.split() if t]
    if not tokens:
        return ""
    surname = tokens[-1]
    if surname.lower() in NON_AUTHOR_TOKENS:
        return ""
    return surname


def _header_before_abstract(content: str, limit: int = 4000) -> str:
    text = (content or "")[:limit]
    match = re.search(r"(?:^|\n)\s*#{0,3}\s*abstract\b", text, re.IGNORECASE)
    if match:
        return text[: match.start()]
    return text


def _looks_like_author_line(line: str) -> bool:
    line = (line or "").strip()
    if not line or len(line) < 6:
        return False
    lower = line.lower()
    if lower.startswith(("abstract", "keywords", "contents", "table of")):
        return False
    if ET_AL_YEAR_RE.search(line):
        return False
    if re.search(r"\b(19|20)\d{2}\b", line):
        return False
    parts = [p.strip() for p in line.split(",") if p.strip()]
    if len(parts) < 1:
        return False
    name_pattern = re.compile(r"^[A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\.\-']+)?$")
    valid = sum(1 for part in parts[:6] if name_pattern.match(part))
    return valid >= max(1, min(2, len(parts)))


def extract_author_line_after_title(head: str) -> str:
    lines: List[str] = []
    for raw in (head or "").splitlines():
        line = _normalize_header_line(raw)
        if not line:
            continue
        lower = line.lower()
        if re.fullmatch(r"page\s+\d+", lower):
            continue
        lines.append(line)
    if not lines:
        return ""

    title_idx = 0
    for idx, line in enumerate(lines[:6]):
        if extract_title_acronym(line) or len(line) >= 18:
            title_idx = idx
            break

    for line in lines[title_idx + 1 : title_idx + 6]:
        lower = line.lower()
        if lower.startswith(("abstract", "keywords", "contents")):
            break
        if _looks_like_author_line(line):
            return line
    return ""


def extract_author_year_from_header(
    content: str, filename: str = ""
) -> Optional[Tuple[str, str, str]]:
    """从文首推断 (paper_key, year, canonical_name)。"""
    preabstract = _header_before_abstract(content, 4500)
    arxiv_match = ARXIV_IN_FILENAME_RE.search((filename or "").lower())
    year = arxiv_id_to_year(arxiv_match.group(1)) if arxiv_match else ""
    if not year:
        year_match = re.search(r"\b(19|20)\d{2}\b", preabstract[:1200])
        year = year_match.group(0) if year_match else ""

    author_line = extract_author_line_after_title(preabstract)
    if author_line and year:
        surname = _first_author_surname(author_line)
        if surname:
            key = normalize_paper_key(surname, year)
            canonical = f"{surname} et al. {year}"
            return key, year, canonical

    if year:
        for match in ET_AL_YEAR_RE.finditer(preabstract[:1200]):
            author = match.group(1).strip()
            ref_year = match.group(2)
            if ref_year != year:
                continue
            if author.lower() in NON_AUTHOR_TOKENS:
                continue
            key = normalize_paper_key(author, ref_year)
            if key:
                return key, ref_year, f"{author} et al. {ref_year}"
    return None


def infer_paper_meta_from_content(
    content: str, filename: str = ""
) -> Optional[PaperMeta]:
    """从 PDF/文档文首推断论文元数据（与具体考试题库无关）。"""
    head = (content or "")[:5000]
    title = extract_document_title(head)
    author_info = extract_author_year_from_header(content, filename)
    if not author_info:
        return None

    paper_key, _year, canonical_name = author_info
    if not paper_key:
        return None

    aliases: List[str] = []
    acronym = extract_title_acronym(title)
    if acronym:
        aliases.append(acronym.lower())
    aliases.extend(_aliases_from_title_tokens(title))
    aliases = list(dict.fromkeys(a for a in aliases if a))

    arxiv_m = ARXIV_IN_FILENAME_RE.search((filename or "").lower())
    arxiv_ids = [arxiv_m.group(1)] if arxiv_m else []

    existing = get_paper_by_key(paper_key)
    if existing:
        merged_aliases = list(dict.fromkeys(existing.aliases + aliases))
        merged_arxiv = list(dict.fromkeys(existing.arxiv_ids + arxiv_ids))
        return PaperMeta(
            paper_key=paper_key,
            canonical_name=existing.canonical_name or canonical_name,
            aliases=merged_aliases,
            arxiv_ids=merged_arxiv,
            full_title=existing.full_title or title,
        )

    return PaperMeta(
        paper_key=paper_key,
        canonical_name=canonical_name,
        aliases=aliases,
        arxiv_ids=arxiv_ids,
        full_title=title,
    )


def _aliases_from_title_tokens(title: str) -> List[str]:
    aliases: List[str] = []
    title = (title or "").strip()
    if not title:
        return aliases
    for token in re.findall(r"[A-Za-z][A-Za-z0-9\-+]{2,}", title):
        if len(token) >= 3 and token.lower() not in {"the", "and", "for", "with"}:
            aliases.append(token.lower())
    return list(dict.fromkeys(aliases))[:8]


def extract_bibliographic_title(line: str) -> str:
    text = (line or "").strip()
    if not text:
        return ""
    patterns = (
        r"et\s+al\.?\s*[,]?\s*\d{4}\.\s*(.+?)(?:\.\s*(?:In\s+|Proceedings|Proc\.|"
        r"Conference|Journal|arXiv|doi:|https?://|\(\d{4}\))|\.\s*$)",
        r"\b(19|20)\d{2}\.\s*(.+?)(?:\.\s*(?:In\s+|Proceedings|Proc\.|"
        r"Conference|Journal|arXiv|doi:|https?://|\(\d{4}\))|\.\s*$)",
    )
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if not m:
            continue
        title = m.group(m.lastindex).strip().rstrip(".")
        if len(title) >= 8 and not is_noise_paper_name(title):
            return title
    return ""


def format_paper_display(
    name: str,
    paper_key: str = "",
    full_title: str = "",
) -> str:
    key = (paper_key or paper_key_from_name(name)).strip()
    meta = get_paper_by_key(key)
    canonical = canonicalize_paper_name(name, key)
    title = (full_title or (meta.full_title if meta else "")).strip()
    if title and title.lower() not in canonical.lower():
        return f"{title} ({canonical})"
    return canonical


def encode_full_title_alias(full_title: str) -> str:
    title = (full_title or "").strip()
    if not title:
        return ""
    return f"{FULL_TITLE_ALIAS_PREFIX}{title}"


def decode_aliases_and_full_title(
    raw_aliases: List[Any],
) -> Tuple[List[str], str]:
    aliases: List[str] = []
    full_title = ""
    for item in raw_aliases or []:
        text = str(item or "").strip()
        if not text:
            continue
        if text.startswith(FULL_TITLE_ALIAS_PREFIX):
            full_title = text[len(FULL_TITLE_ALIAS_PREFIX):].strip()
        else:
            aliases.append(text)
    return aliases, full_title


def normalize_paper_key(author: str, year: str) -> str:
    author = (author or "").strip().lower()
    parts = re.findall(r"[a-z]+", author)
    author_token = parts[-1] if parts else re.sub(
        r"[^a-z]", "", author.split()[0] if author else ""
    )
    year = re.sub(r"\D", "", year or "")
    if not author_token or not year:
        return ""
    return f"{author_token}_{year}"


def paper_key_from_name(name: str) -> str:
    text = (name or "").strip()
    if not text:
        return ""
    for meta in get_effective_registry().values():
        if text.lower() == meta.canonical_name.lower():
            return meta.paper_key
        for alias in meta.aliases:
            if text.lower() == alias.lower():
                return meta.paper_key
    m = ET_AL_YEAR_RE.search(text)
    if m:
        key = normalize_paper_key(m.group(1), m.group(2))
        if key in get_effective_registry():
            return key
        return key
    m = AUTHOR_YEAR_RE.search(text)
    if m:
        key = normalize_paper_key(m.group(1), m.group(2))
        if key in get_effective_registry():
            return key
        return key
    lower = text.lower()
    for meta in get_effective_registry().values():
        for alias in meta.aliases:
            if alias.lower() == lower or alias.lower() in lower:
                return meta.paper_key
    return re.sub(r"[^a-z0-9]+", "_", lower).strip("_")


def is_noise_paper_name(name: str) -> bool:
    name = (name or "").strip()
    if not name or len(name) < 6:
        return True
    if NOISE_PAPER_RE.search(name):
        return True
    if re.fullmatch(r"[A-Z][a-z]+\s+\d{4}", name):
        return True
    return False


def canonicalize_paper_name(name: str, paper_key: str = "") -> str:
    key = paper_key or paper_key_from_name(name)
    meta = get_paper_by_key(key)
    if meta:
        return meta.canonical_name
    return name


def resolve_paper_from_filename(filename: str) -> Optional[PaperMeta]:
    """仅当注册表中已有 arXiv/别名匹配时返回；否则交给文首推断。"""
    name_lower = (filename or "").lower()
    m = ARXIV_IN_FILENAME_RE.search(name_lower)
    if m:
        arxiv_id = m.group(1)
        for meta in get_effective_registry().values():
            if arxiv_id in meta.arxiv_ids:
                return meta
        return None
    for meta in get_effective_registry().values():
        for alias in meta.aliases:
            if len(alias) >= 4 and alias.lower() in name_lower:
                return meta
        if meta.paper_key.replace("_", "") in name_lower.replace(".", ""):
            return meta
    return None


def resolve_paper_from_query(text: str) -> Optional[PaperMeta]:
    q = (text or "").strip()
    if not q:
        return None
    lower = q.lower()
    for meta in get_effective_registry().values():
        if meta.canonical_name.lower() in lower:
            return meta
        for alias in meta.aliases:
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                return meta
    m = ET_AL_YEAR_RE.search(q)
    if m:
        key = normalize_paper_key(m.group(1), m.group(2))
        return get_paper_by_key(key)
    return None


def resolve_paper_query(query: str) -> Tuple[str, str]:
    meta = resolve_paper_from_query(query)
    if meta:
        return meta.canonical_name, meta.paper_key
    q = (query or "").strip()
    key = paper_key_from_name(q)
    return q, key


def get_academic_query_expansion(paper_key: str) -> str:
    meta = get_paper_by_key(paper_key)
    if not meta:
        return ""
    parts = [meta.canonical_name] + list(meta.aliases)
    return " ".join(dict.fromkeys(parts))


def extract_references_section(content: str) -> str:
    content = content or ""
    match = REF_SECTION_START_RE.search(content)
    if match:
        return content[match.end():].strip()
    if len(content) > 12000:
        return content[-8000:].strip()
    return ""


def strip_references_section(content: str) -> str:
    """去掉 References/Bibliography 段，供 LLM 实体/关系抽取使用。"""
    content = (content or "").strip()
    if not content:
        return ""
    match = REF_SECTION_START_RE.search(content)
    if match:
        return content[: match.start()].strip()
    return content


_BODY_SECTION_TYPES = frozenset(
    {"abstract", "introduction", "method", "conclusion"}
)
_SECTION_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def build_body_extraction_text(content: str, max_chars: int = 6000) -> str:
    """为正文知识抽取准备文本：清洗、去 References、优先 Abstract/Method 等章节。"""
    from services.parser.chunk_preprocess import preprocess_document_text
    from services.parser.text_splitter import classify_section_type

    cleaned = preprocess_document_text(content or "")
    body = strip_references_section(cleaned)
    if not body:
        return ""

    matches = list(_SECTION_HEADING_RE.finditer(body))
    if not matches:
        return body[:max_chars]

    parts: List[str] = []
    if matches[0].start() > 0:
        preamble = body[: matches[0].start()].strip()
        if preamble:
            parts.append(preamble)

    for idx, match in enumerate(matches):
        title = match.group(2).strip()
        section_type = classify_section_type(title)
        if section_type == "references" or section_type not in _BODY_SECTION_TYPES:
            continue
        section_start = match.end()
        section_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        section_text = body[section_start:section_end].strip()
        if section_text:
            parts.append(f"# {title}\n{section_text}")

    combined = "\n\n".join(parts) if parts else body
    if len(combined) <= max_chars:
        return combined
    return combined[:max_chars]


def extract_inline_citation_spans(text: str, limit: int = 4000) -> List[str]:
    spans: List[str] = []
    for m in ET_AL_YEAR_RE.finditer((text or "")[:limit]):
        spans.append(f"{m.group(1)} et al. {m.group(2)}")
    return spans


def parse_citation_from_reference_line(line: str) -> Optional[str]:
    """从单行参考文献解析 Author et al. YYYY（兼容 ACM / 分号作者列表等）。"""
    line = (line or "").strip()
    if not line or len(line) < 12:
        return None

    match = ET_AL_YEAR_RE.search(line)
    if match:
        author = match.group(1).strip()
        if author.lower() not in NON_AUTHOR_TOKENS:
            return f"{author} et al. {match.group(2)}"

    match = re.search(
        r"^([A-Z][A-Za-z\-']+)\s*,(?:.*?)et\s+al\.?\s*[,]?\s*(\d{4})\b",
        line,
        re.IGNORECASE,
    )
    if match and match.group(1).lower() not in NON_AUTHOR_TOKENS:
        return f"{match.group(1)} et al. {match.group(2)}"

    match = re.search(
        r"^(?:\[\d+\]\s*)?"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z\-']+)+)"
        r"(?:,\s*[A-Z][a-z]+(?:\s+[A-Z][a-z\-']+)*)*"
        r"(?:,\s*and\s+[A-Z][a-z]+(?:\s+[A-Z][a-z\-']+)*)?\.\s*(\d{4})\.",
        line,
    )
    if match:
        surname = match.group(1).strip().split()[-1]
        if surname.lower() not in NON_AUTHOR_TOKENS:
            return f"{surname} et al. {match.group(2)}"

    match = re.search(
        r"^([A-Z][A-Za-z\-']+)\s*,.*?\.\s*(\d{4})\.",
        line,
    )
    if match and match.group(1).lower() not in NON_AUTHOR_TOKENS:
        return f"{match.group(1)} et al. {match.group(2)}"
    return None


def rule_extract_papers_from_references(text: str) -> List[Dict[str, Any]]:
    """仅从 References 段落按行抽取论文（降噪）。"""
    papers: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    text = text or ""

    def add_paper(name: str, raw_line: str = "") -> None:
        name = re.sub(r"\s+", " ", (name or "").strip())
        if is_noise_paper_name(name):
            return
        key = paper_key_from_name(name)
        if not key or key in seen_keys or not is_valid_cite_paper_key(key, name):
            return
        seen_keys.add(key)
        canonical = canonicalize_paper_name(name, key)
        full_title = extract_bibliographic_title(raw_line)
        meta = get_paper_by_key(key)
        if not full_title and meta and meta.full_title:
            full_title = meta.full_title
        papers.append(
            {
                "name": canonical,
                "type": "paper",
                "paper_key": key,
                "full_title": full_title,
                "description": raw_line[:200] if raw_line else "references_line",
            }
        )

    for line in text.splitlines():
        line = line.strip()
        if not line or len(line) < 12:
            continue
        bracket = BRACKET_REF_RE.match(line)
        if bracket:
            line = bracket.group(2).strip()
        citation = parse_citation_from_reference_line(line)
        if citation:
            add_paper(citation, line)

    return papers


def rule_extract_papers_from_text(text: str) -> List[Dict[str, Any]]:
    """兼容旧接口：优先 References 按行抽取。"""
    return rule_extract_papers_from_references(text)


def infer_source_paper(content: str, filename: str = "") -> Optional[Dict[str, Any]]:
    """从注册表、文首元数据或文件名推断当前论文。"""
    meta = resolve_paper_from_filename(filename)
    if meta:
        return meta.to_source_dict()

    meta = infer_paper_meta_from_content(content, filename)
    if meta:
        return meta.to_source_dict()

    head = (content or "")[:2500]
    for reg_meta in get_effective_registry().values():
        title_pat = reg_meta.canonical_name.split(" et al")[0]
        if len(title_pat) >= 3 and title_pat.lower() in head.lower():
            return reg_meta.to_source_dict()
        for alias in reg_meta.aliases:
            if len(alias) >= 3 and re.search(
                rf"\b{re.escape(alias)}\b", head, re.IGNORECASE
            ):
                return reg_meta.to_source_dict()

    title_match = re.search(r"(?:^|\n)([A-Z][^\n]{10,120}?)(?:\n|$)", head)
    if title_match:
        title = title_match.group(1).strip()
        key = paper_key_from_name(title)
        reg = get_paper_by_key(key)
        if reg:
            return reg.to_source_dict()
    return None


def filter_paper_citation_titles(names: List[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for name in names or []:
        if is_noise_paper_name(name):
            continue
        key = paper_key_from_name(name)
        canonical = format_paper_display(name, key)
        if canonical in seen:
            continue
        seen.add(canonical)
        out.append(canonical)
    return out


def chunk_references(text: str, chunk_size: int = 3500) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        extra = len(line) + (1 if current else 0)
        if current and current_len + extra > chunk_size:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += extra
    if current:
        chunks.append("\n".join(current))
    return chunks
