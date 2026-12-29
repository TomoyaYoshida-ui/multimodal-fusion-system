"""动态论文目录：入库写入 + 与种子注册表合并。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import AsyncSessionLocal
from models.schemas import PaperCatalog
from services.knowledge.paper_citation_utils import (
    PaperMeta,
    decode_aliases_and_full_title,
    encode_full_title_alias,
    infer_paper_meta_from_content,
    merge_runtime_registry,
    resolve_paper_from_filename,
)


def infer_paper_meta_from_document(
    content: str, filename: str = ""
) -> Optional[PaperMeta]:
    """优先从文首推断作者/年份/标题；已入库 arXiv 则复用注册表记录。"""
    registered = resolve_paper_from_filename(filename)
    if registered and not registered.paper_key.startswith("arxiv_"):
        return registered

    meta = infer_paper_meta_from_content(content, filename)
    if meta:
        return meta

    return registered


class PaperCatalogService:
    async def upsert_from_file(
        self,
        file_id: str,
        database_id: str,
        filename: str,
        content: str,
        paper_meta: Optional[PaperMeta] = None,
        db: Optional[AsyncSession] = None,
    ) -> Optional[PaperMeta]:
        meta = paper_meta or infer_paper_meta_from_document(content, filename)
        if not meta:
            return None

        alias_payload = list(meta.aliases or [])
        title_alias = encode_full_title_alias(meta.full_title)
        if title_alias:
            alias_payload.append(title_alias)
        aliases_json = json.dumps(
            list(dict.fromkeys(alias_payload)), ensure_ascii=False
        )
        arxiv_id = meta.arxiv_ids[0] if meta.arxiv_ids else None

        async def _write(session: AsyncSession) -> None:
            row = await session.get(PaperCatalog, file_id)
            if row is None:
                session.add(
                    PaperCatalog(
                        file_id=file_id,
                        database_id=database_id,
                        paper_key=meta.paper_key,
                        canonical_name=meta.canonical_name,
                        aliases_json=aliases_json,
                        arxiv_id=arxiv_id,
                        filename=filename or "",
                    )
                )
            else:
                row.database_id = database_id
                row.paper_key = meta.paper_key
                row.canonical_name = meta.canonical_name
                row.aliases_json = aliases_json
                row.arxiv_id = arxiv_id
                row.filename = filename or row.filename
            await session.commit()

        if db is not None:
            await _write(db)
        else:
            async with AsyncSessionLocal() as session:
                await _write(session)
        return meta

    async def load_merged_registry(
        self, database_id: Optional[str] = None
    ) -> Dict[str, PaperMeta]:
        async with AsyncSessionLocal() as session:
            query = select(PaperCatalog)
            if database_id:
                query = query.where(PaperCatalog.database_id == database_id)
            rows = (await session.execute(query)).scalars().all()

        dynamic: Dict[str, PaperMeta] = {}
        for row in rows:
            try:
                raw_aliases = json.loads(row.aliases_json or "[]")
            except json.JSONDecodeError:
                raw_aliases = []
            if not isinstance(raw_aliases, list):
                raw_aliases = []
            aliases, full_title = decode_aliases_and_full_title(raw_aliases)
            arxiv_ids = [row.arxiv_id] if row.arxiv_id else []
            existing = dynamic.get(row.paper_key)
            if existing:
                merged_aliases = list(
                    dict.fromkeys(existing.aliases + aliases + [row.paper_key])
                )
                merged_arxiv = list(dict.fromkeys(existing.arxiv_ids + arxiv_ids))
                dynamic[row.paper_key] = PaperMeta(
                    paper_key=row.paper_key,
                    canonical_name=existing.canonical_name or row.canonical_name,
                    aliases=merged_aliases,
                    arxiv_ids=merged_arxiv,
                    full_title=existing.full_title or full_title,
                )
            else:
                dynamic[row.paper_key] = PaperMeta(
                    paper_key=row.paper_key,
                    canonical_name=row.canonical_name,
                    aliases=aliases,
                    arxiv_ids=arxiv_ids,
                    full_title=full_title,
                )

        merged = dict(dynamic)
        merge_runtime_registry(merged)
        return merged

    async def list_papers_for_api(self, database_id: str) -> List[Dict[str, Any]]:
        async with AsyncSessionLocal() as session:
            rows = (
                await session.execute(
                    select(PaperCatalog).where(
                        PaperCatalog.database_id == database_id
                    )
                )
            ).scalars().all()

        by_key: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            try:
                aliases = json.loads(row.aliases_json or "[]")
            except json.JSONDecodeError:
                aliases = []
            entry = by_key.setdefault(
                row.paper_key,
                {
                    "paper_key": row.paper_key,
                    "canonical_name": row.canonical_name,
                    "aliases": list(aliases),
                    "arxiv_ids": [],
                    "in_library": True,
                    "file_ids": [],
                    "files": [],
                },
            )
            if row.arxiv_id and row.arxiv_id not in entry["arxiv_ids"]:
                entry["arxiv_ids"].append(row.arxiv_id)
            entry["file_ids"].append(row.file_id)
            entry["files"].append(
                {"file_id": row.file_id, "filename": row.filename}
            )
            entry["aliases"] = list(dict.fromkeys(entry["aliases"] + aliases))

        return list(by_key.values())

    async def resolve_file_ids_for_paper(
        self, paper_key: str, database_id: str
    ) -> List[str]:
        async with AsyncSessionLocal() as session:
            rows = (
                await session.execute(
                    select(PaperCatalog.file_id).where(
                        PaperCatalog.database_id == database_id,
                        PaperCatalog.paper_key == paper_key,
                    )
                )
            ).scalars().all()
        return list(rows)


_catalog_service: Optional[PaperCatalogService] = None


def get_paper_catalog_service() -> PaperCatalogService:
    global _catalog_service
    if _catalog_service is None:
        _catalog_service = PaperCatalogService()
    return _catalog_service
