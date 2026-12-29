"""MemPalace 检索与会话记忆（native/proxy + wake-up + retrieval log）。"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from config.settings import settings
from services.mempalace_service import MemPalaceStatus, get_mempalace_service
from services.search.search_service import SearchFilter, SearchResult, get_search_service


@dataclass
class MemPalaceSearchResult:
    results: List[SearchResult]
    source: str
    mode: str
    fallback_used: bool


class MemPalaceRetrievalService:
    def get_status(self) -> MemPalaceStatus:
        return get_mempalace_service().get_status()

    def _conv_dir(self, conversation_id: str) -> str:
        base = settings.MEMPALACE_WORKSPACE
        return os.path.join(base, "convos", conversation_id)

    async def wake_up(
        self, conversation_id: Optional[str], database_id: str
    ) -> str:
        if not conversation_id:
            return ""
        conv_dir = self._conv_dir(conversation_id)
        parts: List[str] = []
        context_path = os.path.join(conv_dir, "context.json")
        log_path = os.path.join(conv_dir, "retrieval_log.json")
        if os.path.isfile(context_path):
            try:
                with open(context_path, encoding="utf-8") as f:
                    data = json.load(f)
                summary = data.get("summary") or data.get("last_answer_preview")
                if summary:
                    parts.append(f"上轮摘要: {str(summary)[:500]}")
            except (OSError, json.JSONDecodeError):
                pass
        if os.path.isfile(log_path):
            try:
                with open(log_path, encoding="utf-8") as f:
                    logs = json.load(f)
                if isinstance(logs, list) and logs:
                    last = logs[-1]
                    parts.append(
                        f"上轮检索: {last.get('channel', '')} "
                        f"query={str(last.get('query', ''))[:80]}"
                    )
            except (OSError, json.JSONDecodeError):
                pass
        if parts:
            return "\n".join(parts)
        return ""

    async def append_retrieval_log(
        self,
        conversation_id: Optional[str],
        entry: Dict[str, Any],
    ) -> None:
        if not conversation_id:
            return
        conv_dir = self._conv_dir(conversation_id)
        os.makedirs(conv_dir, exist_ok=True)
        log_path = os.path.join(conv_dir, "retrieval_log.json")
        logs: List[Dict[str, Any]] = []
        if os.path.isfile(log_path):
            try:
                with open(log_path, encoding="utf-8") as f:
                    logs = json.load(f)
                if not isinstance(logs, list):
                    logs = []
            except (OSError, json.JSONDecodeError):
                logs = []
        entry = dict(entry)
        entry["ts"] = datetime.utcnow().isoformat() + "Z"
        logs.append(entry)
        logs = logs[-20:]
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

    async def search(
        self,
        query: str,
        database_id: str,
        top_k: int = 10,
        file_ids: Optional[List[str]] = None,
        wing: Optional[str] = None,
        room: Optional[str] = None,
    ) -> MemPalaceSearchResult:
        status = self.get_status()
        search_service = get_search_service()
        filters = None
        if file_ids:
            filters = SearchFilter(file_ids=file_ids)

        if status.enabled and status.available and status.mode == "native":
            try:
                results = await self._cli_search(
                    query, database_id, top_k, file_ids
                )
                if results is not None:
                    return MemPalaceSearchResult(
                        results=results,
                        source="mempalace_cli",
                        mode=status.mode,
                        fallback_used=False,
                    )
            except Exception:
                pass

        initial_top_k = min(max(top_k * 2, top_k), 24)
        results = await search_service.search_with_rerank(
            query=query,
            database_id=database_id,
            top_k=top_k,
            initial_top_k=initial_top_k,
            filters=filters,
        )
        fallback = status.mode != "native" or not status.available
        return MemPalaceSearchResult(
            results=results,
            source="mempalace" if status.available else "internal",
            mode=status.mode,
            fallback_used=fallback,
        )

    async def _cli_search(
        self,
        query: str,
        database_id: str,
        top_k: int,
        file_ids: Optional[List[str]],
    ) -> Optional[List[SearchResult]]:
        cmd = settings.MEMPALACE_COMMAND
        if not cmd or (not os.path.isfile(cmd) and not shutil.which(cmd)):
            return None

        args = [
            cmd,
            "search",
            "--database-id",
            database_id,
            "--query",
            query,
            "--top-k",
            str(top_k),
        ]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=settings.MEMPALACE_WORKSPACE,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode != 0 or not stdout:
            return None
        try:
            payload = json.loads(stdout.decode("utf-8"))
        except json.JSONDecodeError:
            return None
        items = payload.get("results") or payload.get("items") or []
        if not isinstance(items, list):
            return None
        if not items:
            return None

        results = []
        for idx, item in enumerate(items[:top_k]):
            if not isinstance(item, dict):
                continue
            results.append(SearchResult(
                chunk_id=item.get("chunk_id", f"cli_{idx}_{hash(query) % 10000}"),
                file_id=item.get("file_id", f"cli_file_{idx}"),
                content=item.get("content", ""),
                score=float(item.get("score", 0.5)),
                metadata=None,
                file_metadata={
                    "filename": item.get("filename", "unknown"),
                    "source": "mempalace_cli",
                },
            ))
        return results if results else None


_retrieval_service: Optional[MemPalaceRetrievalService] = None


def get_mempalace_retrieval_service() -> MemPalaceRetrievalService:
    global _retrieval_service
    if _retrieval_service is None:
        _retrieval_service = MemPalaceRetrievalService()
    return _retrieval_service
