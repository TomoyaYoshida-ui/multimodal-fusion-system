from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import settings


class ZhuaiService:
    def __init__(self) -> None:
        self._enabled = settings.ZHUAI_ENABLED

    def _ensure_zhuai_importable(self) -> None:
        configured_path = settings.ZHUAI_PROJECT_PATH
        if configured_path:
            zhuai_root = Path(configured_path).expanduser()
            if not zhuai_root.is_absolute():
                repo_root = Path(__file__).resolve().parents[2]
                zhuai_root = (repo_root / zhuai_root).resolve()
        else:
            repo_root = Path(__file__).resolve().parents[2]
            zhuai_root = repo_root / "Zhuai"

        if zhuai_root.is_dir():
            zhuai_path = str(zhuai_root)
            if zhuai_path not in sys.path:
                sys.path.insert(0, zhuai_path)

    def is_available(self) -> bool:
        if not self._enabled:
            return False
        try:
            self._ensure_zhuai_importable()
            import zhuai as _

            return True
        except Exception:
            return False

    def _normalize_sources(self, sources: Optional[List[str]]) -> List[str]:
        if not sources:
            return settings.ZHUAI_DEFAULT_SOURCES
        return [s.lower().replace(" ", "") for s in sources]

    async def _run_search(
        self,
        query: str,
        *,
        max_results: int,
        sources: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> tuple[List[Dict[str, Any]], Dict[str, str]]:
        if not self._enabled:
            return [], {}

        self._ensure_zhuai_importable()

        from zhuai import PaperSearcher

        max_results = min(max_results, settings.ZHUAI_MAX_RESULTS)
        sources_to_use = self._normalize_sources(sources)

        searcher = PaperSearcher(sources=sources_to_use, timeout=settings.ZHUAI_DOWNLOAD_TIMEOUT_SECONDS)

        if filters:
            from zhuai.core.query_parser import create_filter_from_options

            search_filter = create_filter_from_options(**filters)
            papers = await searcher.search_advanced(
                query=query,
                search_filter=search_filter,
                max_results=max_results,
                sources=sources_to_use,
                show_progress=False,
            )
        else:
            papers = await searcher.search(
                query=query,
                max_results=max_results,
                sources=sources_to_use,
                show_progress=False,
            )

        # Upstream Zhuai currently does not expose per-source diagnostics.
        return [p.to_dict() for p in papers], {}

    async def search(
        self,
        query: str,
        *,
        max_results: int,
        sources: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        papers, _ = await self._run_search(
            query,
            max_results=max_results,
            sources=sources,
            filters=filters,
        )
        return papers

    async def search_with_diagnostics(
        self,
        query: str,
        *,
        max_results: int,
        sources: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> tuple[List[Dict[str, Any]], Dict[str, str]]:
        return await self._run_search(
            query,
            max_results=max_results,
            sources=sources,
            filters=filters,
        )

    @staticmethod
    def _sanitize_filename(title: str) -> str:
        clean = "".join(c if c not in '<>:"/\\|?*' else "_" for c in (title or "paper"))
        clean = " ".join(clean.split()).strip()
        return clean[:120] or "paper"

    async def crawl_papers(
        self,
        query: str,
        *,
        max_results: int,
        sources: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search papers and download PDFs for import pipeline."""
        if not self._enabled:
            return []

        self._ensure_zhuai_importable()
        from zhuai import PaperSearcher
        from zhuai.core.query_parser import create_filter_from_options

        requested = min(max_results, settings.ZHUAI_IMPORT_MAX_PAPERS)
        source_list = self._normalize_sources(sources)
        # Use a larger candidate pool so failed downloads do not quickly exhaust import attempts.
        search_size = min(max(requested * 8, requested), settings.ZHUAI_MAX_RESULTS)
        download_dir = os.path.join(tempfile.gettempdir(), "zhuai_import_cache")
        os.makedirs(download_dir, exist_ok=True)

        searcher = PaperSearcher(
            sources=source_list,
            timeout=settings.ZHUAI_DOWNLOAD_TIMEOUT_SECONDS,
            download_dir=download_dir,
        )

        try:
            if filters:
                search_filter = create_filter_from_options(**filters)
                papers = await searcher.search_advanced(
                    query=query,
                    search_filter=search_filter,
                    max_results=search_size,
                    sources=source_list,
                    show_progress=False,
                )
            else:
                papers = await searcher.search(
                    query=query,
                    max_results=search_size,
                    sources=source_list,
                    show_progress=False,
                )

            results: List[Dict[str, Any]] = []
            downloaded_count = 0
            for paper in papers:
                # Stop only after enough successful downloads are collected.
                if downloaded_count >= requested:
                    break
                if not getattr(paper, "pdf_url", None):
                    continue

                paper_dict = paper.to_dict()
                try:
                    download_result = await searcher.download_papers(
                        [paper], show_progress=False, format="pdf"
                    )
                    success = False
                    filepath = ""
                    error_message = "download_failed"
                    for _, (ok, val) in download_result.items():
                        success = bool(ok)
                        if success:
                            filepath = str(val)
                        else:
                            error_message = str(val)
                        break

                    if success and filepath:
                        if not filepath.lower().endswith(".pdf"):
                            filepath = f"{filepath}.pdf"
                        downloaded_count += 1
                        results.append(
                            {
                                "status": "downloaded",
                                "title": paper_dict.get("title", ""),
                                "source": paper_dict.get("source"),
                                "source_url": paper_dict.get("source_url"),
                                "pdf_url": paper_dict.get("pdf_url"),
                                "local_path": filepath,
                                "filename": f"{self._sanitize_filename(paper_dict.get('title', 'paper'))}.pdf",
                            }
                        )
                    else:
                        results.append(
                            {
                                "status": "failed",
                                "title": paper_dict.get("title", ""),
                                "source": paper_dict.get("source"),
                                "source_url": paper_dict.get("source_url"),
                                "pdf_url": paper_dict.get("pdf_url"),
                                "message": error_message,
                            }
                        )
                except Exception as exc:
                    results.append(
                        {
                            "status": "failed",
                            "title": paper_dict.get("title", ""),
                            "source": paper_dict.get("source"),
                            "source_url": paper_dict.get("source_url"),
                            "pdf_url": paper_dict.get("pdf_url"),
                            "message": str(exc),
                        }
                    )

            return results
        finally:
            try:
                await searcher.close()
            except Exception:
                pass


_zhuai_service: ZhuaiService | None = None


def get_zhuai_service() -> ZhuaiService:
    global _zhuai_service
    if _zhuai_service is None:
        _zhuai_service = ZhuaiService()
    return _zhuai_service
