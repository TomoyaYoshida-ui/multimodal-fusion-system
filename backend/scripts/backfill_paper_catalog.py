#!/usr/bin/env python3
"""对已入库 PDF/文档回填 paper_catalog 并刷新运行时注册表。"""

import asyncio
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import select  # noqa: E402

from models.database import AsyncSessionLocal, init_db  # noqa: E402
from models.schemas import File  # noqa: E402
from services.file_service import FileService  # noqa: E402
from services.knowledge.paper_catalog_service import get_paper_catalog_service  # noqa: E402
from services.knowledge.paper_citation_utils import seed_builtin_paper_registry  # noqa: E402
from services.parser.document_parser import DocumentParser  # noqa: E402
from storage import get_storage  # noqa: E402
from storage.chroma_client import get_chroma_client  # noqa: E402

TEXT_TYPES = {"pdf", "doc", "docx", "txt", "md"}


async def backfill_file(
    file_service: FileService,
    parser: DocumentParser,
    catalog_service,
    file_id: str,
) -> dict:
    file_record = await file_service.get_file_metadata(file_id)
    if not file_record:
        return {"file_id": file_id, "status": "not_found"}

    content_bytes = await file_service.storage.download_file(file_record.storage_path)
    parse_result = await asyncio.to_thread(
        parser.parse_bytes,
        content=content_bytes,
        file_type=file_record.file_type,
        filename=file_record.filename,
    )
    meta = await catalog_service.upsert_from_file(
        file_id=file_id,
        database_id=file_record.database_id,
        filename=file_record.filename or "",
        content=parse_result.content,
    )
    if not meta:
        return {
            "file_id": file_id,
            "filename": file_record.filename,
            "status": "skipped",
            "reason": "no_paper_meta",
        }
    return {
        "file_id": file_id,
        "filename": file_record.filename,
        "status": "ok",
        "paper_key": meta.paper_key,
        "canonical_name": meta.canonical_name,
    }


async def main() -> None:
    database_id = sys.argv[1] if len(sys.argv) > 1 else None
    catalog_service = get_paper_catalog_service()
    parser = DocumentParser()

    # 确保 arxiv ID 匹配可用
    seed_builtin_paper_registry()

    await init_db()

    async with AsyncSessionLocal() as db:
        storage = get_storage()
        chroma = get_chroma_client()
        file_service = FileService(db=db, storage=storage, chroma_client=chroma)

        query = select(File).where(File.status.in_(["completed", "indexed"]))
        if database_id:
            query = query.where(File.database_id == database_id)
        rows = (await db.execute(query)).scalars().all()

        results = []
        merged_dbs: set[str] = set()
        for file_record in rows:
            if (file_record.file_type or "").lower() not in TEXT_TYPES:
                continue
            try:
                item = await backfill_file(
                    file_service, parser, catalog_service, file_record.file_id
                )
                results.append(item)
                if item.get("status") == "ok":
                    merged_dbs.add(file_record.database_id)
                    print(
                        f"OK {item['filename']}: {item['paper_key']} "
                        f"({item['canonical_name'][:60]})"
                    )
                else:
                    print(f"SKIP {file_record.filename}: {item.get('reason', item['status'])}")
            except Exception as exc:
                results.append(
                    {
                        "file_id": file_record.file_id,
                        "filename": file_record.filename,
                        "status": "error",
                        "error": str(exc),
                    }
                )
                print(f"ERR {file_record.filename}: {exc}")

        for db_id in merged_dbs:
            merged = await catalog_service.load_merged_registry(db_id)
            print(f"Registry merged for {db_id}: {len(merged)} papers")

        out_dir = BACKEND_ROOT / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "paper_catalog_backfill.json"
        out_path.write_text(
            json.dumps(
                {
                    "database_id": database_id,
                    "total": len(results),
                    "ok": sum(1 for r in results if r.get("status") == "ok"),
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Report: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
