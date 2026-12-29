#!/usr/bin/env python3
"""对已入库文件重跑论文引用抽取（不重新嵌入向量）。"""

import asyncio
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import select  # noqa: E402

from models.database import AsyncSessionLocal  # noqa: E402
from models.schemas import File  # noqa: E402
from services.file_service import FileService  # noqa: E402
from services.knowledge.knowledge_service import get_knowledge_service  # noqa: E402
from services.knowledge.paper_catalog_service import get_paper_catalog_service  # noqa: E402
from storage import get_storage  # noqa: E402
from storage.chroma_client import get_chroma_client  # noqa: E402
from services.parser.document_parser import DocumentParser  # noqa: E402


async def reextract_for_file(
    file_service: FileService,
    parser: DocumentParser,
    knowledge_service,
    file_id: str,
    filename: str,
    clear_cites: bool = False,
) -> dict:
    file_record = await file_service.get_file_metadata(file_id)
    if not file_record:
        return {"file_id": file_id, "status": "not_found"}
    storage_path = file_record.storage_path
    content_bytes = await file_service.storage.download_file(storage_path)
    parse_result = await asyncio.to_thread(
        parser.parse_bytes,
        content=content_bytes,
        file_type=file_record.file_type,
        filename=file_record.filename,
    )
    cites_deleted = 0
    if clear_cites:
        cites_deleted = await knowledge_service.delete_cites_by_file_id(file_id)
    result = await knowledge_service.extract_paper_citations_and_store(
        content=parse_result.content,
        file_id=file_id,
        filename=filename or file_record.filename or "",
    )
    return {
        "file_id": file_id,
        "filename": file_record.filename,
        "status": "ok",
        "cites_deleted": cites_deleted,
        **result,
    }


async def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--clear-cites"]
    clear_cites = "--clear-cites" in sys.argv
    database_id = args[0] if args else None
    if database_id:
        await get_paper_catalog_service().load_merged_registry(database_id)
    knowledge_service = get_knowledge_service()
    parser = DocumentParser()

    async with AsyncSessionLocal() as db:
        storage = get_storage()
        chroma = get_chroma_client()
        file_service = FileService(db=db, storage=storage, chroma_client=chroma)

        query = select(File).where(File.status.in_(["completed", "indexed"]))
        if database_id:
            query = query.where(File.database_id == database_id)
        rows = (await db.execute(query)).scalars().all()

        results = []
        for file_record in rows:
            if file_record.file_type not in {"pdf", "doc", "docx", "txt"}:
                continue
            try:
                item = await reextract_for_file(
                    file_service,
                    parser,
                    knowledge_service,
                    file_record.file_id,
                    file_record.filename or "",
                    clear_cites=clear_cites,
                )
                results.append(item)
                print(
                    f"OK {file_record.filename}: "
                    f"papers={item.get('paper_entities_extracted')} "
                    f"cites={item.get('paper_relations_extracted')} "
                    f"cleared={item.get('cites_deleted', 0)}"
                )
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

    summary = {
        "processed": len(results),
        "ok": sum(1 for r in results if r.get("status") == "ok"),
        "errors": sum(1 for r in results if r.get("status") == "error"),
        "clear_cites": clear_cites,
        "items": results,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
