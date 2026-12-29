"""
清理 Chroma 中 file_id 在 MySQL 已不存在的孤儿向量。
"""

from typing import List, Optional, Set

from sqlalchemy import select

from models.database import AsyncSessionLocal
from models.schemas import File as FileModel
from storage.chroma_client import ChromaDBClient, get_chroma_client


def collect_chroma_file_ids(chroma_client: ChromaDBClient) -> Set[str]:
    collection = chroma_client.collection
    if collection.count() == 0:
        return set()

    batch_size = 500
    offset = 0
    file_ids: Set[str] = set()

    while True:
        batch = collection.get(
            limit=batch_size,
            offset=offset,
            include=["metadatas"],
        )
        metadatas = batch.get("metadatas") or []
        if not metadatas:
            break

        for metadata in metadatas:
            if metadata and metadata.get("file_id"):
                file_ids.add(str(metadata["file_id"]))

        if len(metadatas) < batch_size:
            break
        offset += batch_size

    return file_ids


async def load_mysql_file_ids() -> Set[str]:
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(select(FileModel.file_id))).all()
    return {str(row[0]) for row in rows if row[0]}


async def cleanup_orphan_vectors(
    chroma_client: Optional[ChromaDBClient] = None,
) -> dict:
    client = chroma_client or get_chroma_client()
    chroma_file_ids = collect_chroma_file_ids(client)
    mysql_file_ids = await load_mysql_file_ids()
    orphan_ids: List[str] = sorted(chroma_file_ids - mysql_file_ids)

    deleted = 0
    for file_id in orphan_ids:
        try:
            await client.delete_by_file_id(file_id)
            deleted += 1
        except Exception:
            continue

    return {
        "chroma_file_ids": len(chroma_file_ids),
        "mysql_file_ids": len(mysql_file_ids),
        "orphan_file_ids": orphan_ids,
        "orphan_count": len(orphan_ids),
        "deleted_count": deleted,
    }
