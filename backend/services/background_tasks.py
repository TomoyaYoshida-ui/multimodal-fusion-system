"""
后台任务处理模块
实现文件处理的异步后台任务

Requirements: 2.1, 7.7
"""

import asyncio
import logging
import time
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from models.database import AsyncSessionLocal
from models.schemas import File
from services.embedding.embedding_service import EmbeddingService, get_embedding_service
from services.embedding.image_embedding_service import (
    ImageEmbeddingNotAvailable,
    get_image_embedding_service,
)
from services.file_service import FileService
from services.knowledge.knowledge_service import KnowledgeService, get_knowledge_service
from services.knowledge.paper_citation_utils import resolve_paper_from_filename
from services.knowledge.paper_catalog_service import get_paper_catalog_service
from services.parser.document_parser import DocumentParser, ParseError
from services.parser.text_splitter import ChunkMetadata, TextSplitter
from services.search.chunk_filters import should_embed_chunk
from services.task_manager import (
    TaskInfo,
    TaskManager,
    TaskStatus,
    TaskType,
    get_memory_task_manager,
)
from services.vector.vector_store import (
    VectorMetadata,
    VectorStoreService,
    get_vector_store_service,
)
from storage import get_storage
from storage.chroma_client import get_chroma_client

# 配置日志
logger = logging.getLogger(__name__)


def _build_kg_extraction_text(content: str, head: int = 8000) -> str:
    """为 LLM 知识抽取准备正文：清洗、去掉 References（引用走独立管线）。"""
    from services.parser.chunk_preprocess import preprocess_document_text
    from services.knowledge.paper_citation_utils import strip_references_section

    content = preprocess_document_text(content or "")
    body = strip_references_section(content)
    if not body:
        return ""
    if len(body) <= head:
        return body
    return body[:head]


async def _extract_document_knowledge_graph(
    knowledge_service: KnowledgeService,
    content: str,
    file_id: str,
    filename: str,
    catalog_meta: Optional[Any],
) -> Dict[str, Any]:
    """文档三层入库：cites 引用层 + 目录 concept 种子 + 正文 concept/org。"""
    paper_result = await knowledge_service.extract_paper_citations_and_store(
        content=content,
        file_id=file_id,
        filename=filename or "",
    )
    source_entity_id = paper_result.get("source_entity_id")
    source_paper_key = paper_result.get("source_paper_key") or ""

    seed_result: Dict[str, Any] = {
        "entities_stored": 0,
        "relations_stored": 0,
    }
    if catalog_meta and source_entity_id:
        seed_result = await knowledge_service.seed_paper_concepts_from_catalog(
            file_id=file_id,
            paper_meta=catalog_meta,
            source_paper_entity_id=source_entity_id,
        )

    body_result = await knowledge_service.extract_body_knowledge_and_store(
        content=content,
        file_id=file_id,
        source_paper_entity_id=source_entity_id,
        source_paper_key=source_paper_key,
    )

    await knowledge_service.delete_disconnected_entities(file_id=file_id)

    return {
        "entities_stored": (
            paper_result.get("entities_stored", 0)
            + seed_result.get("entities_stored", 0)
            + body_result.get("entities_stored", 0)
        ),
        "relations_stored": (
            paper_result.get("relations_stored", 0)
            + seed_result.get("relations_stored", 0)
            + body_result.get("relations_stored", 0)
        ),
    }


def _build_chunk_metadata(
    chunk_index: int,
    chunk: str,
    file_id: str,
    file_record: File,
    paper_key: Optional[str] = None,
    paper_title: Optional[str] = None,
    chunk_meta: Optional[ChunkMetadata] = None,
) -> VectorMetadata:
    import re
    from uuid import uuid4

    page_number = chunk_meta.page_number if chunk_meta else None
    if page_number is None:
        page_match = re.search(r"^##\s+Page\s+(\d+)", chunk, flags=re.MULTILINE)
        page_number = int(page_match.group(1)) if page_match else None

    first_line = chunk.splitlines()[0] if chunk.splitlines() else ""
    heading_level = None
    if first_line.startswith("#"):
        heading_level = len(first_line) - len(first_line.lstrip("#"))

    section_title = chunk_meta.section_title if chunk_meta else None
    section_type = chunk_meta.section_type if chunk_meta else None

    return VectorMetadata(
        chunk_id=str(uuid4()),
        file_id=file_id,
        database_id=file_record.database_id,
        chunk_index=chunk_index,
        file_type=file_record.file_type,
        page_number=page_number,
        heading_level=heading_level,
        paper_key=paper_key,
        paper_title=paper_title,
        section_title=section_title,
        section_type=section_type,
    )


async def _embed_and_store_indexed_chunks(
    indexed_chunks: list[tuple[int, str, Optional[ChunkMetadata]]],
    file_id: str,
    file_record: File,
    embedding_service: EmbeddingService,
    vector_store: VectorStoreService,
    paper_key: Optional[str] = None,
    paper_title: Optional[str] = None,
) -> int:
    """按长度排序后微批向量化，并分批写入 Chroma。"""
    batch_size = max(1, settings.EMBEDDING_BATCH_SIZE)
    sorted_chunks = sorted(indexed_chunks, key=lambda item: len(item[1]))
    total_vectors = 0
    embed_started = time.perf_counter()

    for offset in range(0, len(sorted_chunks), batch_size):
        batch = sorted_chunks[offset : offset + batch_size]
        documents = [chunk for _, chunk, _ in batch]
        batch_started = time.perf_counter()
        embeddings = await asyncio.to_thread(embedding_service.embed_batch, documents)
        batch_embed_elapsed = time.perf_counter() - batch_started

        metadatas = [
            _build_chunk_metadata(
                chunk_index,
                chunk,
                file_id,
                file_record,
                paper_key,
                paper_title,
                chunk_meta,
            )
            for chunk_index, chunk, chunk_meta in batch
        ]

        store_started = time.perf_counter()
        vector_ids = await vector_store.add_vectors(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        store_elapsed = time.perf_counter() - store_started
        total_vectors += len(vector_ids)
        logger.info(
            f"Processing file {file_id}: Batch {offset // batch_size + 1} "
            f"embedded {len(documents)} chunks in {batch_embed_elapsed:.2f}s, "
            f"stored in {store_elapsed:.2f}s"
        )

    embed_elapsed = time.perf_counter() - embed_started
    logger.info(
        f"Processing file {file_id}: Embedded {len(sorted_chunks)} chunks "
        f"in {embed_elapsed:.2f}s (batch_size={batch_size})"
    )
    return total_vectors


class FileProcessingError(Exception):
    """文件处理错误"""

    pass


async def process_file_async(
    file_id: str,
    task_id: Optional[str] = None,
    skip_embedding: bool = False,
    skip_knowledge: bool = False,
) -> Dict[str, Any]:
    """
    异步处理文件的完整流程

    处理步骤:
    1. 获取文件信息
    2. 下载文件内容
    3. 解析文档（OCR/文本提取）
    4. 文本切分
    5. 向量化并存储
    6. 知识图谱抽取（可选）
    7. 更新文件状态

    Args:
        file_id: 文件ID
        task_id: 任务ID（可选，用于进度跟踪）
        skip_embedding: 是否跳过向量化
        skip_knowledge: 是否跳过知识图谱抽取

    Returns:
        处理结果统计

    Raises:
        FileProcessingError: 处理失败
    """
    task_manager = get_memory_task_manager()
    steps: list[dict[str, Any]] = []
    result: Dict[str, Any] = {
        "file_id": file_id,
        "task_id": task_id,
        "status": "processing",
        "steps": steps,
        "chunks_count": 0,
        "vectors_count": 0,
        "entities_count": 0,
        "relations_count": 0,
    }

    # 创建任务（如果没有提供）
    if not task_id:
        task_info = await task_manager.create_task(
            task_type=TaskType.FILE_PROCESS.value, file_id=file_id
        )
        task_id = task_info.task_id
        result["task_id"] = task_id

    # 开始任务
    await task_manager.start_task(task_id)

    async with AsyncSessionLocal() as db:
        try:
            # Step 1: 获取文件信息 (10%)
            logger.info(f"Processing file {file_id}: Getting file info")
            await task_manager.update_progress(task_id, 10)

            storage = get_storage()
            chroma_client = get_chroma_client()
            file_service = FileService(
                db=db, storage=storage, chroma_client=chroma_client
            )

            file_record = await file_service.get_file_metadata(file_id)
            if not file_record:
                raise FileProcessingError(f"File not found: {file_id}")

            steps.append({"step": "get_file", "status": "success"})

            # Step 2: 下载文件内容 (20%)
            logger.info(f"Processing file {file_id}: Downloading content")
            await task_manager.update_progress(task_id, 20)

            file_content = await storage.download_file(file_record.storage_path)
            steps.append({"step": "download", "status": "success"})

            # Step 3: 解析文档 (40%)
            logger.info(f"Processing file {file_id}: Parsing document")
            await task_manager.update_progress(task_id, 40)

            parser = DocumentParser()
            parse_result = await asyncio.to_thread(
                parser.parse_bytes,
                content=file_content,
                file_type=file_record.file_type,
                filename=file_record.filename,
            )

            parse_source = None
            try:
                parse_source = (parse_result.metadata or {}).get("source")
            except Exception:
                parse_source = None
            logger.info(
                f"Processing file {file_id}: Parsed source={parse_source} "
                f"pages={parse_result.page_count} chars={len(parse_result.content or '')}"
            )

            steps.append(
                {
                    "step": "parse",
                    "status": "success",
                    "page_count": parse_result.page_count,
                }
            )

            # Step 4: 文本切分 (50%)
            logger.info(f"Processing file {file_id}: Chunking text")
            await task_manager.update_progress(task_id, 50)

            splitter = TextSplitter.from_file_type(file_record.file_type)
            text_chunks = await asyncio.to_thread(
                splitter.split_text_with_metadata, parse_result.content
            )
            embed_chunks = [
                tc for tc in text_chunks if should_embed_chunk(tc.content)
            ]
            result["chunks_count"] = len(embed_chunks)

            steps.append(
                {
                    "step": "chunk",
                    "status": "success",
                    "chunks_count": len(embed_chunks),
                    "total_chunks": len(text_chunks),
                }
            )

            # Step 4b: 动态论文目录
            catalog_meta = None
            try:
                catalog_meta = await get_paper_catalog_service().upsert_from_file(
                    file_id=file_id,
                    database_id=file_record.database_id,
                    filename=file_record.filename or "",
                    content=parse_result.content,
                )
                await get_paper_catalog_service().load_merged_registry(
                    file_record.database_id
                )
                steps.append({"step": "paper_catalog", "status": "success"})
            except Exception as e:
                logger.warning(f"Paper catalog upsert failed: {e}", exc_info=True)
                steps.append(
                    {"step": "paper_catalog", "status": "warning", "error": str(e)}
                )

            # Step 5: 向量化并存储 (70%)
            if not skip_embedding and embed_chunks:
                logger.info(f"Processing file {file_id}: Embedding and storing vectors")
                await task_manager.update_progress(task_id, 60)

                embedding_service = get_embedding_service()
                vector_store = get_vector_store_service()

                indexed_chunks = [
                    (tc.metadata.chunk_index, tc.content, tc.metadata)
                    for tc in embed_chunks
                ]

                if indexed_chunks:
                    paper_meta = catalog_meta or resolve_paper_from_filename(
                        file_record.filename or ""
                    )
                    paper_key = paper_meta.paper_key if paper_meta else None
                    paper_title = paper_meta.canonical_name if paper_meta else None
                    vectors_count = await _embed_and_store_indexed_chunks(
                        indexed_chunks=indexed_chunks,
                        file_id=file_id,
                        file_record=file_record,
                        embedding_service=embedding_service,
                        vector_store=vector_store,
                        paper_key=paper_key,
                        paper_title=paper_title,
                    )
                    await task_manager.update_progress(task_id, 70)
                    result["vectors_count"] = vectors_count

                    steps.append(
                        {
                            "step": "embed",
                            "status": "success",
                            "vectors_count": vectors_count,
                        }
                    )
                else:
                    steps.append({"step": "embed", "status": "skipped"})
            else:
                steps.append({"step": "embed", "status": "skipped"})

            # 5b: 图片向量（CLIP）入库（独立集合）
            try:
                if file_record.file_type.lower() in (
                    "png",
                    "jpg",
                    "jpeg",
                    "bmp",
                    "tiff",
                ):
                    logger.info(f"Processing file {file_id}: Image embedding (CLIP)")
                    img_embed_service = get_image_embedding_service()
                    if img_embed_service.available:
                        image_path = (
                            storage._get_full_path(file_record.storage_path)
                            if hasattr(storage, "_get_full_path")
                            else None
                        )
                        if image_path:
                            img_vec = await asyncio.to_thread(img_embed_service.embed_image, str(image_path))
                            # 使用独立集合存储图片向量
                            image_vector_store = VectorStoreService(
                                collection_name="image_vectors"
                            )
                            from uuid import uuid4

                            meta = VectorMetadata(
                                chunk_id=str(uuid4()),
                                file_id=file_id,
                                database_id=file_record.database_id,
                                chunk_index=0,
                                file_type=file_record.file_type,
                                page_number=None,
                                heading_level=None,
                            )
                            await image_vector_store.add_vectors(
                                embeddings=[img_vec],
                                documents=[f"[IMAGE] {file_record.filename}"],
                                metadatas=[meta],
                            )
                            steps.append({"step": "image_embed", "status": "success"})
                    else:
                        steps.append({"step": "image_embed", "status": "skipped"})
            except ImageEmbeddingNotAvailable:
                steps.append({"step": "image_embed", "status": "skipped"})
            except Exception as e:
                logger.warning(f"Image embedding failed: {e}", exc_info=True)
                steps.append(
                    {"step": "image_embed", "status": "warning", "error": str(e)}
                )

            # Step 6: 知识图谱抽取 (90%)
            if not skip_knowledge and parse_result.content:
                logger.info(f"Processing file {file_id}: Extracting knowledge")
                await task_manager.update_progress(task_id, 80)

                try:
                    knowledge_service = get_knowledge_service()
                    await knowledge_service.delete_by_file_id(file_id)
                    kg_stats = await _extract_document_knowledge_graph(
                        knowledge_service=knowledge_service,
                        content=parse_result.content,
                        file_id=file_id,
                        filename=file_record.filename or "",
                        catalog_meta=catalog_meta,
                    )
                    result["entities_count"] = kg_stats.get("entities_stored", 0)
                    result["relations_count"] = kg_stats.get("relations_stored", 0)

                    logger.info(
                        f"Knowledge extraction completed: {result['entities_count']} entities, {result['relations_count']} relations"
                    )

                    steps.append(
                        {
                            "step": "knowledge",
                            "status": "success",
                            "entities_count": result["entities_count"],
                            "relations_count": result["relations_count"],
                        }
                    )
                except Exception as e:
                    logger.warning(f"Knowledge extraction failed: {e}", exc_info=True)
                    steps.append(
                        {"step": "knowledge", "status": "warning", "error": str(e)}
                    )
            else:
                steps.append({"step": "knowledge", "status": "skipped"})

            # Step 7: 更新文件状态 (100%)
            logger.info(f"Processing file {file_id}: Updating status")
            await task_manager.update_progress(task_id, 95)

            final_status = (
                "indexed"
                if skip_knowledge and not skip_embedding
                else "completed"
            )
            await file_service.update_file_status(file_id, final_status)

            steps.append({"step": "update_status", "status": "success"})
            result["status"] = final_status

            try:
                await get_paper_catalog_service().load_merged_registry(
                    file_record.database_id
                )
            except Exception as e:
                logger.warning(f"Paper catalog registry merge failed: {e}")

            # 完成任务
            await task_manager.complete_task(task_id)
            await task_manager.update_progress(task_id, 100)

            logger.info(f"File {file_id} processed successfully")
            return result

        except ParseError as e:
            error_msg = f"Parse error: {str(e)}"
            logger.error(f"Processing file {file_id} failed: {error_msg}")

            # 更新文件状态为失败
            try:
                await file_service.update_file_status(file_id, "failed", error_msg)
            except Exception:
                pass

            # 标记任务失败
            await task_manager.fail_task(task_id, error_msg)

            result["status"] = "failed"
            result["error"] = error_msg
            return result

        except Exception as e:
            error_msg = f"Processing error: {str(e)}"
            logger.error(f"Processing file {file_id} failed: {error_msg}")

            # 更新文件状态为失败
            try:
                storage = get_storage()
                chroma_client = get_chroma_client()
                file_service = FileService(
                    db=db, storage=storage, chroma_client=chroma_client
                )
                await file_service.update_file_status(file_id, "failed", error_msg)
            except Exception:
                pass

            # 标记任务失败
            await task_manager.fail_task(task_id, error_msg)

            result["status"] = "failed"
            result["error"] = error_msg
            return result


def schedule_file_processing(file_id: str) -> str:
    """
    调度文件处理任务（用于 FastAPI BackgroundTasks）

    这是一个同步包装函数，用于在 FastAPI BackgroundTasks 中调度异步任务

    Args:
        file_id: 文件ID

    Returns:
        任务ID
    """
    task_manager = get_memory_task_manager()

    # 同步创建任务记录
    import asyncio

    async def create_task():
        task_info = await task_manager.create_task(
            task_type=TaskType.FILE_PROCESS.value, file_id=file_id
        )
        return task_info.task_id

    # 在新的事件循环中运行
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # 如果已有事件循环在运行，创建一个新任务
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, create_task())
                task_id = future.result()
        else:
            task_id = loop.run_until_complete(create_task())
    except RuntimeError:
        task_id = asyncio.run(create_task())

    return task_id


async def run_file_processing_background(file_id: str, task_id: str):
    """
    在后台运行文件处理（用于 FastAPI BackgroundTasks）

    Args:
        file_id: 文件ID
        task_id: 任务ID
    """
    try:
        await process_file_async(file_id, task_id)
    except Exception as e:
        logger.error(f"Background file processing failed: {e}")
        # 确保任务状态被更新
        task_manager = get_memory_task_manager()
        try:
            await task_manager.fail_task(task_id, str(e))
        except Exception:
            pass


import threading

_file_process_semaphore: Optional[threading.Semaphore] = None
_semaphore_lock = threading.Lock()


def _get_file_process_semaphore() -> threading.Semaphore:
    global _file_process_semaphore
    with _semaphore_lock:
        if _file_process_semaphore is None:
            concurrency = max(1, settings.FILE_PROCESS_CONCURRENCY)
            _file_process_semaphore = threading.Semaphore(concurrency)
        return _file_process_semaphore


def process_file_sync(
    file_id: str,
    task_id: Optional[str] = None,
    skip_embedding: bool = False,
    skip_knowledge: bool = False,
):
    import asyncio

    with _get_file_process_semaphore():
        return asyncio.run(
            process_file_async(
                file_id=file_id,
                task_id=task_id,
                skip_embedding=skip_embedding,
                skip_knowledge=skip_knowledge,
            )
        )


async def process_audio_task(
    file_id: str, task_id: Optional[str] = None, max_retries: int = 3
) -> Dict[str, Any]:
    """
    Process audio file in background task

    Processing steps:
    1. Download audio from storage using file_service
    2. Call AudioProcessor to transcribe and extract features
    3. Store temporal segments in database
    4. Generate embeddings for each segment
    5. Store embeddings in ChromaDB with temporal metadata
    6. Update file status to 'completed' or 'failed'
    7. Handle errors with retry logic (max 3 attempts)

    Args:
        file_id: File ID to process
        task_id: Optional task ID for progress tracking
        max_retries: Maximum number of retry attempts (default: 3)

    Returns:
        Processing result dictionary

    Requirements: 1.3, 1.4, 1.5, 9.1, 9.2, 9.3
    """
    task_manager = get_memory_task_manager()
    result: Dict[str, Any] = {
        "file_id": file_id,
        "task_id": task_id,
        "status": "processing",
        "segments_created": 0,
        "chunks_created": 0,
        "embeddings_stored": 0,
        "retries": 0,
    }

    # Create task if not provided
    if not task_id:
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=file_id
        )
        task_id = task_info.task_id
        result["task_id"] = task_id

    # Start task
    await task_manager.start_task(task_id)

    retry_count = 0
    last_error = None

    while retry_count < max_retries:
        try:
            async with AsyncSessionLocal() as db:
                # Step 1: Get file info and download (10%)
                logger.info(f"Processing audio {file_id}: Getting file info")
                await task_manager.update_stage(task_id, "downloading", 10)

                storage = get_storage()
                chroma_client = get_chroma_client()
                file_service = FileService(
                    db=db, storage=storage, chroma_client=chroma_client
                )

                file_record = await file_service.get_file_metadata(file_id)
                if not file_record:
                    raise FileProcessingError(f"File not found: {file_id}")

                if file_record.modality != "audio":
                    raise FileProcessingError(
                        f"File is not audio: {file_record.modality}"
                    )

                # Step 2: Download audio from storage (20%)
                logger.info(f"Processing audio {file_id}: Downloading from storage")
                await task_manager.update_stage(task_id, "downloading", 20)

                audio_path = file_record.storage_path

                # Step 3: Process audio with AudioProcessor (40%)
                logger.info(
                    f"Processing audio {file_id}: Transcribing and extracting features"
                )
                await task_manager.update_stage(task_id, "transcription", 40)

                # Import audio processor dependencies
                from services.audio.asr_client import get_asr_client
                from services.audio.audio_processor import AudioProcessor
                from services.embedding.embedding_service import get_embedding_service

                asr_client = get_asr_client()
                embedding_service = get_embedding_service()

                audio_processor = AudioProcessor(
                    asr_client=asr_client,
                    embedding_service=embedding_service,
                    storage=storage,
                )

                # Process audio (this creates temporal segments and chunks)
                audio_result = await audio_processor.process_audio(
                    file_id=file_id, audio_path=audio_path, db=db
                )

                result["segments_created"] = audio_result.segments_created
                result["chunks_created"] = audio_result.chunks_created

                logger.info(
                    f"Audio processing completed: {audio_result.segments_created} segments, "
                    f"{audio_result.chunks_created} chunks"
                )

                # Step 4: Generate embeddings for each chunk (70%)
                logger.info(f"Processing audio {file_id}: Generating embeddings")
                await task_manager.update_stage(task_id, "embedding", 60)

                # Get all chunks for this file
                from sqlalchemy import select

                from models.schemas import Chunk

                stmt = select(Chunk).where(
                    Chunk.file_id == file_id, Chunk.modality == "audio"
                )
                chunks_result = await db.execute(stmt)
                chunks = chunks_result.scalars().all()

                if chunks:
                    indexed_chunks = [
                        c for c in chunks if c.content and c.content.strip()
                    ]
                    if indexed_chunks:
                        documents = [chunk.content for chunk in indexed_chunks]
                        embeddings = await asyncio.to_thread(embedding_service.embed_batch, documents)

                        await task_manager.update_stage(task_id, "embedding", 70)

                        # Step 5: Store embeddings in ChromaDB with temporal metadata (90%)
                        logger.info(
                            f"Processing audio {file_id}: Storing embeddings in vector store"
                        )
                        await task_manager.update_stage(task_id, "storing", 80)

                        vector_store = get_vector_store_service()
                        try:
                            await vector_store.delete_by_file_id(file_id)
                        except Exception:
                            pass
                        metadatas = []

                        for chunk in indexed_chunks:
                            metadata = VectorMetadata(
                                chunk_id=chunk.chunk_id,
                                file_id=file_id,
                                database_id=file_record.database_id,
                                chunk_index=chunk.chunk_index,
                                file_type=file_record.file_type,
                                modality="audio",
                                start_time=chunk.start_time,
                                end_time=chunk.end_time,
                                speaker_id=None,
                            )

                            # Get speaker_id from temporal segment if available
                            if chunk.segment_id:
                                from models.schemas import TemporalSegment

                                segment_stmt = select(TemporalSegment).where(
                                    TemporalSegment.segment_id == chunk.segment_id
                                )
                                segment_result = await db.execute(segment_stmt)
                                segment = segment_result.scalar_one_or_none()
                                if segment and segment.speaker_id:
                                    metadata.speaker_id = segment.speaker_id

                            metadatas.append(metadata)

                        vector_ids = await vector_store.add_vectors(
                            embeddings=embeddings,
                            documents=documents,
                            metadatas=metadatas,
                        )

                        result["embeddings_stored"] = len(vector_ids)
                        logger.info(
                            f"Stored {len(vector_ids)} embeddings in vector store"
                        )

                        await task_manager.update_stage(task_id, "storing", 90)

                kg_text = "\n".join(
                    [
                        s.text
                        for s in (audio_result.transcription.segments or [])
                        if s.text and s.text.strip()
                    ]
                ).strip()
                if kg_text:
                    await task_manager.update_stage(task_id, "knowledge", 92)
                    try:
                        knowledge_service = get_knowledge_service()
                        await knowledge_service.delete_by_file_id(file_id)
                        kg_result = await knowledge_service.extract_and_store(
                            text=_build_kg_extraction_text(kg_text),
                            file_id=file_id,
                        )
                        result["entities_stored"] = kg_result.get("entities_stored", 0)
                        result["relations_stored"] = kg_result.get(
                            "relations_stored", 0
                        )
                    except Exception as e:
                        logger.warning(
                            f"Knowledge extraction failed for audio {file_id}: {e}",
                            exc_info=True,
                        )

                # Step 6: Update file status to completed (100%)
                logger.info(f"Processing audio {file_id}: Updating status to completed")
                await task_manager.update_stage(task_id, "completed", 95)
                await file_service.update_file_status(file_id, "completed")

                result["status"] = "completed"
                await task_manager.complete_task(task_id)
                await task_manager.update_progress(task_id, 100)

                logger.info(f"Audio file {file_id} processed successfully")
                return result

        except Exception as e:
            retry_count += 1
            result["retries"] = retry_count
            last_error = str(e)

            logger.warning(
                f"Audio processing attempt {retry_count}/{max_retries} failed for {file_id}: {e}"
            )

            if retry_count < max_retries:
                # Wait before retrying (exponential backoff)
                wait_time = 2**retry_count
                logger.info(f"Retrying in {wait_time} seconds...")
                await asyncio.sleep(wait_time)
            else:
                # Max retries reached, mark as failed
                logger.error(
                    f"Audio processing failed after {max_retries} attempts: {e}"
                )

                error_msg = (
                    f"Processing failed after {max_retries} attempts: {last_error}"
                )

                # Update file status to failed
                try:
                    async with AsyncSessionLocal() as db:
                        storage = get_storage()
                        chroma_client = get_chroma_client()
                        file_service = FileService(
                            db=db, storage=storage, chroma_client=chroma_client
                        )
                        await file_service.update_file_status(
                            file_id, "failed", error_msg
                        )
                except Exception:
                    pass

                # Mark task as failed
                await task_manager.fail_task(task_id, error_msg)

                result["status"] = "failed"
                result["error"] = error_msg
                return result

    # Should not reach here
    return result


async def process_video_task(
    file_id: str,
    task_id: Optional[str] = None,
    max_retries: int = 3,
    frame_interval: Optional[float] = None,
    process_visual: bool = False,
) -> Dict[str, Any]:
    """
    Process video file in background task

    Processing steps:
    1. Download video from storage using file_service
    2. Call VideoProcessor to extract audio
    3. Process audio track with AudioProcessor
    4. Generate embeddings
    5. Store embeddings in ChromaDB with temporal alignment
    6. Update file status to 'completed' or 'failed'
    7. Handle errors with retry logic (max 3 attempts)

    Args:
        file_id: File ID to process
        task_id: Optional task ID for progress tracking
        max_retries: Maximum number of retry attempts (default: 3)
        frame_interval: Optional frame extraction interval (uses settings default if None)

    Returns:
        Processing result dictionary

    Requirements: 2.3, 2.4, 2.5, 2.6, 9.1, 9.2, 9.3
    """
    task_manager = get_memory_task_manager()
    result: Dict[str, Any] = {
        "file_id": file_id,
        "task_id": task_id,
        "status": "processing",
        "frames_extracted": 0,
        "visual_segments_created": 0,
        "audio_segments_created": 0,
        "chunks_created": 0,
        "embeddings_stored": 0,
        "retries": 0,
    }

    # Create task if not provided
    if not task_id:
        task_info = await task_manager.create_task(
            task_type=TaskType.VIDEO_PROCESS.value, file_id=file_id
        )
        task_id = task_info.task_id
        result["task_id"] = task_id

    # Start task
    await task_manager.start_task(task_id)

    retry_count = 0
    last_error = None

    while retry_count < max_retries:
        try:
            async with AsyncSessionLocal() as db:
                # Step 1: Get file info and download (10%)
                logger.info(f"Processing video {file_id}: Getting file info")
                await task_manager.update_stage(task_id, "downloading", 10)

                storage = get_storage()
                chroma_client = get_chroma_client()
                file_service = FileService(
                    db=db, storage=storage, chroma_client=chroma_client
                )

                file_record = await file_service.get_file_metadata(file_id)
                if not file_record:
                    raise FileProcessingError(f"File not found: {file_id}")

                if file_record.modality != "video":
                    raise FileProcessingError(
                        f"File is not video: {file_record.modality}"
                    )

                # Step 2: Download video from storage (15%)
                logger.info(f"Processing video {file_id}: Downloading from storage")
                await task_manager.update_stage(task_id, "downloading", 15)

                video_path = file_record.storage_path

                # Step 3: Process video with VideoProcessor (50%)
                logger.info(f"Processing video {file_id}: Extracting audio")
                await task_manager.update_stage(task_id, "audio_extraction", 20)

                # Import video processor dependencies
                from services.audio.asr_client import get_asr_client
                from services.audio.audio_processor import AudioProcessor
                from services.embedding.embedding_service import get_embedding_service
                from services.video.video_processor import VideoProcessor

                asr_client = get_asr_client()
                embedding_service = get_embedding_service()

                audio_processor = AudioProcessor(
                    asr_client=asr_client,
                    embedding_service=embedding_service,
                    storage=storage,
                )

                video_processor = VideoProcessor(
                    vision_client=None,
                    audio_processor=audio_processor,
                    storage=storage,
                )

                # Process video (extract audio and create temporal segments/chunks via audio pipeline)
                process_timeout = max(
                    180,
                    min(
                        1200,
                        int((file_record.duration or 0) * 2)
                        if file_record.duration
                        else 600,
                    ),
                )
                video_result = await asyncio.wait_for(
                    video_processor.process_video(
                        file_id=file_id,
                        video_path=video_path,
                        db=db,
                        frame_interval=frame_interval,
                        process_visual=False,
                    ),
                    timeout=process_timeout,
                )

                result["frames_extracted"] = video_result.frames_extracted
                result["visual_segments_created"] = video_result.visual_segments_created
                result["audio_segments_created"] = video_result.audio_segments_created
                result["chunks_created"] = video_result.chunks_created

                logger.info(
                    f"Video processing completed: {video_result.frames_extracted} frames, "
                    f"{video_result.visual_segments_created} visual segments, "
                    f"{video_result.audio_segments_created} audio segments"
                )

                await task_manager.update_stage(task_id, "embedding", 60)

                # Step 4: Generate unified multimodal embeddings (80%)
                logger.info(
                    f"Processing video {file_id}: Generating multimodal embeddings"
                )
                await task_manager.update_stage(task_id, "embedding", 65)

                # Get all chunks for this file
                from sqlalchemy import select

                from models.schemas import Chunk

                stmt = select(Chunk).where(Chunk.file_id == file_id)
                chunks_result = await db.execute(stmt)
                chunks = chunks_result.scalars().all()

                if chunks:
                    from models.schemas import TemporalSegment

                    segment_ids = {c.segment_id for c in chunks if c.segment_id}
                    segment_map = {}
                    if segment_ids:
                        segment_stmt = select(TemporalSegment).where(
                            TemporalSegment.segment_id.in_(list(segment_ids))
                        )
                        segment_result = await db.execute(segment_stmt)
                        segment_map = {
                            s.segment_id: s for s in segment_result.scalars().all()
                        }

                    indexed_chunks = [
                        c for c in chunks if c.content and c.content.strip()
                    ]
                    documents = [c.content for c in indexed_chunks]
                    embeddings = await asyncio.to_thread(embedding_service.embed_batch, documents)

                    metadatas = []
                    for chunk in indexed_chunks:
                        metadata = VectorMetadata(
                            chunk_id=chunk.chunk_id,
                            file_id=file_id,
                            database_id=file_record.database_id,
                            chunk_index=chunk.chunk_index,
                            file_type=file_record.file_type,
                            modality=chunk.modality,
                            start_time=chunk.start_time,
                            end_time=chunk.end_time,
                        )

                        if chunk.segment_id:
                            segment = segment_map.get(chunk.segment_id)
                            if segment:
                                if segment.speaker_id:
                                    metadata.speaker_id = segment.speaker_id
                                if segment.frame_index is not None:
                                    metadata.frame_index = segment.frame_index

                        metadatas.append(metadata)

                    await task_manager.update_stage(task_id, "embedding", 75)

                    # Step 5: Store embeddings in ChromaDB with temporal alignment (90%)
                    logger.info(
                        f"Processing video {file_id}: Storing embeddings in vector store"
                    )
                    await task_manager.update_stage(task_id, "storing", 80)

                    vector_store = get_vector_store_service()
                    try:
                        await vector_store.delete_by_file_id(file_id)
                    except Exception:
                        pass
                    vector_ids = await vector_store.add_vectors(
                        embeddings=embeddings, documents=documents, metadatas=metadatas
                    )

                    result["embeddings_stored"] = len(vector_ids)
                    logger.info(f"Stored {len(vector_ids)} embeddings in vector store")

                    await task_manager.update_stage(task_id, "storing", 90)

                    kg_text = "\n".join(documents).strip()
                    if kg_text:
                        await task_manager.update_stage(task_id, "knowledge", 92)
                        try:
                            knowledge_service = get_knowledge_service()
                            await knowledge_service.delete_by_file_id(file_id)
                            kg_result = await knowledge_service.extract_and_store(
                                text=_build_kg_extraction_text(kg_text),
                                file_id=file_id,
                            )
                            result["entities_stored"] = kg_result.get(
                                "entities_stored", 0
                            )
                            result["relations_stored"] = kg_result.get(
                                "relations_stored", 0
                            )
                        except Exception as e:
                            logger.warning(
                                f"Knowledge extraction failed for video {file_id}: {e}",
                                exc_info=True,
                            )

                # Step 6: Update file status to completed (100%)
                logger.info(f"Processing video {file_id}: Updating status to completed")
                await task_manager.update_stage(task_id, "completed", 95)
                await file_service.update_file_status(file_id, "completed")

                result["status"] = "completed"
                await task_manager.complete_task(task_id)
                await task_manager.update_progress(task_id, 100)

                logger.info(f"Video file {file_id} processed successfully")
                return result

        except Exception as e:
            retry_count += 1
            result["retries"] = retry_count
            last_error = str(e)

            logger.warning(
                f"Video processing attempt {retry_count}/{max_retries} failed for {file_id}: {e}"
            )

            if retry_count < max_retries:
                # Wait before retrying (exponential backoff)
                wait_time = 2**retry_count
                logger.info(f"Retrying in {wait_time} seconds...")
                await asyncio.sleep(wait_time)
            else:
                # Max retries reached, mark as failed
                logger.error(
                    f"Video processing failed after {max_retries} attempts: {e}"
                )

                error_msg = (
                    f"Processing failed after {max_retries} attempts: {last_error}"
                )

                # Update file status to failed
                try:
                    async with AsyncSessionLocal() as db:
                        storage = get_storage()
                        chroma_client = get_chroma_client()
                        file_service = FileService(
                            db=db, storage=storage, chroma_client=chroma_client
                        )
                        await file_service.update_file_status(
                            file_id, "failed", error_msg
                        )
                except Exception:
                    pass

                # Mark task as failed
                await task_manager.fail_task(task_id, error_msg)

                result["status"] = "failed"
                result["error"] = error_msg
                return result

    # Should not reach here
    return result


async def cache_stats_logging_task(interval_seconds: int = 300):
    """
    定期输出缓存统计信息的后台任务
    
    Args:
        interval_seconds: 输出间隔（秒），默认5分钟
    """
    logger.info(f"Starting cache stats logging task with interval {interval_seconds}s")
    
    while True:
        try:
            # 等待指定间隔
            await asyncio.sleep(interval_seconds)
            
            # 获取缓存统计信息
            from services.qa.qa_service import get_qa_service
            qa_service = get_qa_service()
            cache_stats = qa_service.get_cache_stats()
            
            # 更新Prometheus指标
            try:
                from services.monitoring import update_cache_metrics
                update_cache_metrics(cache_stats)
            except Exception as e:
                logger.warning(f"Failed to update Prometheus metrics: {e}")
            
            # 输出统计信息到日志
            if cache_stats.get("enabled"):
                logger.info(
                    f"[Cache Stats] "
                    f"Entries: {cache_stats.get('total_entries', 0)}, "
                    f"Hits: {cache_stats.get('total_hits', 0)}, "
                    f"Misses: {cache_stats.get('total_misses', 0)}, "
                    f"Hit Rate: {cache_stats.get('overall_hit_rate', 0.0):.2f}%, "
                    f"Local Hits: {cache_stats.get('local_hits', 0)}, "
                    f"Local Misses: {cache_stats.get('local_misses', 0)}, "
                    f"Local Hit Rate: {cache_stats.get('local_hit_rate', 0.0):.2f}%, "
                    f"Hot Questions: {len(cache_stats.get('hot_questions', []))}"
                )
                
                # 输出热点问题（如果有）
                hot_questions = cache_stats.get('hot_questions', [])
                if hot_questions:
                    logger.info(f"[Hot Questions] Top {len(hot_questions)}:")
                    for i, q in enumerate(hot_questions[:5], 1):
                        question_preview = q.get('question', '')[:50]
                        hit_count = q.get('hit_count', 0)
                        logger.info(f"  {i}. '{question_preview}...' (hits: {hit_count})")
            else:
                logger.info(f"[Cache Stats] Cache disabled or not available")
                
        except Exception as e:
            logger.error(f"Error in cache stats logging task: {e}", exc_info=True)
            # 继续运行，不中断任务
            await asyncio.sleep(60)  # 等待1分钟后重试


class FileProcessingBackgroundTask:
    """
    文件处理后台任务类

    用于与 FastAPI BackgroundTasks 集成
    """

    def __init__(self, file_id: str):
        """
        初始化后台任务

        Args:
            file_id: 文件ID
        """
        self.file_id = file_id
        self.task_id: Optional[str] = None

    async def create_task(self) -> str:
        """创建任务并返回任务ID"""
        task_manager = get_memory_task_manager()
        task_info = await task_manager.create_task(
            task_type=TaskType.FILE_PROCESS.value, file_id=self.file_id
        )
        self.task_id = task_info.task_id
        return self.task_id

    async def run(self):
        """运行文件处理"""
        if not self.task_id:
            await self.create_task()

        await process_file_async(self.file_id, self.task_id)

    def __call__(self):
        """
        使任务可调用（用于 BackgroundTasks.add_task）
        """
        asyncio.run(self.run())
