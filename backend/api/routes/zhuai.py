from fastapi import APIRouter, BackgroundTasks, Depends
from typing import List

from api.exceptions import APIException
from api.models import (
    ZhuaiCrawlImportItem,
    ZhuaiCrawlImportRequest,
    ZhuaiCrawlImportResponse,
    ZhuaiStatusResponse,
)
from config.settings import settings
from models.database import get_db
from services.background_tasks import get_memory_task_manager, process_file_sync
from services.file_service import DuplicateFileError, FileService
from services.queue.task_queue import get_task_queue
from services.task_manager import TaskType
from services.zhuai_service import ZhuaiService, get_zhuai_service
from sqlalchemy.ext.asyncio import AsyncSession
from storage import get_storage
from storage.chroma_client import get_chroma_client

router = APIRouter()


def get_zhuai_service_dep() -> ZhuaiService:
    return get_zhuai_service()


async def get_file_service(db: AsyncSession = Depends(get_db)) -> FileService:
    storage = get_storage()
    chroma_client = get_chroma_client()
    return FileService(db=db, storage=storage, chroma_client=chroma_client)


@router.get(
    "/status",
    response_model=ZhuaiStatusResponse,
    summary="Zhuai 服务状态",
    description="检查 Zhuai 学术检索集成是否可用",
)
async def zhuai_status(
    zhuai_service: ZhuaiService = Depends(get_zhuai_service_dep),
):
    available = zhuai_service.is_available()
    enabled = settings.ZHUAI_ENABLED
    if not enabled:
        message = "Zhuai integration is disabled by configuration."
    elif available:
        message = "Zhuai integration is available."
    else:
        message = "Zhuai package is not available. Check ZHUAI_PROJECT_PATH or install dependency."

    return ZhuaiStatusResponse(
        enabled=enabled,
        available=available,
        default_sources=settings.ZHUAI_DEFAULT_SOURCES,
        max_results=settings.ZHUAI_MAX_RESULTS,
        message=message,
    )


@router.post(
    "/crawl/import",
    response_model=ZhuaiCrawlImportResponse,
    summary="Zhuai 论文爬取并入库",
    description="按关键词抓取论文 PDF，上传到资源库并触发后台解析入库",
)
async def zhuai_crawl_import(
    request: ZhuaiCrawlImportRequest,
    background_tasks: BackgroundTasks,
    zhuai_service: ZhuaiService = Depends(get_zhuai_service_dep),
    file_service: FileService = Depends(get_file_service),
):
    if not settings.ZHUAI_ENABLED:
        raise APIException(
            message="Zhuai integration is disabled.",
            status_code=503,
            error_code="zhuai_disabled",
        )

    if not zhuai_service.is_available():
        raise APIException(
            message="Zhuai integration is unavailable.",
            status_code=503,
            error_code="zhuai_unavailable",
            detail="Please verify ZHUAI_PROJECT_PATH and Zhuai dependencies.",
        )

    crawl_results = await zhuai_service.crawl_papers(
        query=request.keyword,
        max_results=request.max_results,
        sources=request.sources,
        filters=request.filters,
    )

    imported = 0
    skipped = 0
    failed = 0
    items: List[ZhuaiCrawlImportItem] = []
    task_queue = get_task_queue()
    task_manager = get_memory_task_manager()

    for result in crawl_results:
        title = str(result.get("title", ""))
        source = result.get("source")
        source_url = result.get("source_url")
        pdf_url = result.get("pdf_url")
        status = str(result.get("status", "failed"))

        if status != "downloaded":
            failed += 1
            items.append(
                ZhuaiCrawlImportItem(
                    title=title,
                    source=source,
                    source_url=source_url,
                    pdf_url=pdf_url,
                    status="failed",
                    message=str(result.get("message", "论文下载失败")),
                )
            )
            continue

        local_path = result.get("local_path")
        filename = str(result.get("filename", "paper.pdf"))
        if not local_path:
            failed += 1
            items.append(
                ZhuaiCrawlImportItem(
                    title=title,
                    source=source,
                    source_url=source_url,
                    pdf_url=pdf_url,
                    status="failed",
                    message="下载文件不存在",
                )
            )
            continue

        try:
            with open(local_path, "rb") as f:
                file_bytes = f.read()

            file_record = await file_service.upload_file(
                file_content=file_bytes,
                filename=filename,
                database_id=request.database_id,
                user_id=request.user_id,
            )

            task_info = await task_manager.create_task(
                task_type=TaskType.FILE_PROCESS.value,
                file_id=file_record.file_id,
                metadata={
                    "source": source,
                    "source_url": source_url,
                    "pdf_url": pdf_url,
                    "keyword": request.keyword,
                },
            )
            skip_knowledge = settings.BATCH_SKIP_KNOWLEDGE
            task_queue.enqueue_background(
                background_tasks,
                process_file_sync,
                file_record.file_id,
                task_info.task_id,
                False,
                skip_knowledge,
            )

            imported += 1
            items.append(
                ZhuaiCrawlImportItem(
                    title=title,
                    source=source,
                    source_url=source_url,
                    pdf_url=pdf_url,
                    status="imported",
                    file_id=file_record.file_id,
                    task_id=task_info.task_id,
                    message="已入库并触发后台解析",
                )
            )
        except DuplicateFileError as exc:
            skipped += 1
            items.append(
                ZhuaiCrawlImportItem(
                    title=title,
                    source=source,
                    source_url=source_url,
                    pdf_url=pdf_url,
                    status="skipped",
                    file_id=exc.existing_file_id,
                    message="文件已存在，已跳过",
                )
            )
        except Exception as exc:
            failed += 1
            items.append(
                ZhuaiCrawlImportItem(
                    title=title,
                    source=source,
                    source_url=source_url,
                    pdf_url=pdf_url,
                    status="failed",
                    message=str(exc),
                )
            )

    return ZhuaiCrawlImportResponse(
        keyword=request.keyword,
        requested=request.max_results,
        imported=imported,
        skipped=skipped,
        failed=failed,
        items=items,
    )
