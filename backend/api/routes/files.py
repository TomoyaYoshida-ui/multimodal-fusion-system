"""
文件管理 API 路由

实现文件上传、删除、查询接口

Requirements: 7.1, 2.1
"""

from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from api.exceptions import ConflictError, NotFoundError, ValidationError
from api.models import (
    FileDeleteResponse,
    FileListResponse,
    FileMetadataResponse,
    FileUploadResponse,
)
from config.settings import settings
from models.database import get_db
from services.background_tasks import get_memory_task_manager, process_file_sync
from services.file_service import (
    DuplicateFileError,
    FileService,
    UnsupportedFileTypeError,
)
from services.maintenance.orphan_vectors import cleanup_orphan_vectors
from services.queue.task_queue import get_task_queue
from services.task_manager import TaskType
from storage import get_storage
from storage.chroma_client import get_chroma_client

router = APIRouter()


async def get_file_service(db: AsyncSession = Depends(get_db)) -> FileService:
    """获取文件服务实例"""
    storage = get_storage()
    chroma_client = get_chroma_client()
    return FileService(db=db, storage=storage, chroma_client=chroma_client)


@router.post(
    "/upload",
    response_model=FileUploadResponse,
    summary="上传文件",
    description="上传文件到资源库，支持 PDF、图片、Word、Excel、Markdown 格式",
)
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="要上传的文件"),
    database_id: str = Form(..., description="知识库ID"),
    user_id: Optional[str] = Form(None, description="用户ID"),
    file_service: FileService = Depends(get_file_service),
):
    """
    上传文件到资源库

    - 计算文件哈希进行去重检查
    - 存储文件到 MinIO/本地存储
    - 创建元数据记录
    - 触发后台解析任务
    """
    # 验证文件
    if not file.filename:
        raise ValidationError("文件名不能为空")

    # 检查文件大小
    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE:
        raise ValidationError(
            f"文件大小超过限制（最大 {settings.MAX_FILE_SIZE // 1024 // 1024}MB）"
        )

    try:
        # 上传文件
        file_record = await file_service.upload_file(
            file_content=content,
            filename=file.filename,
            database_id=database_id,
            user_id=user_id,
        )

        # 创建后台任务
        task_manager = get_memory_task_manager()
        if file_record.modality == "audio":
            task_info = await task_manager.create_task(
                task_type=TaskType.AUDIO_PROCESS.value,
                file_id=file_record.file_id,
            )
        elif file_record.modality == "video":
            task_info = await task_manager.create_task(
                task_type=TaskType.VIDEO_PROCESS.value,
                file_id=file_record.file_id,
                metadata={"frame_interval": settings.VIDEO_FRAME_INTERVAL},
            )
        else:
            task_info = await task_manager.create_task(
                task_type=TaskType.FILE_PROCESS.value,
                file_id=file_record.file_id,
            )

        # 在后台处理文件（支持队列抽象）
        task_queue = get_task_queue()
        if file_record.modality == "audio":
            from services.background_tasks import process_audio_task

            task_queue.enqueue_background(
                background_tasks,
                process_audio_task,
                file_id=file_record.file_id,
                task_id=task_info.task_id,
            )
        elif file_record.modality == "video":
            from services.background_tasks import process_video_task

            task_queue.enqueue_background(
                background_tasks,
                process_video_task,
                file_id=file_record.file_id,
                task_id=task_info.task_id,
                frame_interval=settings.VIDEO_FRAME_INTERVAL,
            )
        else:
            skip_knowledge = settings.BATCH_SKIP_KNOWLEDGE
            task_queue.enqueue_background(
                background_tasks,
                process_file_sync,
                file_record.file_id,
                task_info.task_id,
                False,
                skip_knowledge,
            )

        return FileUploadResponse(
            file_id=file_record.file_id,
            filename=file_record.filename,
            status=file_record.status,
            task_id=task_info.task_id,
            message="文件上传成功，正在后台处理",
        )

    except DuplicateFileError as e:
        raise ConflictError(
            message="文件已存在", detail={"existing_file_id": e.existing_file_id}
        )
    except UnsupportedFileTypeError as e:
        raise ValidationError(
            message=f"不支持的文件类型: {e.file_type}",
            detail={"supported_types": settings.SUPPORTED_FILE_TYPES},
        )


@router.delete(
    "/{file_id}",
    response_model=FileDeleteResponse,
    summary="删除文件",
    description="删除文件及其关联数据（级联删除）",
)
async def delete_file(
    file_id: str, file_service: FileService = Depends(get_file_service)
):
    """
    删除文件及其关联数据

    级联删除：
    - MinIO/本地存储中的原始文件
    - MySQL 中的元数据记录
    - ChromaDB 中的向量数据
    """
    success = await file_service.delete_file(file_id)

    if not success:
        raise NotFoundError(f"文件不存在: {file_id}")

    return FileDeleteResponse(success=True, message="文件删除成功")


@router.get(
    "/{file_id}",
    response_model=FileMetadataResponse,
    summary="获取文件详情",
    description="获取文件的元数据信息",
)
async def get_file(file_id: str, file_service: FileService = Depends(get_file_service)):
    """获取文件元数据"""
    file_record = await file_service.get_file_metadata(file_id)

    if not file_record:
        raise NotFoundError(f"文件不存在: {file_id}")

    return FileMetadataResponse.model_validate(file_record)


@router.get(
    "",
    response_model=FileListResponse,
    summary="列出文件",
    description="列出知识库中的文件（分页）",
)
async def list_files(
    database_id: str = Query(..., description="知识库ID"),
    page: int = Query(1, ge=1, description="页码"),
    size: int = Query(20, ge=1, le=100, description="每页数量"),
    file_service: FileService = Depends(get_file_service),
):
    """列出知识库中的文件"""
    files, total = await file_service.list_files(
        database_id=database_id, page=page, size=size
    )

    return FileListResponse(
        items=[FileMetadataResponse.model_validate(f) for f in files],
        total=total,
        page=page,
        size=size,
    )


@router.get(
    "/{file_id}/preview",
    summary="获取文档预览文本",
    description="将文档解析为可读文本用于前端预览",
)
async def preview_file(
    file_id: str,
    file_service: FileService = Depends(get_file_service),
):
    import os
    import tempfile

    from services.parser.document_parser import DocumentParser, ParseError

    file_record = await file_service.get_file_metadata(file_id)
    if not file_record:
        raise NotFoundError(f"文件不存在: {file_id}")

    file_ext = os.path.splitext(file_record.filename)[1].lower().lstrip(".")
    preview_supported = {"pdf", "docx", "xlsx", "md", "txt", "csv"}
    if file_ext not in preview_supported:
        raise ValidationError(f"当前文件类型暂不支持预览: {file_ext}")

    storage = get_storage()
    file_content = await storage.download_file(file_record.storage_path)
    if not file_content:
        raise NotFoundError(f"文件内容不存在: {file_id}")

    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            suffix=f".{file_ext}", delete=False
        ) as temp_file:
            temp_file.write(file_content)
            temp_path = temp_file.name

        parser = DocumentParser()
        result = parser.parse(temp_path, file_ext)
        return {
            "file_id": file_id,
            "filename": file_record.filename,
            "file_type": file_ext,
            "content": result.content,
        }
    except ParseError as exc:
        raise ValidationError(f"文件预览失败: {str(exc)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@router.get(
    "/{file_id}/download",
    summary="下载/流式传输文件",
    description="下载文件或流式传输媒体文件（支持视频/音频播放）",
)
async def download_file(
    file_id: str,
    file_service: FileService = Depends(get_file_service),
):
    """
    下载或流式传输文件

    - 对于视频/音频文件,支持流式传输
    - 对于其他文件,直接下载
    """
    import os
    from fastapi.responses import StreamingResponse

    # 获取文件元数据
    file_record = await file_service.get_file_metadata(file_id)
    if not file_record:
        raise NotFoundError(f"文件不存在: {file_id}")

    # 路径验证：防止路径遍历攻击
    storage_path = file_record.storage_path
    
    # 解码 URL 编码的路径
    import urllib.parse
    decoded_path = urllib.parse.unquote(storage_path)
    
    # 规范化路径
    normalized_path = os.path.normpath(decoded_path)
    
    # 检查是否包含路径遍历
    if normalized_path.startswith('..') or normalized_path.startswith('/') or normalized_path.startswith('\\'):
        raise ValidationError("非法文件路径")
    
    # 验证路径是否在存储目录内
    storage = get_storage()
    if hasattr(storage, 'base_path'):
        full_path = os.path.normpath(os.path.join(str(storage.base_path), storage_path))
        storage_root = os.path.normpath(str(storage.base_path))
        if not full_path.startswith(storage_root + os.sep) and full_path != storage_root:
            raise ValidationError("非法文件路径")

    # 获取文件内容
    file_content = await storage.download_file(file_record.storage_path)

    if not file_content:
        raise NotFoundError(f"文件内容不存在: {file_id}")

    # 确定 MIME 类型
    mime_types = {
        "mp4": "video/mp4",
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "avi": "video/x-msvideo",
        "mov": "video/quicktime",
        "pdf": "application/pdf",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "doc": "application/msword",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "xls": "application/vnd.ms-excel",
        "txt": "text/plain",
        "csv": "text/csv"
    }

    file_ext = os.path.splitext(file_record.filename)[1].lower().lstrip(".")
    media_type = mime_types.get(file_ext, "application/octet-stream")
    
    # URL 编码文件名，避免中文等特殊字符导致 header 解析失败
    import urllib.parse
    encoded_filename = urllib.parse.quote(file_record.filename)
    
    # 返回流式响应，使用 inline 支持浏览器内预览
    return StreamingResponse(
        iter([file_content]),
        media_type=media_type,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Disposition": f'inline; filename="{encoded_filename}"; filename*=UTF-8\'\'{encoded_filename}'
        },
    )


@router.post(
    "/maintenance/cleanup-orphan-vectors",
    summary="清理孤儿向量",
    description="删除 Chroma 中 file_id 在 MySQL 已不存在的向量数据",
)
async def cleanup_orphan_vectors_endpoint():
    return await cleanup_orphan_vectors()


@router.post(
    "/{file_id}/reprocess",
    summary="重新处理文件",
    description="对已上传文件重新执行解析与向量化（适用于解析内容为空或处理失败）",
)
async def reprocess_file(
    file_id: str,
    background_tasks: BackgroundTasks,
    file_service: FileService = Depends(get_file_service),
):
    file_record = await file_service.get_file_metadata(file_id)
    if not file_record:
        raise NotFoundError(f"文件不存在: {file_id}")

    if file_record.status == "processing":
        raise ValidationError("文件正在处理中，请稍后再试")

    task_manager = get_memory_task_manager()
    task_queue = get_task_queue()

    if file_record.modality == "audio":
        from services.background_tasks import process_audio_task

        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value,
            file_id=file_id,
        )
        task_queue.enqueue_background(
            background_tasks,
            process_audio_task,
            file_id=file_id,
            task_id=task_info.task_id,
        )
    elif file_record.modality == "video":
        from services.background_tasks import process_video_task

        task_info = await task_manager.create_task(
            task_type=TaskType.VIDEO_PROCESS.value,
            file_id=file_id,
            metadata={"frame_interval": settings.VIDEO_FRAME_INTERVAL},
        )
        task_queue.enqueue_background(
            background_tasks,
            process_video_task,
            file_id=file_id,
            task_id=task_info.task_id,
            frame_interval=settings.VIDEO_FRAME_INTERVAL,
        )
    else:
        task_info = await task_manager.create_task(
            task_type=TaskType.FILE_PROCESS.value,
            file_id=file_id,
        )
        task_queue.enqueue_background(
            background_tasks,
            process_file_sync,
            file_id,
            task_info.task_id,
            False,
            False,
        )

    await file_service.update_file_status(file_id, "processing")

    return {
        "file_id": file_id,
        "filename": file_record.filename,
        "task_id": task_info.task_id,
        "message": "已提交重新处理任务",
    }
