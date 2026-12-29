"""
多模态媒体 API 路由

实现音频、视频上传、检索和播放接口

Requirements: 10.1, 10.2, 10.4, 10.5, 10.6
"""

import asyncio
import re
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.exceptions import NotFoundError, ValidationError
from api.models import (
    FileUploadResponse,
    VideoCrawlImportItem,
    VideoCrawlImportRequest,
    VideoCrawlImportResponse,
)
from config.settings import settings
from models.database import get_db
from models.schemas import File as FileModel
from models.schemas import TemporalSegment
from services.background_tasks import get_memory_task_manager, process_video_task
from services.file_service import (
    DuplicateFileError,
    FileService,
    UnsupportedFileTypeError,
)
from services.queue.task_queue import get_task_queue
from services.task_manager import TaskType
from services.video.video_crawler_service import get_video_crawler_service
from storage import get_storage
from storage.chroma_client import get_chroma_client

router = APIRouter()


def _sanitize_video_filename(title: str) -> str:
    filename = "".join(c if c not in '<>:"/\\|?*' else "_" for c in title)
    filename = filename.strip()[:120]
    return filename or "video"


def _normalize_title_for_dedupe(title: str) -> str:
    """
    标题去重标准化：
    - 小写化
    - 去掉常见括号标签
    - 去掉空白与标点，仅保留中英文和数字
    """
    text = (title or "").lower()
    text = re.sub(r"\[[^\]]*]|\([^)]*\)|【[^】]*】|（[^）]*）", " ", text)
    text = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", text)
    return text


def _title_signature(title: str) -> str:
    """
    生成标题签名：
    使用标准化后尾部片段，尽量抓住“第几集 + 小节名称”等核心信息，
    用于识别同视频不同前缀标题（如加了营销文案）。
    """
    normalized = _normalize_title_for_dedupe(title)
    if not normalized:
        return ""
    return normalized[-24:]


async def get_file_service(db: AsyncSession = Depends(get_db)) -> FileService:
    """获取文件服务实例"""
    storage = get_storage()
    chroma_client = get_chroma_client()
    return FileService(db=db, storage=storage, chroma_client=chroma_client)


@router.post(
    "/audio/upload",
    response_model=FileUploadResponse,
    summary="上传音频文件",
    description="上传音频文件到资源库，支持 MP3、WAV、M4A、FLAC、OGG、AAC 格式",
)
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="要上传的音频文件"),
    database_id: str = Form(..., description="知识库ID"),
    user_id: Optional[str] = Form(None, description="用户ID"),
    file_service: FileService = Depends(get_file_service),
    db: AsyncSession = Depends(get_db),
):
    """
    上传音频文件到资源库

    - 验证音频格式（MP3、WAV、M4A、FLAC、OGG、AAC）
    - 存储文件到 MinIO/本地存储
    - 创建元数据记录，设置 modality='audio'
    - 触发后台音频处理任务

    Requirements: 10.1, 1.1
    """
    # 验证文件
    if not file.filename:
        raise ValidationError("文件名不能为空")

    # 验证音频格式
    file_ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if file_ext not in settings.SUPPORTED_AUDIO_FORMATS:
        raise ValidationError(
            message=f"不支持的音频格式: {file_ext}",
            detail={
                "supported_formats": settings.SUPPORTED_AUDIO_FORMATS,
                "error_code": "UNSUPPORTED_AUDIO_FORMAT",
            },
        )

    # 检查文件大小
    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE:
        raise ValidationError(
            f"文件大小超过限制（最大 {settings.MAX_FILE_SIZE // 1024 // 1024}MB）"
        )

    try:
        # 上传文件（使用现有的 file_service）
        file_record = await file_service.upload_file(
            file_content=content,
            filename=file.filename,
            database_id=database_id,
            user_id=user_id,
        )

        # 更新 modality 为 'audio'
        file_record.modality = "audio"
        db.add(file_record)
        await db.commit()
        await db.refresh(file_record)

        # 创建后台任务
        task_manager = get_memory_task_manager()
        task_info = await task_manager.create_task(
            task_type=TaskType.AUDIO_PROCESS.value, file_id=file_record.file_id
        )

        # 启动后台音频处理任务
        from services.background_tasks import process_audio_task

        background_tasks.add_task(
            process_audio_task, file_id=file_record.file_id, task_id=task_info.task_id
        )

        return FileUploadResponse(
            file_id=file_record.file_id,
            filename=file_record.filename,
            status=file_record.status,
            task_id=task_info.task_id,
            message="音频文件上传成功，正在后台处理",
        )

    except UnsupportedFileTypeError as e:
        raise ValidationError(
            message=f"不支持的文件类型: {e.file_type}",
            detail={"supported_types": settings.SUPPORTED_AUDIO_FORMATS},
        )
    except Exception as e:
        raise ValidationError(
            message=f"音频上传失败: {str(e)}", detail={"error": str(e)}
        )


@router.post(
    "/video/upload",
    response_model=FileUploadResponse,
    summary="上传视频文件",
    description="上传视频文件到资源库，支持 MP4、AVI、MOV、MKV、WEBM、FLV 格式",
)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="要上传的视频文件"),
    database_id: str = Form(..., description="知识库ID"),
    frame_interval: Optional[float] = Form(
        None, description="帧提取间隔（秒），默认1.0秒"
    ),
    user_id: Optional[str] = Form(None, description="用户ID"),
    file_service: FileService = Depends(get_file_service),
    db: AsyncSession = Depends(get_db),
):
    """
    上传视频文件到资源库

    - 验证视频格式（MP4、AVI、MOV、MKV、WEBM、FLV）
    - 存储文件到 MinIO/本地存储
    - 创建元数据记录，设置 modality='video'
    - 触发后台视频处理任务

    Requirements: 10.2, 2.1
    """
    # 验证文件
    if not file.filename:
        raise ValidationError("文件名不能为空")

    # 验证视频格式
    file_ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if file_ext not in settings.SUPPORTED_VIDEO_FORMATS:
        raise ValidationError(
            message=f"不支持的视频格式: {file_ext}",
            detail={
                "supported_formats": settings.SUPPORTED_VIDEO_FORMATS,
                "error_code": "UNSUPPORTED_VIDEO_FORMAT",
            },
        )

    # 检查文件大小
    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE:
        raise ValidationError(
            f"文件大小超过限制（最大 {settings.MAX_FILE_SIZE // 1024 // 1024}MB）"
        )

    # 设置默认帧间隔
    if frame_interval is None:
        frame_interval = settings.VIDEO_FRAME_INTERVAL

    # 验证帧间隔范围
    if frame_interval <= 0 or frame_interval > 60:
        raise ValidationError(
            message="帧提取间隔必须在 0 到 60 秒之间",
            detail={"frame_interval": frame_interval},
        )

    try:
        # 上传文件（使用现有的 file_service）
        file_record = await file_service.upload_file(
            file_content=content,
            filename=file.filename,
            database_id=database_id,
            user_id=user_id,
        )

        # 更新 modality 为 'video'
        file_record.modality = "video"
        db.add(file_record)
        await db.commit()
        await db.refresh(file_record)

        # 创建后台任务
        task_manager = get_memory_task_manager()
        task_info = await task_manager.create_task(
            task_type=TaskType.VIDEO_PROCESS.value,
            file_id=file_record.file_id,
            metadata={"frame_interval": frame_interval},
        )

        # 启动后台视频处理任务
        from services.background_tasks import process_video_task

        background_tasks.add_task(
            process_video_task,
            file_id=file_record.file_id,
            task_id=task_info.task_id,
            frame_interval=frame_interval,
        )

        return FileUploadResponse(
            file_id=file_record.file_id,
            filename=file_record.filename,
            status=file_record.status,
            task_id=task_info.task_id,
            message="视频文件上传成功，正在后台处理",
        )

    except UnsupportedFileTypeError as e:
        raise ValidationError(
            message=f"不支持的文件类型: {e.file_type}",
            detail={"supported_types": settings.SUPPORTED_VIDEO_FORMATS},
        )
    except Exception as e:
        raise ValidationError(
            message=f"视频上传失败: {str(e)}", detail={"error": str(e)}
        )


@router.post(
    "/video/crawl/import",
    response_model=VideoCrawlImportResponse,
    summary="按关键词搜索视频并自动入库",
    description="无需手动提供链接。系统按关键词搜索视频，下载后自动入库并触发视频解析任务。",
)
async def crawl_and_import_video(
    request: VideoCrawlImportRequest,
    background_tasks: BackgroundTasks,
    file_service: FileService = Depends(get_file_service),
    db: AsyncSession = Depends(get_db),
):
    crawler = get_video_crawler_service()
    task_manager = get_memory_task_manager()
    task_queue = get_task_queue()
    target_import_count = request.max_results

    try:
        # 预取更大的候选池，避免因重复/失败导致导入数明显低于目标值
        candidate_pool_size = min(max(target_import_count * 3, target_import_count), 20)
        candidates = await asyncio.wait_for(
            crawler.search_videos(
                keyword=request.keyword,
                platform=request.platform,
                max_results=candidate_pool_size,
            ),
            timeout=12.0,
        )
    except Exception as e:
        raise ValidationError(message=f"视频搜索失败: {str(e)}")

    if not candidates:
        empty_items = [
            VideoCrawlImportItem(
                title="[系统提示] 未检索到可用候选",
                platform=request.platform,
                source_url="",
                status="failed",
                message="未检索到可抓取的 B 站视频。可能是 B 站接口限流/风控，建议稍后重试，或改用更具体关键词（如“Transformer p01”）。",
            )
        ]
        return VideoCrawlImportResponse(
            keyword=request.keyword,
            platform=request.platform,
            requested=target_import_count,
            imported=0,
            skipped=0,
            failed=len(empty_items),
            items=empty_items,
        )

    imported = 0
    skipped = 0
    failed = 0
    items: List[VideoCrawlImportItem] = []
    seen_signatures: set[str] = set()
    attempts = 0

    # 将当前知识库已有视频标题纳入去重签名，避免重复入库
    existing_video_rows = (
        await db.execute(
            select(FileModel.filename).where(
                FileModel.database_id == request.database_id,
                FileModel.modality == "video",
            )
        )
    ).all()
    for (filename,) in existing_video_rows:
        signature = _title_signature(str(filename or ""))
        if signature:
            seen_signatures.add(signature)

    for candidate in candidates:
        if attempts >= target_import_count:
            break
        if imported >= target_import_count:
            break

        signature = _title_signature(candidate.title)
        if signature and signature in seen_signatures:
            attempts += 1
            skipped += 1
            items.append(
                VideoCrawlImportItem(
                    title=candidate.title,
                    platform=candidate.platform,
                    source_url=candidate.url,
                    status="skipped",
                    message="疑似重复视频（标题签名命中）已跳过",
                )
            )
            continue

        try:
            attempts += 1
            filename, video_bytes = await crawler.download_video(candidate.url)
            if not filename.lower().endswith(".mp4"):
                filename = f"{_sanitize_video_filename(filename)}.mp4"

            file_record = await file_service.upload_file(
                file_content=video_bytes,
                filename=filename,
                database_id=request.database_id,
                user_id=request.user_id,
            )

            file_record.modality = "video"
            db.add(file_record)
            await db.commit()
            await db.refresh(file_record)

            task_info = await task_manager.create_task(
                task_type=TaskType.VIDEO_PROCESS.value,
                file_id=file_record.file_id,
                metadata={
                    "platform": candidate.platform,
                    "source_url": candidate.url,
                    "keyword": request.keyword,
                },
            )

            task_queue.enqueue_background(
                background_tasks,
                process_video_task,
                file_id=file_record.file_id,
                task_id=task_info.task_id,
                process_visual=False,
            )

            imported += 1
            if signature:
                seen_signatures.add(signature)
            items.append(
                VideoCrawlImportItem(
                    title=candidate.title,
                    platform=candidate.platform,
                    source_url=candidate.url,
                    status="imported",
                    file_id=file_record.file_id,
                    task_id=task_info.task_id,
                    message="已入库并触发视频处理",
                )
            )
        except DuplicateFileError as e:
            skipped += 1
            items.append(
                VideoCrawlImportItem(
                    title=candidate.title,
                    platform=candidate.platform,
                    source_url=candidate.url,
                    status="skipped",
                    file_id=e.existing_file_id,
                    message="文件已存在，已跳过",
                )
            )
        except Exception as e:
            failed += 1
            items.append(
                VideoCrawlImportItem(
                    title=candidate.title,
                    platform=candidate.platform,
                    source_url=candidate.url,
                    status="failed",
                    message=str(e),
                )
            )

    return VideoCrawlImportResponse(
        keyword=request.keyword,
        platform=request.platform,
        requested=target_import_count,
        imported=imported,
        skipped=skipped,
        failed=failed,
        items=items,
    )



@router.post(
    "/search/multimodal",
    summary="跨模态检索",
    description="跨模态语义检索，支持按模态类型过滤（text/audio/video）",
)
async def multimodal_search(
    query: str = Form(..., description="查询文本"),
    database_id: str = Form(..., description="知识库ID"),
    modalities: Optional[str] = Form(
        None, description="模态类型过滤，逗号分隔（text,audio,video）"
    ),
    top_k: int = Form(10, description="返回结果数量"),
    db: AsyncSession = Depends(get_db),
):
    """
    跨模态检索

    - 接受查询文本和可选的模态过滤
    - 返回所有模态的结果，包含时间戳信息
    - 包含模态类型、置信度分数和时间信息
    - 支持分页

    Requirements: 10.4, 5.1, 5.2, 5.3
    """
    from services.search.search_service import SearchFilter, get_search_service

    # 验证参数
    if not query or not query.strip():
        raise ValidationError("查询文本不能为空")

    if not database_id or not database_id.strip():
        raise ValidationError("知识库ID不能为空")

    if top_k < 1 or top_k > 100:
        raise ValidationError("top_k 必须在 1 到 100 之间")

    # 解析模态过滤
    modality_list = None
    if modalities:
        modality_list = [m.strip() for m in modalities.split(",") if m.strip()]
        # 验证模态类型
        valid_modalities = {"text", "audio", "video", "image"}
        invalid = [m for m in modality_list if m not in valid_modalities]
        if invalid:
            raise ValidationError(
                message=f"无效的模态类型: {', '.join(invalid)}",
                detail={"valid_modalities": list(valid_modalities)},
            )

    try:
        # 执行跨模态检索
        search_service = get_search_service()
        candidate_top_k = min(max(top_k * 5, top_k), 200)
        results = await search_service.multimodal_search_with_ranking(
            query=query,
            database_id=database_id,
            modalities=None,
            top_k=candidate_top_k,
            normalize_scores=False,
            apply_temporal_boost=False,
        )

        if modality_list:
            allowed_modalities = set(modality_list)
            results = [
                r for r in results if (r.modality or "text") in allowed_modalities
            ]

        results = results[:top_k]

        # 获取文件元数据
        file_ids = {r.file_id for r in results if r.file_id}
        file_map = {}
        if file_ids:
            rows = (
                await db.execute(
                    select(
                        FileModel.file_id, FileModel.filename, FileModel.file_type
                    ).where(FileModel.file_id.in_(file_ids))
                )
            ).all()
            file_map = {
                fid: {"filename": fn, "file_type": ft} for (fid, fn, ft) in rows
            }

        # 转换结果格式
        result_items = []
        for r in results:
            meta = file_map.get(r.file_id, {})
            filename = meta.get("filename", "")
            file_type = meta.get("file_type", "")

            item = {
                "chunk_id": r.chunk_id,
                "file_id": r.file_id,
                "content": r.content,
                "score": r.score,
                "modality": r.modality,
                "metadata": r.metadata.to_dict() if r.metadata else None,
                "file_metadata": {
                    "file_id": r.file_id,
                    "filename": filename,
                    "file_type": file_type,
                },
            }

            # 添加时间戳信息（音频/视频）
            if r.modality in ["audio", "video"]:
                if r.start_time is not None:
                    item["start_time"] = r.start_time
                if r.end_time is not None:
                    item["end_time"] = r.end_time

            # 添加说话人ID（音频）
            if r.modality == "audio" and r.speaker_id:
                item["speaker_id"] = r.speaker_id

            # 添加帧索引（视频）
            if r.modality == "video" and r.frame_index is not None:
                item["frame_index"] = r.frame_index

            result_items.append(item)

        return {"results": result_items, "total": len(result_items), "query": query}

    except Exception as e:
        raise ValidationError(
            message=f"跨模态检索失败: {str(e)}", detail={"error": str(e)}
        )


@router.get(
    "/segment",
    summary="获取时间段内容",
    description="获取音频或视频文件的特定时间段内容",
)
async def get_temporal_segment(
    file_id: str = Query(..., description="文件ID"),
    start_time: float = Query(..., description="开始时间（秒）"),
    end_time: float = Query(..., description="结束时间（秒）"),
    db: AsyncSession = Depends(get_db),
):
    """
    获取时间段内容

    - 接受文件ID、开始时间、结束时间参数
    - 返回段落URL和时间戳参数用于播放
    - 包含转录文本/描述
    - 视频返回缩略图

    Requirements: 10.5, 6.1, 6.2, 6.3
    """
    # 验证参数
    if start_time < 0:
        raise ValidationError("开始时间不能为负数")

    if end_time <= start_time:
        raise ValidationError("结束时间必须大于开始时间")

    try:
        # 获取文件信息
        file_stmt = select(FileModel).where(FileModel.file_id == file_id)
        file_result = await db.execute(file_stmt)
        file_record = file_result.scalar_one_or_none()

        if not file_record:
            raise NotFoundError(f"文件不存在: {file_id}")

        # 验证文件是音频或视频
        if file_record.modality not in ["audio", "video"]:
            raise ValidationError(
                message=f"文件类型不支持时间段检索: {file_record.modality}",
                detail={"modality": file_record.modality},
            )

        # 查询时间段内的所有片段
        # 将秒转换为毫秒（数据库存储格式）
        start_ms = int(start_time * 1000)
        end_ms = int(end_time * 1000)

        segment_stmt = (
            select(TemporalSegment)
            .where(
                TemporalSegment.file_id == file_id,
                TemporalSegment.start_time < end_ms,
                TemporalSegment.end_time > start_ms,
            )
            .order_by(TemporalSegment.start_time)
        )

        segment_result = await db.execute(segment_stmt)
        segments = segment_result.scalars().all()

        # 合并转录文本
        transcript_parts = []
        for seg in segments:
            if seg.content:
                transcript_parts.append(seg.content)

        transcript = " ".join(transcript_parts) if transcript_parts else ""

        # 构建播放URL（带时间戳参数）
        storage = get_storage()
        base_url = await storage.get_file_url(file_record.storage_path)
        segment_url = f"{base_url}#t={start_time},{end_time}"

        metadata: Dict[str, Any] = {}
        response = {
            "file_id": file_id,
            "modality": file_record.modality,
            "segment_url": segment_url,
            "transcript": transcript,
            "duration": end_time - start_time,
            "metadata": metadata,
        }

        # 添加说话人信息（音频）
        if file_record.modality == "audio" and segments:
            speaker_ids = list(
                set(seg.speaker_id for seg in segments if seg.speaker_id)
            )
            if speaker_ids:
                metadata["speaker_ids"] = speaker_ids

        # 添加帧索引（视频）
        if file_record.modality == "video" and segments:
            frame_indices = [
                seg.frame_index for seg in segments if seg.frame_index is not None
            ]
            if frame_indices:
                metadata["frame_indices"] = frame_indices
                # TODO: 生成缩略图（将在后续实现）
                # response["thumbnail_url"] = generate_thumbnail(file_id, frame_indices[0])

        return response

    except NotFoundError:
        raise
    except ValidationError:
        raise
    except Exception as e:
        raise ValidationError(
            message=f"获取时间段内容失败: {str(e)}", detail={"error": str(e)}
        )


@router.get(
    "/transcript/{file_id}",
    summary="获取完整转录",
    description="获取音频或视频文件的完整转录文本",
)
async def get_transcript(file_id: str, db: AsyncSession = Depends(get_db)):
    """
    获取完整转录

    - 返回完整转录文本，包含片段和时间戳
    - 音频包含说话人ID
    - 视频包含帧索引
    - 返回语言和总时长

    Requirements: 10.6
    """
    try:
        # 获取文件信息
        file_stmt = select(FileModel).where(FileModel.file_id == file_id)
        file_result = await db.execute(file_stmt)
        file_record = file_result.scalar_one_or_none()

        if not file_record:
            raise NotFoundError(f"文件不存在: {file_id}")

        # 验证文件是音频或视频
        if file_record.modality not in ["audio", "video"]:
            raise ValidationError(
                message=f"文件类型不支持转录检索: {file_record.modality}",
                detail={"modality": file_record.modality},
            )

        # 查询所有时间段
        segment_stmt = (
            select(TemporalSegment)
            .where(TemporalSegment.file_id == file_id)
            .order_by(TemporalSegment.start_time)
        )

        segment_result = await db.execute(segment_stmt)
        segments = segment_result.scalars().all()

        # 构建片段列表
        segment_list = []
        for seg in segments:
            segment_item = {
                "segment_id": seg.segment_id,
                "start_time": seg.start_time / 1000.0,  # 转换为秒
                "end_time": seg.end_time / 1000.0,  # 转换为秒
                "text": seg.content,
                "confidence": (
                    seg.confidence / 100.0 if seg.confidence is not None else None
                ),
            }

            # 添加说话人ID（音频）
            if file_record.modality == "audio" and seg.speaker_id:
                segment_item["speaker_id"] = seg.speaker_id

            # 添加帧索引（视频）
            if file_record.modality == "video" and seg.frame_index is not None:
                segment_item["frame_index"] = seg.frame_index

            segment_list.append(segment_item)

        # 计算总时长
        total_duration = file_record.duration if file_record.duration else 0.0
        if not total_duration and segments:
            # 如果文件没有时长信息，从片段计算
            total_duration = max(seg.end_time for seg in segments) / 1000.0

        # 构建响应
        response = {
            "file_id": file_id,
            "modality": file_record.modality,
            "segments": segment_list,
            "total_duration": total_duration,
            "language": "zh-CN",  # TODO: 从处理结果中获取实际语言
            "segment_count": len(segment_list),
        }

        return response

    except NotFoundError:
        raise
    except ValidationError:
        raise
    except Exception as e:
        raise ValidationError(
            message=f"获取转录失败: {str(e)}", detail={"error": str(e)}
        )
