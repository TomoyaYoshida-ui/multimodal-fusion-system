"""
任务状态查询 API 路由

实现任务状态查询接口

Requirements: 7.7
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.exceptions import NotFoundError
from api.models import TaskListResponse, TaskStatusResponse
from models.database import get_db
from models.schemas import File
from services.parser.task_manager import ParseTaskManager
from services.task_manager import TaskInfo, TaskManager, get_memory_task_manager

router = APIRouter()


async def get_parse_task_manager(
    db: AsyncSession = Depends(get_db),
) -> ParseTaskManager:
    """获取解析任务管理器实例（数据库存储）"""
    return ParseTaskManager(db=db)


async def get_task_manager_instance(db: AsyncSession = Depends(get_db)) -> TaskManager:
    """获取通用任务管理器实例"""
    return TaskManager(db=db)


@router.get(
    "/{task_id}",
    response_model=TaskStatusResponse,
    summary="查询任务状态",
    description="查询任务的状态和进度",
)
async def get_task_status(task_id: str, db: AsyncSession = Depends(get_db)):
    """
    查询任务状态

    首先检查内存任务管理器，然后检查数据库
    返回任务的状态、进度和错误信息
    """
    # 首先检查内存任务管理器（后台任务）
    memory_task_manager = get_memory_task_manager()
    task_info = await memory_task_manager.get_task(task_id)

    if task_info:
        if task_info.file_id and task_info.status in ["pending", "running"]:
            file_stmt = select(File).where(File.file_id == task_info.file_id)
            file_result = await db.execute(file_stmt)
            file_record = file_result.scalar_one_or_none()
            if file_record:
                if file_record.status in ("completed", "indexed"):
                    task_info.status = "completed"
                    task_info.progress = 100
                elif file_record.status == "failed":
                    task_info.status = "failed"
                    task_info.error_message = (
                        file_record.error_message or task_info.error_message
                    )
        return TaskStatusResponse(
            task_id=task_info.task_id,
            file_id=task_info.file_id,
            status=task_info.status,
            progress=task_info.progress,
            error_message=task_info.error_message,
            created_at=task_info.created_at,
            started_at=task_info.started_at,
            completed_at=task_info.completed_at,
        )

    # 然后检查数据库任务管理器
    db_task_manager = ParseTaskManager(db=db)
    task = await db_task_manager.get_task(task_id)

    if not task:
        raise NotFoundError(f"任务不存在: {task_id}")

    return TaskStatusResponse.model_validate(task)


@router.get(
    "",
    response_model=TaskListResponse,
    summary="列出任务",
    description="列出任务（支持过滤）",
)
async def list_tasks(
    file_id: Optional[str] = Query(None, description="文件ID过滤"),
    status: Optional[str] = Query(None, description="状态过滤"),
    limit: int = Query(100, ge=1, le=1000, description="返回数量限制"),
    db: AsyncSession = Depends(get_db),
):
    """
    列出任务

    合并内存任务和数据库任务
    """
    tasks = []

    # 获取内存任务
    memory_task_manager = get_memory_task_manager()
    memory_tasks = await memory_task_manager.list_tasks(
        file_id=file_id, status=status, limit=limit
    )

    for task_info in memory_tasks:
        tasks.append(
            TaskStatusResponse(
                task_id=task_info.task_id,
                file_id=task_info.file_id,
                status=task_info.status,
                progress=task_info.progress,
                error_message=task_info.error_message,
                created_at=task_info.created_at,
                started_at=task_info.started_at,
                completed_at=task_info.completed_at,
            )
        )

    # 获取数据库任务
    db_task_manager = ParseTaskManager(db=db)
    db_tasks = await db_task_manager.list_tasks(
        file_id=file_id, status=status, limit=limit
    )

    # 合并任务（避免重复）
    existing_ids = {t.task_id for t in tasks}
    for task in db_tasks:
        if task.task_id not in existing_ids:
            tasks.append(TaskStatusResponse.model_validate(task))

    # 按创建时间排序
    tasks.sort(key=lambda t: t.created_at or "", reverse=True)

    return TaskListResponse(items=tasks[:limit], total=len(tasks))
