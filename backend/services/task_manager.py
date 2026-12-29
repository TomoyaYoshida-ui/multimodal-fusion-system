"""
通用后台任务管理器
实现任务创建、更新、查询方法，支持异步任务状态跟踪

Requirements: 7.7
"""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.schemas import File, ParseTask


class TaskStatus(str, Enum):
    """任务状态枚举"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskType(str, Enum):
    """任务类型枚举"""

    FILE_PARSE = "file_parse"
    FILE_EMBED = "file_embed"
    KNOWLEDGE_EXTRACT = "knowledge_extract"
    FILE_PROCESS = "file_process"  # 完整的文件处理流程
    AUDIO_PROCESS = "audio_process"  # 音频处理流程
    VIDEO_PROCESS = "video_process"  # 视频处理流程


@dataclass
class TaskInfo:
    """任务信息数据类"""

    task_id: str
    task_type: str
    status: str
    progress: int
    file_id: Optional[str] = None
    error_message: Optional[str] = None
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    stage: Optional[str] = None  # Current processing stage
    estimated_completion: Optional[datetime] = None  # Estimated completion time

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status,
            "progress": self.progress,
            "file_id": self.file_id,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": (
                self.completed_at.isoformat() if self.completed_at else None
            ),
            "metadata": self.metadata,
            "stage": self.stage,
            "estimated_completion": (
                self.estimated_completion.isoformat()
                if self.estimated_completion
                else None
            ),
        }


class TaskManagerError(Exception):
    """任务管理器错误"""

    pass


class TaskNotFoundError(TaskManagerError):
    """任务不存在错误"""

    def __init__(self, task_id: str):
        self.task_id = task_id
        super().__init__(f"Task not found: {task_id}")


class TaskManager:
    """
    通用后台任务管理器

    支持两种存储模式:
    1. 数据库存储 (使用 SQLAlchemy AsyncSession)
    2. 内存存储 (用于开发和测试)

    功能:
    - 创建任务
    - 更新任务状态和进度
    - 查询任务
    - 任务失败处理
    """

    def __init__(self, db: Optional[AsyncSession] = None, use_memory: bool = False):
        """
        初始化任务管理器

        Args:
            db: 数据库会话（可选）
            use_memory: 是否使用内存存储
        """
        self.db = db
        self.use_memory = use_memory or db is None

        # 内存存储
        if self.use_memory:
            self._tasks: Dict[str, TaskInfo] = {}
            self._file_tasks: Dict[str, List[str]] = defaultdict(list)

    def _require_db(self) -> AsyncSession:
        if self.db is None:
            raise TaskManagerError("Database session is not initialized")
        return self.db

    # ==================== 任务创建 ====================

    async def create_task(
        self,
        task_type: str,
        file_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TaskInfo:
        """
        创建新任务

        Args:
            task_type: 任务类型
            file_id: 关联的文件ID（可选）
            metadata: 任务元数据（可选）

        Returns:
            创建的任务信息
        """
        task_id = str(uuid4())
        now = datetime.utcnow()

        task_info = TaskInfo(
            task_id=task_id,
            task_type=task_type,
            status=TaskStatus.PENDING.value,
            progress=0,
            file_id=file_id,
            created_at=now,
            metadata=metadata or {},
        )

        if self.use_memory:
            self._tasks[task_id] = task_info
            if file_id:
                self._file_tasks[file_id].append(task_id)
        else:
            db = self._require_db()
            # 使用数据库存储（复用 ParseTask 表）
            if file_id:
                parse_task = ParseTask(
                    task_id=task_id,
                    file_id=file_id,
                    status=TaskStatus.PENDING.value,
                    progress=0,
                    created_at=now,
                )
                db.add(parse_task)
                await db.commit()
                await db.refresh(parse_task)

        return task_info

    # ==================== 任务查询 ====================

    async def get_task(self, task_id: str) -> Optional[TaskInfo]:
        """
        获取任务信息

        Args:
            task_id: 任务ID

        Returns:
            任务信息，不存在则返回 None
        """
        if self.use_memory:
            return self._tasks.get(task_id)
        else:
            db = self._require_db()
            stmt = select(ParseTask).where(ParseTask.task_id == task_id)
            result = await db.execute(stmt)
            task = result.scalar_one_or_none()

            if task:
                return self._parse_task_to_info(task)
            return None

    async def get_task_by_file(self, file_id: str) -> Optional[TaskInfo]:
        """
        根据文件ID获取最新的任务

        Args:
            file_id: 文件ID

        Returns:
            任务信息，不存在则返回 None
        """
        if self.use_memory:
            task_ids = self._file_tasks.get(file_id, [])
            if task_ids:
                # 返回最新的任务
                latest_task_id = task_ids[-1]
                return self._tasks.get(latest_task_id)
            return None
        else:
            db = self._require_db()
            stmt = (
                select(ParseTask)
                .where(ParseTask.file_id == file_id)
                .order_by(ParseTask.created_at.desc())
            )
            result = await db.execute(stmt)
            task = result.scalar_one_or_none()

            if task:
                return self._parse_task_to_info(task)
            return None

    async def list_tasks(
        self,
        file_id: Optional[str] = None,
        status: Optional[str] = None,
        task_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[TaskInfo]:
        """
        列出任务

        Args:
            file_id: 文件ID过滤（可选）
            status: 状态过滤（可选）
            task_type: 任务类型过滤（可选）
            limit: 返回数量限制

        Returns:
            任务列表
        """
        if self.use_memory:
            tasks = list(self._tasks.values())

            # 应用过滤
            if file_id:
                tasks = [t for t in tasks if t.file_id == file_id]
            if status:
                tasks = [t for t in tasks if t.status == status]
            if task_type:
                tasks = [t for t in tasks if t.task_type == task_type]

            # 按创建时间倒序排序
            tasks.sort(key=lambda t: t.created_at or datetime.min, reverse=True)

            return tasks[:limit]
        else:
            db = self._require_db()
            stmt = select(ParseTask)

            if file_id:
                stmt = stmt.where(ParseTask.file_id == file_id)
            if status:
                stmt = stmt.where(ParseTask.status == status)

            stmt = stmt.order_by(ParseTask.created_at.desc()).limit(limit)

            result = await db.execute(stmt)
            db_tasks = list(result.scalars().all())

            return [self._parse_task_to_info(t) for t in db_tasks]

    # ==================== 任务状态更新 ====================

    async def start_task(self, task_id: str) -> TaskInfo:
        """
        开始任务（将状态设为 running）

        Args:
            task_id: 任务ID

        Returns:
            更新后的任务信息

        Raises:
            TaskNotFoundError: 任务不存在
        """
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)

        now = datetime.utcnow()

        if self.use_memory:
            task.status = TaskStatus.RUNNING.value
            task.started_at = now
        else:
            db = self._require_db()
            stmt = select(ParseTask).where(ParseTask.task_id == task_id)
            result = await db.execute(stmt)
            db_task = result.scalar_one_or_none()

            if db_task:
                db_task.status = TaskStatus.RUNNING.value
                db_task.started_at = now
                await db.commit()
                await db.refresh(db_task)
                return self._parse_task_to_info(db_task)

        return task

    async def update_progress(self, task_id: str, progress: int) -> TaskInfo:
        """
        更新任务进度

        Args:
            task_id: 任务ID
            progress: 进度（0-100）

        Returns:
            更新后的任务信息

        Raises:
            TaskNotFoundError: 任务不存在
        """
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)

        progress = min(max(progress, 0), 100)

        if self.use_memory:
            task.progress = progress
            # Update estimated completion time based on progress
            if task.started_at and progress > 0 and progress < 100:
                elapsed = (datetime.utcnow() - task.started_at).total_seconds()
                estimated_total = elapsed / (progress / 100.0)
                estimated_remaining = estimated_total - elapsed
                task.estimated_completion = datetime.utcnow() + timedelta(
                    seconds=estimated_remaining
                )
        else:
            db = self._require_db()
            stmt = select(ParseTask).where(ParseTask.task_id == task_id)
            result = await db.execute(stmt)
            db_task = result.scalar_one_or_none()

            if db_task:
                db_task.progress = progress
                await db.commit()
                await db.refresh(db_task)
                return self._parse_task_to_info(db_task)

        return task

    async def update_stage(
        self, task_id: str, stage: str, progress: Optional[int] = None
    ) -> TaskInfo:
        """
        更新任务处理阶段

        Args:
            task_id: 任务ID
            stage: 处理阶段（如 "downloading", "transcribing", "embedding"）
            progress: 可选的进度更新

        Returns:
            更新后的任务信息

        Raises:
            TaskNotFoundError: 任务不存在
        """
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)

        if self.use_memory:
            task.stage = stage
            if progress is not None:
                task.progress = min(max(progress, 0), 100)
                # Update estimated completion time
                if task.started_at and task.progress > 0 and task.progress < 100:
                    elapsed = (datetime.utcnow() - task.started_at).total_seconds()
                    estimated_total = elapsed / (task.progress / 100.0)
                    estimated_remaining = estimated_total - elapsed
                    task.estimated_completion = datetime.utcnow() + timedelta(
                        seconds=estimated_remaining
                    )
        else:
            # For database storage, store stage in metadata
            # Note: ParseTask table doesn't have a stage column, so we'd need to extend it
            # For now, just update progress if provided
            if progress is not None:
                await self.update_progress(task_id, progress)

        return task

    async def complete_task(self, task_id: str) -> TaskInfo:
        """
        完成任务

        Args:
            task_id: 任务ID

        Returns:
            更新后的任务信息

        Raises:
            TaskNotFoundError: 任务不存在
        """
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)

        now = datetime.utcnow()

        if self.use_memory:
            task.status = TaskStatus.COMPLETED.value
            task.progress = 100
            task.completed_at = now
        else:
            db = self._require_db()
            stmt = select(ParseTask).where(ParseTask.task_id == task_id)
            result = await db.execute(stmt)
            db_task = result.scalar_one_or_none()

            if db_task:
                db_task.status = TaskStatus.COMPLETED.value
                db_task.progress = 100
                db_task.completed_at = now
                await db.commit()
                await db.refresh(db_task)
                return self._parse_task_to_info(db_task)

        return task

    async def fail_task(self, task_id: str, error_message: str) -> TaskInfo:
        """
        标记任务失败

        Args:
            task_id: 任务ID
            error_message: 错误信息

        Returns:
            更新后的任务信息

        Raises:
            TaskNotFoundError: 任务不存在
        """
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)

        now = datetime.utcnow()

        if self.use_memory:
            task.status = TaskStatus.FAILED.value
            task.error_message = error_message
            task.completed_at = now
        else:
            db = self._require_db()
            stmt = select(ParseTask).where(ParseTask.task_id == task_id)
            result = await db.execute(stmt)
            db_task = result.scalar_one_or_none()

            if db_task:
                db_task.status = TaskStatus.FAILED.value
                db_task.error_message = error_message
                db_task.completed_at = now
                await db.commit()
                await db.refresh(db_task)
                return self._parse_task_to_info(db_task)

        return task

    # ==================== 辅助方法 ====================

    async def has_pending_or_running_task(self, file_id: str) -> bool:
        """
        检查文件是否有待处理或正在运行的任务

        Args:
            file_id: 文件ID

        Returns:
            是否有待处理或正在运行的任务
        """
        if self.use_memory:
            task_ids = self._file_tasks.get(file_id, [])
            for task_id in task_ids:
                task = self._tasks.get(task_id)
                if task and task.status in [
                    TaskStatus.PENDING.value,
                    TaskStatus.RUNNING.value,
                ]:
                    return True
            return False
        else:
            db = self._require_db()
            stmt = select(ParseTask).where(
                ParseTask.file_id == file_id,
                ParseTask.status.in_(
                    [TaskStatus.PENDING.value, TaskStatus.RUNNING.value]
                ),
            )
            result = await db.execute(stmt)
            return result.scalar_one_or_none() is not None

    def _parse_task_to_info(self, task: ParseTask) -> TaskInfo:
        """将数据库任务对象转换为 TaskInfo"""
        return TaskInfo(
            task_id=task.task_id,
            task_type=TaskType.FILE_PARSE.value,
            status=task.status,
            progress=task.progress,
            file_id=task.file_id,
            error_message=task.error_message,
            created_at=task.created_at,
            started_at=task.started_at,
            completed_at=task.completed_at,
            metadata={},
        )

    async def delete_task(self, task_id: str) -> bool:
        """
        删除任务

        Args:
            task_id: 任务ID

        Returns:
            是否删除成功
        """
        if self.use_memory:
            if task_id in self._tasks:
                task = self._tasks.pop(task_id)
                if task.file_id and task_id in self._file_tasks.get(task.file_id, []):
                    self._file_tasks[task.file_id].remove(task_id)
                return True
            return False
        else:
            db = self._require_db()
            stmt = select(ParseTask).where(ParseTask.task_id == task_id)
            result = await db.execute(stmt)
            db_task: ParseTask | None = result.scalar_one_or_none()

            if db_task:
                await db.delete(db_task)
                await db.commit()
                return True
            return False


# 全局内存任务管理器实例（用于后台任务）
_memory_task_manager: Optional[TaskManager] = None


def get_memory_task_manager() -> TaskManager:
    """获取内存任务管理器单例"""
    global _memory_task_manager
    if _memory_task_manager is None:
        _memory_task_manager = TaskManager(use_memory=True)
    return _memory_task_manager


async def get_task_manager(db: AsyncSession = None) -> TaskManager:
    """
    获取任务管理器

    Args:
        db: 数据库会话（可选）

    Returns:
        任务管理器实例
    """
    if db:
        return TaskManager(db=db)
    return get_memory_task_manager()
