"""
解析任务状态管理服务
实现任务创建、状态更新和错误记录

Requirements: 2.1, 2.6
"""
from datetime import datetime
from typing import Optional, List
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.schemas import ParseTask, File


class ParseTaskError(Exception):
    """解析任务错误"""
    pass


class TaskNotFoundError(ParseTaskError):
    """任务不存在错误"""
    def __init__(self, task_id: str):
        self.task_id = task_id
        super().__init__(f"Task not found: {task_id}")


class ParseTaskManager:
    """解析任务管理器"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
    
    async def create_task(self, file_id: str) -> ParseTask:
        """创建解析任务"""
        stmt = select(File).where(File.file_id == file_id)
        result = await self.db.execute(stmt)
        file_record = result.scalar_one_or_none()
        
        if not file_record:
            raise ParseTaskError(f"File not found: {file_id}")
        
        task = ParseTask(
            task_id=str(uuid4()),
            file_id=file_id,
            status="pending",
            progress=0,
            created_at=datetime.utcnow()
        )
        
        self.db.add(task)
        await self.db.commit()
        await self.db.refresh(task)
        return task


    async def get_task(self, task_id: str) -> Optional[ParseTask]:
        """获取任务"""
        stmt = select(ParseTask).where(ParseTask.task_id == task_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()
    
    async def get_task_by_file(self, file_id: str) -> Optional[ParseTask]:
        """根据文件ID获取最新的任务"""
        stmt = select(ParseTask).where(
            ParseTask.file_id == file_id
        ).order_by(ParseTask.created_at.desc())
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()
    
    async def start_task(self, task_id: str) -> ParseTask:
        """开始任务"""
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)
        task.status = "running"
        task.started_at = datetime.utcnow()
        await self.db.commit()
        await self.db.refresh(task)
        return task
    
    async def update_progress(self, task_id: str, progress: int) -> ParseTask:
        """更新任务进度"""
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)
        task.progress = min(max(progress, 0), 100)
        await self.db.commit()
        await self.db.refresh(task)
        return task
    
    async def complete_task(self, task_id: str) -> ParseTask:
        """完成任务"""
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)
        task.status = "completed"
        task.progress = 100
        task.completed_at = datetime.utcnow()
        await self.db.commit()
        await self.db.refresh(task)
        return task
    
    async def fail_task(self, task_id: str, error_message: str) -> ParseTask:
        """标记任务失败"""
        task = await self.get_task(task_id)
        if not task:
            raise TaskNotFoundError(task_id)
        task.status = "failed"
        task.error_message = error_message
        task.completed_at = datetime.utcnow()
        await self.db.commit()
        await self.db.refresh(task)
        return task
    
    async def list_tasks(
        self,
        file_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100
    ) -> List[ParseTask]:
        """列出任务"""
        stmt = select(ParseTask)
        if file_id:
            stmt = stmt.where(ParseTask.file_id == file_id)
        if status:
            stmt = stmt.where(ParseTask.status == status)
        stmt = stmt.order_by(ParseTask.created_at.desc()).limit(limit)
        result = await self.db.execute(stmt)
        return list(result.scalars().all())
    
    async def has_pending_or_running_task(self, file_id: str) -> bool:
        """检查文件是否有待处理或正在运行的任务"""
        stmt = select(ParseTask).where(
            ParseTask.file_id == file_id,
            ParseTask.status.in_(["pending", "running"])
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none() is not None
