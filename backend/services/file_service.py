"""
文件管理服务
实现文件上传、删除、查询等功能
"""

import hashlib
from datetime import datetime
from typing import List, Optional
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from models.schemas import Chunk, File, KnowledgeDatabase, ParseTask
from storage.base import BaseStorage
from storage.chroma_client import ChromaDBClient


def compute_file_hash(content: bytes) -> str:
    """
    计算文件内容的SHA-256哈希值

    Args:
        content: 文件内容（字节）

    Returns:
        文件的SHA-256哈希值（十六进制字符串）
    """
    return hashlib.sha256(content).hexdigest()


class FileUploadError(Exception):
    """文件上传相关错误"""

    pass


class DuplicateFileError(FileUploadError):
    """文件重复错误"""

    def __init__(self, existing_file_id: str):
        self.existing_file_id = existing_file_id
        super().__init__(f"File already exists with id: {existing_file_id}")


class UnsupportedFileTypeError(FileUploadError):
    """不支持的文件类型"""

    def __init__(self, file_type: str):
        self.file_type = file_type
        super().__init__(f"Unsupported file type: {file_type}")


class StorageError(FileUploadError):
    """存储错误"""

    pass


class FileService:
    """文件管理服务"""

    def __init__(
        self,
        db: AsyncSession,
        storage: BaseStorage,
        chroma_client: Optional[ChromaDBClient] = None,
    ):
        """
        初始化文件服务

        Args:
            db: 数据库会话
            storage: 存储服务
            chroma_client: ChromaDB客户端（可选）
        """
        self.db = db
        self.storage = storage
        self.chroma_client = chroma_client

    async def check_duplicate(
        self, content_hash: str, database_id: str
    ) -> Optional[str]:
        """
        检查文件是否重复

        Args:
            content_hash: 文件内容哈希值
            database_id: 知识库ID

        Returns:
            如果文件已存在，返回已存在的file_id；否则返回None
        """
        stmt = select(File).where(
            File.content_hash == content_hash, File.database_id == database_id
        )
        result = await self.db.execute(stmt)
        existing_file = result.scalar_one_or_none()

        if existing_file:
            return existing_file.file_id
        return None

    def _detect_modality(self, file_ext: str) -> str:
        """
        根据文件扩展名检测模态类型

        Args:
            file_ext: 文件扩展名（小写）

        Returns:
            模态类型: 'text', 'audio', 'video', 'image'
        """
        if file_ext in settings.SUPPORTED_AUDIO_FORMATS:
            return "audio"
        elif file_ext in settings.SUPPORTED_VIDEO_FORMATS:
            return "video"
        elif file_ext in ["png", "jpg", "jpeg"]:
            return "image"
        else:
            return "text"

    def _validate_file_type(self, filename: str) -> tuple[str, str]:
        """
        验证文件类型并检测模态

        Args:
            filename: 文件名

        Returns:
            (文件扩展名（小写）, 模态类型)

        Raises:
            UnsupportedFileTypeError: 如果文件类型不支持
        """
        # 获取文件扩展名
        if "." not in filename:
            raise UnsupportedFileTypeError("unknown")

        file_ext = filename.rsplit(".", 1)[-1].lower()

        # 检查是否支持该文件类型
        all_supported = (
            settings.SUPPORTED_FILE_TYPES
            + settings.SUPPORTED_AUDIO_FORMATS
            + settings.SUPPORTED_VIDEO_FORMATS
        )

        if file_ext not in all_supported:
            raise UnsupportedFileTypeError(file_ext)

        # 检测模态类型
        modality = self._detect_modality(file_ext)

        return file_ext, modality

    def _generate_storage_path(
        self, database_id: str, file_id: str, filename: str
    ) -> str:
        """
        生成存储路径

        Args:
            database_id: 知识库ID
            file_id: 文件ID
            filename: 原始文件名

        Returns:
            存储路径
        """
        file_ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        return (
            f"{database_id}/{file_id}.{file_ext}"
            if file_ext
            else f"{database_id}/{file_id}"
        )

    async def upload_file(
        self,
        file_content: bytes,
        filename: str,
        database_id: str,
        user_id: Optional[str] = None,
    ) -> File:
        """
        上传文件到资源库

        Args:
            file_content: 文件内容
            filename: 文件名
            database_id: 知识库ID
            user_id: 用户ID（可选）

        Returns:
            创建的文件元数据对象

        Raises:
            DuplicateFileError: 文件已存在
            UnsupportedFileTypeError: 不支持的文件类型
            StorageError: 存储失败
        """
        # 1. 验证文件类型并检测模态
        file_type, modality = self._validate_file_type(filename)

        # 2. 计算文件哈希
        content_hash = compute_file_hash(file_content)

        # 3. 检查重复
        existing_file_id = await self.check_duplicate(content_hash, database_id)
        if existing_file_id:
            raise DuplicateFileError(existing_file_id)

        # 4. 生成文件ID和存储路径
        file_id = str(uuid4())
        storage_path = self._generate_storage_path(database_id, file_id, filename)

        # 5. 上传文件到存储
        storage_path_saved = None
        try:
            storage_path_saved = await self.storage.upload_file(
                file_content, storage_path
            )
        except Exception as e:
            raise StorageError(f"Failed to upload file to storage: {e}")

        # 6. 创建元数据记录
        try:
            file_record = File(
                file_id=file_id,
                database_id=database_id,
                filename=filename,
                file_type=file_type,
                file_size=len(file_content),
                content_hash=content_hash,
                storage_path=storage_path_saved,
                status="pending",
                modality=modality,  # 设置模态类型
                user_id=user_id,
                uploaded_at=datetime.utcnow(),
            )

            self.db.add(file_record)
            await self.db.commit()
            await self.db.refresh(file_record)

            return file_record

        except Exception as e:
            # 回滚：删除已上传的文件
            if storage_path_saved:
                try:
                    await self.storage.delete_file(storage_path_saved)
                except Exception:
                    pass  # 忽略清理错误
            raise StorageError(f"Failed to create file metadata: {e}")

    async def delete_file(self, file_id: str) -> bool:
        """
        删除文件及其关联数据（级联删除）

        删除顺序：
        1. 删除ChromaDB中的向量数据
        2. 删除存储中的原始文件
        3. 删除MySQL中的元数据记录（包括chunks、parse_tasks、temporal_segments）

        Args:
            file_id: 文件ID

        Returns:
            是否删除成功
        """
        # 1. 获取文件元数据
        stmt = select(File).where(File.file_id == file_id)
        result = await self.db.execute(stmt)
        file_record = result.scalar_one_or_none()

        if not file_record:
            return False

        # 2. 删除ChromaDB中的向量数据（包括所有相关的chunks）
        if self.chroma_client:
            try:
                await self.chroma_client.delete_by_file_id(file_id)
            except Exception:
                pass  # 向量可能不存在，忽略错误

        # 3. 删除存储中的原始文件
        try:
            await self.storage.delete_file(file_record.storage_path)
        except Exception:
            pass  # 文件可能不存在，忽略错误

        # 4. 对于视频文件，删除提取的帧和音频轨道
        if file_record.modality == "video":
            try:
                # 删除提取的帧目录
                frames_path = f"{file_record.database_id}/{file_id}_frames/"
                await self._delete_directory(frames_path)

                # 删除提取的音频轨道
                audio_path = f"{file_record.database_id}/{file_id}_audio"
                await self.storage.delete_file(audio_path)
            except Exception:
                pass  # 提取的文件可能不存在，忽略错误

        # 5. 删除MySQL中的元数据记录
        # 级联删除会自动删除：
        # - chunks (通过 cascade="all, delete-orphan")
        # - parse_tasks (通过 cascade="all, delete-orphan")
        # - temporal_segments (通过 cascade="all, delete-orphan")
        await self.db.delete(file_record)
        await self.db.commit()

        # 6. 删除知识图谱中的相关数据
        try:
            from storage.neo4j_client import get_graph_client

            graph_client = get_graph_client()
            await graph_client.delete_by_file_id(file_id)
        except Exception:
            pass

        return True

    async def _delete_directory(self, directory_path: str) -> None:
        """
        删除存储中的目录及其所有内容

        Args:
            directory_path: 目录路径
        """
        try:
            # 对于本地存储，直接删除目录
            if hasattr(self.storage, "base_path"):
                import os
                import shutil

                full_path = os.path.join(self.storage.base_path, directory_path)
                if os.path.exists(full_path):
                    shutil.rmtree(full_path)
            # 对于MinIO，需要列出并删除所有对象
            elif hasattr(self.storage, "client"):
                # MinIO implementation would list and delete objects with prefix
                # This is a simplified version
                pass
        except Exception:
            pass  # 忽略删除错误

    async def get_file_metadata(self, file_id: str) -> Optional[File]:
        """
        获取文件元数据

        Args:
            file_id: 文件ID

        Returns:
            文件元数据对象，如果不存在返回None
        """
        stmt = select(File).where(File.file_id == file_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_files(
        self, database_id: str, page: int = 1, size: int = 20
    ) -> tuple[List[File], int]:
        """
        列出知识库中的文件

        Args:
            database_id: 知识库ID
            page: 页码（从1开始）
            size: 每页数量

        Returns:
            (文件列表, 总数)
        """
        # 查询总数
        from sqlalchemy import func

        count_stmt = (
            select(func.count())
            .select_from(File)
            .where(File.database_id == database_id)
        )
        count_result = await self.db.execute(count_stmt)
        total = int(count_result.scalar() or 0)

        # 查询分页数据
        offset = (page - 1) * size
        stmt = (
            select(File)
            .where(File.database_id == database_id)
            .order_by(File.uploaded_at.desc())
            .offset(offset)
            .limit(size)
        )

        result = await self.db.execute(stmt)
        files = result.scalars().all()

        return list(files), total

    async def update_file_status(
        self, file_id: str, status: str, error_message: Optional[str] = None
    ) -> Optional[File]:
        """
        更新文件状态

        Args:
            file_id: 文件ID
            status: 新状态
            error_message: 错误信息（可选）

        Returns:
            更新后的文件对象
        """
        stmt = select(File).where(File.file_id == file_id)
        result = await self.db.execute(stmt)
        file_record = result.scalar_one_or_none()

        if not file_record:
            return None

        file_record.status = status
        if error_message:
            file_record.error_message = error_message
        if status in ("completed", "indexed"):
            file_record.processed_at = datetime.utcnow()

        await self.db.commit()
        await self.db.refresh(file_record)

        return file_record

    async def get_file_path(self, file_id: str) -> Optional[str]:
        """
        获取文件的存储路径

        Args:
            file_id: 文件ID

        Returns:
            文件存储路径
        """
        file_record = await self.get_file_metadata(file_id)
        if file_record:
            return file_record.storage_path
        return None
