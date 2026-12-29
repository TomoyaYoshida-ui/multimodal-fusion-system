"""
本地文件存储服务
用于开发环境，替代 MinIO
"""

import os
from pathlib import Path
from typing import Optional

import aiofiles

from config.settings import settings

from .base import BaseStorage


class LocalFileStorage(BaseStorage):
    """本地文件存储服务（开发环境使用）"""

    def __init__(self, base_path: str = None):
        """
        初始化本地存储

        Args:
            base_path: 存储根目录
        """
        self.base_path = Path(base_path or settings.LOCAL_STORAGE_PATH)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _get_full_path(self, file_path: str) -> Path:
        """获取完整文件路径"""
        return self.base_path / file_path

    async def upload_file(self, file_content: bytes, file_path: str) -> str:
        """
        上传文件到本地

        Args:
            file_content: 文件内容
            file_path: 存储路径

        Returns:
            存储后的文件路径
        """
        full_path = self._get_full_path(file_path)
        full_path.parent.mkdir(parents=True, exist_ok=True)

        async with aiofiles.open(full_path, "wb") as f:
            await f.write(file_content)

        return file_path

    async def download_file(self, file_path: str) -> bytes:
        """
        从本地下载文件

        Args:
            file_path: 文件路径

        Returns:
            文件内容
        """
        full_path = self._get_full_path(file_path)

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        async with aiofiles.open(full_path, "rb") as f:
            return await f.read()

    async def delete_file(self, file_path: str) -> bool:
        """
        删除本地文件

        Args:
            file_path: 文件路径

        Returns:
            是否删除成功
        """
        full_path = self._get_full_path(file_path)

        if full_path.exists():
            full_path.unlink()
            return True
        return False

    async def file_exists(self, file_path: str) -> bool:
        """
        检查文件是否存在

        Args:
            file_path: 文件路径

        Returns:
            文件是否存在
        """
        return self._get_full_path(file_path).exists()

    async def get_file_url(self, file_path: str, expires: int = 3600) -> Optional[str]:
        """
        获取文件访问路径（本地存储返回文件路径）

        Args:
            file_path: 文件路径
            expires: 忽略（本地存储不需要过期时间）

        Returns:
            文件路径
        """
        full_path = self._get_full_path(file_path)
        if full_path.exists():
            return str(full_path)
        return None

    async def list_files(self, prefix: str = "") -> list:
        """
        列出目录中的文件

        Args:
            prefix: 文件路径前缀

        Returns:
            文件列表
        """
        search_path = self._get_full_path(prefix) if prefix else self.base_path

        if not search_path.exists():
            return []

        files = []
        for path in search_path.rglob("*"):
            if path.is_file():
                # 返回相对于 base_path 的路径
                rel_path = path.relative_to(self.base_path)
                files.append(str(rel_path))

        return files
