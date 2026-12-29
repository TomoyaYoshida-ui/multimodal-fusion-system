"""
存储服务基类
定义统一的存储接口
"""

from abc import ABC, abstractmethod
from typing import Optional


class BaseStorage(ABC):
    """存储服务抽象基类"""

    @abstractmethod
    async def upload_file(self, file_content: bytes, file_path: str) -> str:
        """
        上传文件

        Args:
            file_content: 文件内容
            file_path: 存储路径

        Returns:
            存储后的文件路径
        """
        pass

    @abstractmethod
    async def download_file(self, file_path: str) -> bytes:
        """
        下载文件

        Args:
            file_path: 文件路径

        Returns:
            文件内容
        """
        pass

    @abstractmethod
    async def delete_file(self, file_path: str) -> bool:
        """
        删除文件

        Args:
            file_path: 文件路径

        Returns:
            是否删除成功
        """
        pass

    @abstractmethod
    async def file_exists(self, file_path: str) -> bool:
        """
        检查文件是否存在

        Args:
            file_path: 文件路径

        Returns:
            文件是否存在
        """
        pass

    @abstractmethod
    async def get_file_url(self, file_path: str, expires: int = 3600) -> Optional[str]:
        """
        获取文件访问URL

        Args:
            file_path: 文件路径
            expires: URL有效期（秒）

        Returns:
            文件访问URL
        """
        pass
