"""
MinIO 对象存储服务
用于生产环境的文件存储
"""

import io
from datetime import timedelta
from typing import Optional

from minio import Minio
from minio.error import S3Error

from config.settings import settings

from .base import BaseStorage


class MinIOStorage(BaseStorage):
    """MinIO 对象存储服务"""

    def __init__(
        self,
        endpoint: str = None,
        access_key: str = None,
        secret_key: str = None,
        bucket: str = None,
        secure: bool = None,
    ):
        """
        初始化 MinIO 客户端

        Args:
            endpoint: MinIO 服务地址
            access_key: 访问密钥
            secret_key: 秘密密钥
            bucket: 存储桶名称
            secure: 是否使用 HTTPS
        """
        self.endpoint = endpoint or settings.MINIO_ENDPOINT
        self.access_key = access_key or settings.MINIO_ACCESS_KEY
        self.secret_key = secret_key or settings.MINIO_SECRET_KEY
        self.bucket = bucket or settings.MINIO_BUCKET
        self.secure = secure if secure is not None else settings.MINIO_SECURE

        # 创建 MinIO 客户端
        self.client = Minio(
            self.endpoint,
            access_key=self.access_key,
            secret_key=self.secret_key,
            secure=self.secure,
        )

        # 确保存储桶存在
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self) -> None:
        """确保存储桶存在，不存在则创建"""
        try:
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)
        except S3Error as e:
            raise RuntimeError(f"Failed to create bucket: {e}")

    async def upload_file(self, file_content: bytes, file_path: str) -> str:
        """
        上传文件到 MinIO

        Args:
            file_content: 文件内容
            file_path: 存储路径（对象名称）

        Returns:
            存储后的文件路径
        """
        try:
            # 将字节内容转换为文件流
            file_stream = io.BytesIO(file_content)
            file_size = len(file_content)

            # 上传文件
            self.client.put_object(
                bucket_name=self.bucket,
                object_name=file_path,
                data=file_stream,
                length=file_size,
            )

            return file_path
        except S3Error as e:
            raise RuntimeError(f"Failed to upload file: {e}")

    async def download_file(self, file_path: str) -> bytes:
        """
        从 MinIO 下载文件

        Args:
            file_path: 文件路径（对象名称）

        Returns:
            文件内容
        """
        try:
            response = self.client.get_object(
                bucket_name=self.bucket, object_name=file_path
            )
            content = response.read()
            response.close()
            response.release_conn()
            return content
        except S3Error as e:
            raise RuntimeError(f"Failed to download file: {e}")

    async def delete_file(self, file_path: str) -> bool:
        """
        从 MinIO 删除文件

        Args:
            file_path: 文件路径（对象名称）

        Returns:
            是否删除成功
        """
        try:
            self.client.remove_object(bucket_name=self.bucket, object_name=file_path)
            return True
        except S3Error as e:
            # 如果文件不存在，也视为删除成功
            if e.code == "NoSuchKey":
                return True
            raise RuntimeError(f"Failed to delete file: {e}")

    async def file_exists(self, file_path: str) -> bool:
        """
        检查文件是否存在于 MinIO

        Args:
            file_path: 文件路径（对象名称）

        Returns:
            文件是否存在
        """
        try:
            self.client.stat_object(bucket_name=self.bucket, object_name=file_path)
            return True
        except S3Error as e:
            if e.code == "NoSuchKey":
                return False
            raise RuntimeError(f"Failed to check file existence: {e}")

    async def get_file_url(self, file_path: str, expires: int = 3600) -> Optional[str]:
        """
        获取文件的预签名访问URL

        Args:
            file_path: 文件路径（对象名称）
            expires: URL有效期（秒），默认1小时

        Returns:
            预签名URL
        """
        try:
            url = self.client.presigned_get_object(
                bucket_name=self.bucket,
                object_name=file_path,
                expires=timedelta(seconds=expires),
            )
            return url
        except S3Error as e:
            raise RuntimeError(f"Failed to generate presigned URL: {e}")

    async def list_files(self, prefix: str = "") -> list:
        """
        列出存储桶中的文件

        Args:
            prefix: 文件路径前缀

        Returns:
            文件列表
        """
        try:
            objects = self.client.list_objects(
                bucket_name=self.bucket, prefix=prefix, recursive=True
            )
            return [obj.object_name for obj in objects]
        except S3Error as e:
            raise RuntimeError(f"Failed to list files: {e}")
