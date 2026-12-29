"""
数据库迁移脚本
用于创建和更新数据库表结构
"""

import asyncio
from pathlib import Path

from config.settings import settings

from .database import Base, async_engine, get_sync_database_url
from .schemas import Chunk, File, KnowledgeDatabase, ParseTask, TemporalSegment


async def create_tables():
    """创建所有数据库表"""
    # 确保数据目录存在
    if settings.USE_SQLITE:
        db_path = Path(settings.SQLITE_PATH)
        db_path.parent.mkdir(parents=True, exist_ok=True)

    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    print("Database tables created successfully!")


async def drop_tables():
    """删除所有数据库表（谨慎使用）"""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    print("Database tables dropped!")


async def migrate_existing_files_to_text_modality():
    """
    迁移现有文件记录，设置 modality='text' 作为默认值
    用于从旧版本升级到支持多模态的新版本
    """
    from sqlalchemy import text

    async with async_engine.begin() as conn:
        # 更新所有没有 modality 字段或 modality 为 NULL 的记录
        await conn.execute(
            text(
                "UPDATE files SET modality = 'text' WHERE modality IS NULL OR modality = ''"
            )
        )

    print("Existing files migrated to text modality!")


def get_mysql_migration_sql() -> str:
    """
    获取 MySQL 表结构创建 SQL
    用于生产环境手动执行
    """
    return """
-- 知识库表
CREATE TABLE IF NOT EXISTS knowledge_databases (
    id VARCHAR(36) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 文件元数据表
CREATE TABLE IF NOT EXISTS files (
    file_id VARCHAR(36) PRIMARY KEY,
    database_id VARCHAR(36) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    file_type VARCHAR(50) NOT NULL,
    file_size BIGINT NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    storage_path VARCHAR(512) NOT NULL,
    status ENUM('pending', 'processing', 'indexed', 'completed', 'failed') DEFAULT 'pending',
    error_message TEXT,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    processed_at TIMESTAMP NULL,
    user_id VARCHAR(36),
    modality VARCHAR(20) NOT NULL DEFAULT 'text',
    duration FLOAT,
    frame_rate FLOAT,
    sample_rate INT,
    resolution VARCHAR(50),
    codec VARCHAR(50),
    FOREIGN KEY (database_id) REFERENCES knowledge_databases(id) ON DELETE CASCADE,
    INDEX idx_database_id (database_id),
    INDEX idx_content_hash (content_hash),
    INDEX idx_status (status),
    INDEX idx_modality (modality)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 时间段表（音频和视频的时间片段）
CREATE TABLE IF NOT EXISTS temporal_segments (
    segment_id VARCHAR(36) PRIMARY KEY,
    file_id VARCHAR(36) NOT NULL,
    modality VARCHAR(20) NOT NULL,
    start_time INT NOT NULL,
    end_time INT NOT NULL,
    content TEXT NOT NULL,
    speaker_id VARCHAR(50),
    frame_index INT,
    confidence INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (file_id) REFERENCES files(file_id) ON DELETE CASCADE,
    INDEX idx_segment_file_id (file_id),
    INDEX idx_segment_modality (modality),
    INDEX idx_segment_time_range (start_time, end_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 文档块表
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id VARCHAR(36) PRIMARY KEY,
    file_id VARCHAR(36) NOT NULL,
    content TEXT NOT NULL,
    chunk_index INT NOT NULL,
    page_number INT,
    heading_level INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    modality VARCHAR(20) NOT NULL DEFAULT 'text',
    segment_id VARCHAR(36),
    start_time FLOAT,
    end_time FLOAT,
    FOREIGN KEY (file_id) REFERENCES files(file_id) ON DELETE CASCADE,
    FOREIGN KEY (segment_id) REFERENCES temporal_segments(segment_id) ON DELETE SET NULL,
    INDEX idx_file_id (file_id),
    INDEX idx_chunk_segment_id (segment_id),
    INDEX idx_chunk_modality (modality)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 解析任务表
CREATE TABLE IF NOT EXISTS parse_tasks (
    task_id VARCHAR(36) PRIMARY KEY,
    file_id VARCHAR(36) NOT NULL,
    status ENUM('pending', 'running', 'completed', 'failed') DEFAULT 'pending',
    progress INT DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP NULL,
    completed_at TIMESTAMP NULL,
    FOREIGN KEY (file_id) REFERENCES files(file_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


def get_mysql_alter_table_sql() -> str:
    """
    获取 MySQL ALTER TABLE SQL 用于升级现有数据库
    如果表已存在，使用此 SQL 添加新字段
    """
    return """
-- 为 files 表添加多模态支持字段
ALTER TABLE files 
    ADD COLUMN IF NOT EXISTS modality VARCHAR(20) NOT NULL DEFAULT 'text',
    ADD COLUMN IF NOT EXISTS duration FLOAT,
    ADD COLUMN IF NOT EXISTS frame_rate FLOAT,
    ADD COLUMN IF NOT EXISTS sample_rate INT,
    ADD COLUMN IF NOT EXISTS resolution VARCHAR(50),
    ADD COLUMN IF NOT EXISTS codec VARCHAR(50),
    ADD INDEX IF NOT EXISTS idx_modality (modality);

-- 更新现有记录的 modality 字段
UPDATE files SET modality = 'text' WHERE modality IS NULL OR modality = '';

-- 为 chunks 表添加时间元数据字段
ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS modality VARCHAR(20) NOT NULL DEFAULT 'text',
    ADD COLUMN IF NOT EXISTS segment_id VARCHAR(36),
    ADD COLUMN IF NOT EXISTS start_time FLOAT,
    ADD COLUMN IF NOT EXISTS end_time FLOAT,
    ADD INDEX IF NOT EXISTS idx_chunk_segment_id (segment_id),
    ADD INDEX IF NOT EXISTS idx_chunk_modality (modality);

-- 添加外键约束（如果不存在）
ALTER TABLE chunks
    ADD CONSTRAINT IF NOT EXISTS fk_chunks_segment_id 
    FOREIGN KEY (segment_id) REFERENCES temporal_segments(segment_id) ON DELETE SET NULL;

-- 更新现有 chunks 记录的 modality 字段
UPDATE chunks SET modality = 'text' WHERE modality IS NULL OR modality = '';
"""


if __name__ == "__main__":
    # 运行迁移
    asyncio.run(create_tables())
