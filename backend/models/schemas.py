"""
SQLAlchemy 数据模型定义
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


class KnowledgeDatabase(Base):
    """知识库表"""

    __tablename__ = "knowledge_databases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    # 关联
    files: Mapped[list["File"]] = relationship(
        "File", back_populates="database", cascade="all, delete-orphan"
    )


class File(Base):
    """文件元数据表"""

    __tablename__ = "files"

    file_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    database_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("knowledge_databases.id"), nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(50), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(
        Enum(
            "pending",
            "processing",
            "indexed",
            "completed",
            "failed",
            name="file_status",
        ),
        default="pending",
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    # Multimodal support fields
    modality: Mapped[str] = mapped_column(
        String(20), nullable=False, default="text"
    )  # 'text', 'audio', 'video', 'image'
    duration: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    frame_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sample_rate: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    resolution: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    codec: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # 索引
    __table_args__ = (
        Index("idx_database_id", "database_id"),
        Index("idx_content_hash", "content_hash"),
        Index("idx_status", "status"),
        Index("idx_modality", "modality"),
    )

    # 关联
    database: Mapped["KnowledgeDatabase"] = relationship(
        "KnowledgeDatabase", back_populates="files"
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        "Chunk", back_populates="file", cascade="all, delete-orphan"
    )
    parse_tasks: Mapped[list["ParseTask"]] = relationship(
        "ParseTask", back_populates="file", cascade="all, delete-orphan"
    )
    segments: Mapped[list["TemporalSegment"]] = relationship(
        "TemporalSegment", back_populates="file", cascade="all, delete-orphan"
    )


class Chunk(Base):
    """文档块表"""

    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    file_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("files.file_id", ondelete="CASCADE"), nullable=False
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    heading_level: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Temporal metadata for multimodal support
    modality: Mapped[str] = mapped_column(
        String(20), nullable=False, default="text"
    )  # 'text', 'audio', 'video'
    segment_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("temporal_segments.segment_id", ondelete="SET NULL"),
        nullable=True,
    )
    start_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    end_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # 索引
    __table_args__ = (
        Index("idx_chunk_file_id", "file_id"),
        Index("idx_chunk_segment_id", "segment_id"),
        Index("idx_chunk_modality", "modality"),
    )

    # 关联
    file: Mapped["File"] = relationship("File", back_populates="chunks")
    segment: Mapped[Optional["TemporalSegment"]] = relationship(
        "TemporalSegment", back_populates="chunks", foreign_keys=[segment_id]
    )


class ParseTask(Base):
    """解析任务表"""

    __tablename__ = "parse_tasks"

    task_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    file_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("files.file_id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(
        Enum("pending", "running", "completed", "failed", name="task_status"),
        default="pending",
    )
    progress: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # 关联
    file: Mapped["File"] = relationship("File", back_populates="parse_tasks")


class TemporalSegment(Base):
    """时间段表 - 用于音频和视频的时间片段"""

    __tablename__ = "temporal_segments"

    segment_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    file_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("files.file_id", ondelete="CASCADE"), nullable=False
    )
    modality: Mapped[str] = mapped_column(String(20), nullable=False)
    start_time: Mapped[int] = mapped_column(Integer, nullable=False)
    end_time: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    speaker_id: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    frame_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    confidence: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # 索引
    __table_args__ = (
        Index("idx_segment_file_id", "file_id"),
        Index("idx_segment_modality", "modality"),
        Index("idx_segment_time_range", "start_time", "end_time"),
    )

    # 关联
    file: Mapped["File"] = relationship("File", back_populates="segments")
    chunks: Mapped[list["Chunk"]] = relationship(
        "Chunk", back_populates="segment"
    )


class PaperCatalog(Base):
    """入库论文目录（动态注册表）"""

    __tablename__ = "paper_catalog"

    file_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    database_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("knowledge_databases.id"), nullable=False
    )
    paper_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    canonical_name: Mapped[str] = mapped_column(String(512), nullable=False)
    aliases_json: Mapped[str] = mapped_column(Text, default="[]")
    arxiv_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    __table_args__ = (
        Index("idx_paper_catalog_db_key", "database_id", "paper_key"),
    )


class Feedback(Base):
    """用户反馈表"""

    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    sources_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    is_resolved: Mapped[bool] = mapped_column(Integer, default=0)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    __table_args__ = (
        Index("idx_feedback_session_id", "session_id"),
        Index("idx_feedback_rating", "rating"),
        Index("idx_feedback_is_resolved", "is_resolved"),
        Index("idx_feedback_created_at", "created_at"),
        Index("idx_feedback_user_id", "user_id"),
    )


class BadCase(Base):
    """Bad Case 表"""

    __tablename__ = "bad_cases"

    case_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    issue_type: Mapped[str] = mapped_column(String(50), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="new")
    assigned_to: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metrics_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sources_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    __table_args__ = (
        Index("idx_bad_case_status", "status"),
        Index("idx_bad_case_severity", "severity"),
        Index("idx_bad_case_issue_type", "issue_type"),
        Index("idx_bad_case_created_at", "created_at"),
        Index("idx_bad_case_session_id", "session_id"),
    )


class ConversationMessage(Base):
    """会话消息表"""

    __tablename__ = "conversation_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(36), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    database_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_conversation_conv_id", "conversation_id"),
        Index("idx_conversation_created_at", "created_at"),
        Index("idx_conversation_conv_created", "conversation_id", "created_at"),
        Index("idx_conversation_user_id", "user_id"),
    )
