"""
A/B测试数据模型定义

包含A/B测试、变体、测试结果的数据模型，以及流量分配策略和指标类型。
"""

import hashlib
import json
import random
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    DateTime,
    Enum as SQLEnum,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from models.database import Base


class ABTestStatus(str, Enum):
    """A/B测试状态枚举"""

    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ARCHIVED = "archived"


class TrafficSplitStrategy(str, Enum):
    """流量分配策略枚举"""

    USER_ID_HASH = "user_id_hash"
    SESSION_ID_HASH = "session_id_hash"
    RATIO = "ratio"


class ABTestMetricType(str, Enum):
    """A/B测试指标类型枚举"""

    CACHE_HIT_RATE = "cache_hit_rate"
    RESPONSE_TIME = "response_time"
    ANSWER_QUALITY_SCORE = "answer_quality_score"
    RETRIEVAL_ACCURACY = "retrieval_accuracy"


class Variant(Base):
    """变体模型"""

    __tablename__ = "ab_test_variants"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    test_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("ab_tests.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    config: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    weight: Mapped[int] = mapped_column(Integer, nullable=False, default=50)
    traffic_percentage: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    __table_args__ = (
        Index("idx_variant_test_id", "test_id"),
    )

    test: Mapped["ABTest"] = relationship("ABTest", back_populates="variants")
    results: Mapped[List["ABTestResult"]] = relationship(
        "ABTestResult", back_populates="variant", cascade="all, delete-orphan"
    )


class ABTest(Base):
    """A/B测试模型"""

    __tablename__ = "ab_tests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[ABTestStatus] = mapped_column(
        SQLEnum(ABTestStatus, name="ab_test_status"),
        nullable=False,
        default=ABTestStatus.DRAFT,
    )
    traffic_split_strategy: Mapped[TrafficSplitStrategy] = mapped_column(
        SQLEnum(TrafficSplitStrategy, name="traffic_split_strategy"),
        nullable=False,
        default=TrafficSplitStrategy.USER_ID_HASH,
    )
    start_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    end_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    metrics: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    created_by: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    __table_args__ = (
        Index("idx_ab_test_status", "status"),
        Index("idx_ab_test_created_by", "created_by"),
    )

    variants: Mapped[List[Variant]] = relationship(
        "Variant", back_populates="test", cascade="all, delete-orphan"
    )
    results: Mapped[List["ABTestResult"]] = relationship(
        "ABTestResult", back_populates="test", cascade="all, delete-orphan"
    )

    def assign_variant(
        self,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Variant]:
        """
        根据流量分配策略为用户分配变体

        Args:
            user_id: 用户ID
            session_id: 会话ID

        Returns:
            分配的变体，如果没有可用变体则返回None
        """
        if self.status != ABTestStatus.RUNNING:
            return None

        if not self.variants:
            return None

        strategy = self.traffic_split_strategy

        if strategy == TrafficSplitStrategy.USER_ID_HASH:
            if not user_id:
                return None
            return self._assign_by_hash(user_id, self.id)

        elif strategy == TrafficSplitStrategy.SESSION_ID_HASH:
            if not session_id:
                return None
            return self._assign_by_hash(session_id, self.id)

        elif strategy == TrafficSplitStrategy.RATIO:
            return self._assign_by_ratio()

        return None

    def _assign_by_hash(self, identifier: str, salt: str) -> Optional[Variant]:
        """
        基于哈希值分配变体

        Args:
            identifier: 标识符（用户ID或会话ID）
            salt: 盐值（测试ID）

        Returns:
            分配的变体
        """
        if not self.variants:
            return None

        key = f"{salt}:{identifier}"
        hash_value = int(hashlib.md5(key.encode()).hexdigest(), 16)
        bucket = hash_value % 100

        cumulative = 0
        for variant in sorted(self.variants, key=lambda v: v.id):
            cumulative += variant.traffic_percentage
            if bucket < cumulative:
                return variant

        return self.variants[-1] if self.variants else None

    def _assign_by_ratio(self) -> Optional[Variant]:
        """
        按比例随机分配变体

        Returns:
            分配的变体
        """
        if not self.variants:
            return None

        total_weight = sum(v.weight for v in self.variants)
        if total_weight <= 0:
            return None

        rand = random.uniform(0, total_weight)
        cumulative = 0

        for variant in self.variants:
            cumulative += variant.weight
            if rand <= cumulative:
                return variant

        return self.variants[-1]

    def add_metric(self, metric_type: ABTestMetricType) -> None:
        """
        添加监控指标

        Args:
            metric_type: 指标类型
        """
        if metric_type.value not in self.metrics:
            metrics_list = list(self.metrics)
            metrics_list.append(metric_type.value)
            self.metrics = metrics_list

    def remove_metric(self, metric_type: ABTestMetricType) -> None:
        """
        移除监控指标

        Args:
            metric_type: 指标类型
        """
        if metric_type.value in self.metrics:
            metrics_list = list(self.metrics)
            metrics_list.remove(metric_type.value)
            self.metrics = metrics_list

    def validate_traffic_split(self) -> bool:
        """
        验证流量分配是否合法

        Returns:
            是否合法
        """
        if not self.variants:
            return False

        total_percentage = sum(v.traffic_percentage for v in self.variants)
        return abs(total_percentage - 100.0) < 0.01


class ABTestResult(Base):
    """A/B测试结果模型"""

    __tablename__ = "ab_test_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    test_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("ab_tests.id", ondelete="CASCADE"), nullable=False
    )
    variant_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("ab_test_variants.id", ondelete="CASCADE"), nullable=False
    )
    metric_name: Mapped[str] = mapped_column(String(100), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    confidence_interval_lower: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confidence_interval_upper: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    p_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_significant: Mapped[bool] = mapped_column(Integer, nullable=False, default=0)
    recorded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_result_test_id", "test_id"),
        Index("idx_result_variant_id", "variant_id"),
        Index("idx_result_metric_name", "metric_name"),
        Index("idx_result_test_variant_metric", "test_id", "variant_id", "metric_name"),
    )

    test: Mapped[ABTest] = relationship("ABTest", back_populates="results")
    variant: Mapped[Variant] = relationship("Variant", back_populates="results")

    @property
    def confidence_interval(self) -> Optional[tuple]:
        """
        获取置信区间

        Returns:
            置信区间元组 (lower, upper)，如果没有则返回None
        """
        if self.confidence_interval_lower is None or self.confidence_interval_upper is None:
            return None
        return (self.confidence_interval_lower, self.confidence_interval_upper)

    @confidence_interval.setter
    def confidence_interval(self, interval: Optional[tuple]) -> None:
        """
        设置置信区间

        Args:
            interval: 置信区间元组 (lower, upper)
        """
        if interval is None:
            self.confidence_interval_lower = None
            self.confidence_interval_upper = None
        else:
            self.confidence_interval_lower = interval[0]
            self.confidence_interval_upper = interval[1]


METRIC_DESCRIPTIONS = {
    ABTestMetricType.CACHE_HIT_RATE: {
        "name": "缓存命中率",
        "description": "问答请求命中缓存的比例",
        "unit": "%",
        "higher_is_better": True,
    },
    ABTestMetricType.RESPONSE_TIME: {
        "name": "响应时间",
        "description": "问答请求的平均响应时间",
        "unit": "ms",
        "higher_is_better": False,
    },
    ABTestMetricType.ANSWER_QUALITY_SCORE: {
        "name": "答案质量评分",
        "description": "用户对答案质量的平均评分",
        "unit": "分",
        "higher_is_better": True,
    },
    ABTestMetricType.RETRIEVAL_ACCURACY: {
        "name": "检索准确率",
        "description": "检索结果与问题相关的比例",
        "unit": "%",
        "higher_is_better": True,
    },
}


def get_metric_description(metric_type: ABTestMetricType) -> Dict[str, Any]:
    """
    获取指标的描述信息

    Args:
        metric_type: 指标类型

    Returns:
        指标描述字典
    """
    return METRIC_DESCRIPTIONS.get(metric_type, {})
