"""
A/B测试流量路由器

实现流量分配策略、变体分配记录、白名单功能等。
"""

import hashlib
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .models import ABTest, ABTestStatus, TrafficSplitStrategy, Variant


@dataclass
class AssignmentRecord:
    """分配记录"""

    variant_id: str
    assigned_at: float
    test_id: str


class AssignmentCache:
    """
    分配记录缓存

    使用内存缓存存储用户/会话的变体分配记录，
    防止同一用户/会话被重新分配。
    生产环境可替换为Redis实现。
    """

    def __init__(self, ttl: int = 86400):
        """
        初始化分配缓存

        Args:
            ttl: 缓存过期时间（秒），默认24小时
        """
        self._cache: Dict[str, AssignmentRecord] = {}
        self._ttl = ttl

    def _make_key(self, test_id: str, identifier_type: str, identifier: str) -> str:
        """
        生成缓存键

        Args:
            test_id: 测试ID
            identifier_type: 标识符类型（user_id或session_id）
            identifier: 标识符值

        Returns:
            缓存键
        """
        return f"{test_id}:{identifier_type}:{identifier}"

    def get(
        self, test_id: str, identifier_type: str, identifier: str
    ) -> Optional[AssignmentRecord]:
        """
        获取分配记录

        Args:
            test_id: 测试ID
            identifier_type: 标识符类型
            identifier: 标识符值

        Returns:
            分配记录，如果不存在或已过期则返回None
        """
        key = self._make_key(test_id, identifier_type, identifier)
        record = self._cache.get(key)
        if record is None:
            return None
        if time.time() - record.assigned_at > self._ttl:
            del self._cache[key]
            return None
        return record

    def set(
        self,
        test_id: str,
        identifier_type: str,
        identifier: str,
        variant_id: str,
    ) -> None:
        """
        设置分配记录

        Args:
            test_id: 测试ID
            identifier_type: 标识符类型
            identifier: 标识符值
            variant_id: 变体ID
        """
        key = self._make_key(test_id, identifier_type, identifier)
        self._cache[key] = AssignmentRecord(
            variant_id=variant_id,
            assigned_at=time.time(),
            test_id=test_id,
        )

    def clear(self, test_id: Optional[str] = None) -> None:
        """
        清除缓存

        Args:
            test_id: 如果指定，只清除该测试的缓存；否则清除全部
        """
        if test_id is None:
            self._cache.clear()
        else:
            keys_to_delete = [
                key for key in self._cache if key.startswith(f"{test_id}:")
            ]
            for key in keys_to_delete:
                del self._cache[key]

    def size(self) -> int:
        """获取缓存大小"""
        return len(self._cache)


class TrafficRouter:
    """
    流量路由器

    负责根据A/B测试配置和流量分配策略，
    将用户/会话分配到不同的测试变体。
    """

    def __init__(self, assignment_cache: Optional[AssignmentCache] = None):
        """
        初始化流量路由器

        Args:
            assignment_cache: 分配记录缓存，不传则使用默认内存缓存
        """
        self._assignment_cache = assignment_cache or AssignmentCache()
        self._whitelists: Dict[str, Dict[str, str]] = {}

    @property
    def assignment_cache(self) -> AssignmentCache:
        """获取分配缓存"""
        return self._assignment_cache

    def set_whitelist(self, test_id: str, user_id: str, variant_id: str) -> None:
        """
        设置白名单：指定用户强制进入特定变体

        Args:
            test_id: 测试ID
            user_id: 用户ID
            variant_id: 变体ID
        """
        if test_id not in self._whitelists:
            self._whitelists[test_id] = {}
        self._whitelists[test_id][user_id] = variant_id

    def remove_whitelist(self, test_id: str, user_id: str) -> None:
        """
        移除白名单

        Args:
            test_id: 测试ID
            user_id: 用户ID
        """
        if test_id in self._whitelists:
            self._whitelists[test_id].pop(user_id, None)

    def get_whitelist_variant(
        self, test_id: str, user_id: Optional[str]
    ) -> Optional[str]:
        """
        获取白名单中的变体ID

        Args:
            test_id: 测试ID
            user_id: 用户ID

        Returns:
            白名单变体ID，如果不在白名单中则返回None
        """
        if not user_id:
            return None
        test_whitelist = self._whitelists.get(test_id, {})
        return test_whitelist.get(user_id)

    def assign_variant(
        self,
        test: ABTest,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Variant]:
        """
        根据策略分配变体

        Args:
            test: A/B测试对象
            user_id: 用户ID
            session_id: 会话ID

        Returns:
            分配的变体，如果测试未运行或无可用变体则返回None
        """
        if test.status != ABTestStatus.RUNNING:
            return None

        if not test.variants:
            return None

        if not test.validate_traffic_split():
            return None

        whitelist_variant_id = self.get_whitelist_variant(test.id, user_id)
        if whitelist_variant_id:
            for variant in test.variants:
                if variant.id == whitelist_variant_id:
                    return variant

        strategy = test.traffic_split_strategy

        if strategy == TrafficSplitStrategy.USER_ID_HASH:
            return self._assign_by_user_id_hash(test, user_id)

        elif strategy == TrafficSplitStrategy.SESSION_ID_HASH:
            return self._assign_by_session_id_hash(test, session_id)

        elif strategy == TrafficSplitStrategy.RATIO:
            return self._assign_by_ratio(test)

        return None

    def _assign_by_user_id_hash(
        self, test: ABTest, user_id: Optional[str]
    ) -> Optional[Variant]:
        """
        基于用户ID哈希分配变体

        Args:
            test: A/B测试对象
            user_id: 用户ID

        Returns:
            分配的变体
        """
        if not user_id:
            return None

        cached = self._assignment_cache.get(test.id, "user_id", user_id)
        if cached:
            for variant in test.variants:
                if variant.id == cached.variant_id:
                    return variant

        variant = self._hash_assign(test, user_id)
        if variant:
            self._assignment_cache.set(test.id, "user_id", user_id, variant.id)

        return variant

    def _assign_by_session_id_hash(
        self, test: ABTest, session_id: Optional[str]
    ) -> Optional[Variant]:
        """
        基于会话ID哈希分配变体

        Args:
            test: A/B测试对象
            session_id: 会话ID

        Returns:
            分配的变体
        """
        if not session_id:
            return None

        cached = self._assignment_cache.get(test.id, "session_id", session_id)
        if cached:
            for variant in test.variants:
                if variant.id == cached.variant_id:
                    return variant

        variant = self._hash_assign(test, session_id)
        if variant:
            self._assignment_cache.set(test.id, "session_id", session_id, variant.id)

        return variant

    def _hash_assign(self, test: ABTest, identifier: str) -> Optional[Variant]:
        """
        基于哈希值分配变体

        使用MD5哈希算法，将哈希值映射到0-100范围，
        根据变体的流量百分比进行分配。

        Args:
            test: A/B测试对象
            identifier: 标识符（用户ID或会话ID）

        Returns:
            分配的变体
        """
        if not test.variants:
            return None

        key = f"{test.id}:{identifier}"
        hash_value = int(hashlib.md5(key.encode()).hexdigest(), 16)
        bucket = hash_value % 10000
        percentage = bucket / 100.0

        cumulative = 0.0
        sorted_variants = sorted(test.variants, key=lambda v: v.id)
        for variant in sorted_variants:
            cumulative += variant.traffic_percentage
            if percentage < cumulative:
                return variant

        return sorted_variants[-1] if sorted_variants else None

    def _assign_by_ratio(self, test: ABTest) -> Optional[Variant]:
        """
        按比例随机分配变体

        每次请求独立分配，不保证同一用户/会话始终进入同一变体。

        Args:
            test: A/B测试对象

        Returns:
            分配的变体
        """
        if not test.variants:
            return None

        total_weight = sum(v.weight for v in test.variants)
        if total_weight <= 0:
            return None

        rand = random.uniform(0, total_weight)
        cumulative = 0.0

        for variant in test.variants:
            cumulative += variant.weight
            if rand <= cumulative:
                return variant

        return test.variants[-1]

    def get_assignment_stats(self, test: ABTest) -> Dict[str, int]:
        """
        获取测试的分配统计

        Args:
            test: A/B测试对象

        Returns:
            各变体的分配次数字典
        """
        stats = {variant.id: 0 for variant in test.variants}
        for record in self._assignment_cache._cache.values():
            if record.test_id == test.id and record.variant_id in stats:
                stats[record.variant_id] += 1
        return stats

    def clear_assignments(self, test_id: Optional[str] = None) -> None:
        """
        清除分配记录

        Args:
            test_id: 如果指定，只清除该测试的分配记录；否则清除全部
        """
        self._assignment_cache.clear(test_id)
