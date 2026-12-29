"""
异常告警模块

提供系统异常告警机制，支持：
- 错误率告警（严重）
- 响应时间告警（警告）
- 缓存命中率告警（警告）
- Bad Case突增告警（警告）

特性：
- 告警抑制（避免重复告警）
- 告警日志记录
- 预留webhook通知接口
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    """告警级别"""
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


class AlertStatus(str, Enum):
    """告警状态"""
    FIRING = "firing"
    RESOLVED = "resolved"
    SUPPRESSED = "suppressed"


@dataclass
class AlertRule:
    """告警规则定义"""
    name: str
    severity: AlertSeverity
    description: str
    condition: Callable[[Dict[str, Any]], bool]
    evaluation_window: int = 300
    cooldown_seconds: int = 600
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class AlertEvent:
    """告警事件"""
    rule_name: str
    severity: AlertSeverity
    status: AlertStatus
    message: str
    timestamp: float
    labels: Dict[str, str] = field(default_factory=dict)
    value: Optional[float] = None
    threshold: Optional[float] = None


class AlertManager:
    """
    告警管理器

    负责告警规则的评估、触发、抑制和通知。
    """

    def __init__(self, cooldown_seconds: int = 600):
        """
        初始化告警管理器

        Args:
            cooldown_seconds: 默认告警冷却时间（秒）
        """
        self.default_cooldown = cooldown_seconds
        self._rules: Dict[str, AlertRule] = {}
        self._active_alerts: Dict[str, AlertEvent] = {}
        self._last_fired: Dict[str, float] = {}
        self._alert_history: List[AlertEvent] = []
        self._max_history = 1000
        self._webhook_urls: List[str] = []
        self._webhook_handler: Optional[Callable[[AlertEvent], None]] = None

        self._register_default_rules()
        logger.info("AlertManager initialized with %d default rules", len(self._rules))

    def _register_default_rules(self):
        """注册默认告警规则"""

        self.add_rule(AlertRule(
            name="high_error_rate",
            severity=AlertSeverity.CRITICAL,
            description="错误率超过5%",
            condition=lambda m: m.get("error_rate", 0.0) > 0.05,
            cooldown_seconds=600,
            labels={"category": "business", "impact": "high"},
        ))

        self.add_rule(AlertRule(
            name="high_latency",
            severity=AlertSeverity.WARNING,
            description="平均响应时间超过5秒",
            condition=lambda m: m.get("avg_latency", 0.0) > 5.0,
            cooldown_seconds=300,
            labels={"category": "performance", "impact": "medium"},
        ))

        self.add_rule(AlertRule(
            name="low_cache_hit_rate",
            severity=AlertSeverity.WARNING,
            description="缓存命中率低于20%",
            condition=lambda m: m.get("cache_hit_rate", 1.0) < 0.20,
            cooldown_seconds=600,
            labels={"category": "cache", "impact": "medium"},
        ))

        self.add_rule(AlertRule(
            name="bad_case_spike",
            severity=AlertSeverity.WARNING,
            description="Bad Case数量突增（较前一周期增长超过100%）",
            condition=lambda m: m.get("bad_case_spike_ratio", 0.0) > 1.0,
            cooldown_seconds=1800,
            labels={"category": "quality", "impact": "medium"},
        ))

    def add_rule(self, rule: AlertRule):
        """
        添加告警规则

        Args:
            rule: 告警规则
        """
        self._rules[rule.name] = rule
        logger.info("Alert rule added: %s (%s)", rule.name, rule.severity.value)

    def remove_rule(self, rule_name: str) -> bool:
        """
        移除告警规则

        Args:
            rule_name: 规则名称

        Returns:
            是否成功移除
        """
        if rule_name in self._rules:
            del self._rules[rule_name]
            logger.info("Alert rule removed: %s", rule_name)
            return True
        return False

    def evaluate(self, metrics: Dict[str, Any]) -> List[AlertEvent]:
        """
        评估所有告警规则

        Args:
            metrics: 指标数据字典

        Returns:
            新触发的告警事件列表
        """
        triggered: List[AlertEvent] = []
        now = time.time()

        for rule_name, rule in self._rules.items():
            try:
                is_firing = rule.condition(metrics)
                was_active = rule_name in self._active_alerts

                if is_firing:
                    if not was_active:
                        if self._is_in_cooldown(rule_name, now):
                            logger.debug("Alert %s suppressed by cooldown", rule_name)
                            continue

                        event = self._create_alert_event(rule, metrics, AlertStatus.FIRING)
                        self._active_alerts[rule_name] = event
                        self._last_fired[rule_name] = now
                        self._record_alert(event)
                        triggered.append(event)

                        self._dispatch_alert(event)

                        logger.warning(
                            "ALERT FIRING [%s]: %s - %s",
                            rule.severity.value.upper(),
                            rule.name,
                            rule.description,
                        )
                    else:
                        logger.debug("Alert %s still firing", rule_name)
                else:
                    if was_active:
                        event = self._create_alert_event(rule, metrics, AlertStatus.RESOLVED)
                        del self._active_alerts[rule_name]
                        self._record_alert(event)
                        triggered.append(event)

                        self._dispatch_alert(event)

                        logger.info(
                            "ALERT RESOLVED [%s]: %s",
                            rule.severity.value.upper(),
                            rule.name,
                        )
            except Exception as e:
                logger.error("Error evaluating alert rule %s: %s", rule_name, e)

        return triggered

    def _is_in_cooldown(self, rule_name: str, now: float) -> bool:
        """
        检查告警是否在冷却期内

        Args:
            rule_name: 规则名称
            now: 当前时间戳

        Returns:
            是否在冷却期内
        """
        if rule_name not in self._last_fired:
            return False

        rule = self._rules.get(rule_name)
        cooldown = rule.cooldown_seconds if rule else self.default_cooldown
        return (now - self._last_fired[rule_name]) < cooldown

    def _create_alert_event(self, rule: AlertRule, metrics: Dict[str, Any],
                            status: AlertStatus) -> AlertEvent:
        """
        创建告警事件

        Args:
            rule: 告警规则
            metrics: 指标数据
            status: 告警状态

        Returns:
            告警事件
        """
        value = None
        threshold = None

        if rule.name == "high_error_rate":
            value = metrics.get("error_rate")
            threshold = 0.05
        elif rule.name == "high_latency":
            value = metrics.get("avg_latency")
            threshold = 5.0
        elif rule.name == "low_cache_hit_rate":
            value = metrics.get("cache_hit_rate")
            threshold = 0.20
        elif rule.name == "bad_case_spike":
            value = metrics.get("bad_case_spike_ratio")
            threshold = 1.0

        message = self._build_message(rule, status, value, threshold)

        return AlertEvent(
            rule_name=rule.name,
            severity=rule.severity,
            status=status,
            message=message,
            timestamp=time.time(),
            labels=dict(rule.labels),
            value=value,
            threshold=threshold,
        )

    def _build_message(self, rule: AlertRule, status: AlertStatus,
                       value: Optional[float], threshold: Optional[float]) -> str:
        """
        构建告警消息

        Args:
            rule: 告警规则
            status: 告警状态
            value: 当前值
            threshold: 阈值

        Returns:
            告警消息
        """
        status_text = "触发" if status == AlertStatus.FIRING else "已恢复"
        msg = f"[{status_text}] {rule.description}"

        if value is not None and threshold is not None:
            if rule.name == "high_error_rate":
                msg += f" (当前: {value*100:.2f}%, 阈值: {threshold*100:.0f}%)"
            elif rule.name == "high_latency":
                msg += f" (当前: {value:.2f}s, 阈值: {threshold:.0f}s)"
            elif rule.name == "low_cache_hit_rate":
                msg += f" (当前: {value*100:.2f}%, 阈值: {threshold*100:.0f}%)"
            elif rule.name == "bad_case_spike":
                msg += f" (增长率: {value*100:.0f}%, 阈值: {threshold*100:.0f}%)"

        return msg

    def _record_alert(self, event: AlertEvent):
        """
        记录告警到历史

        Args:
            event: 告警事件
        """
        self._alert_history.append(event)

        if len(self._alert_history) > self._max_history:
            self._alert_history = self._alert_history[-self._max_history:]

        if event.status == AlertStatus.FIRING:
            if event.severity == AlertSeverity.CRITICAL:
                logger.critical(
                    "ALERT CRITICAL: %s | value=%s threshold=%s",
                    event.rule_name, event.value, event.threshold,
                )
            elif event.severity == AlertSeverity.WARNING:
                logger.warning(
                    "ALERT WARNING: %s | value=%s threshold=%s",
                    event.rule_name, event.value, event.threshold,
                )
            else:
                logger.info(
                    "ALERT INFO: %s | value=%s threshold=%s",
                    event.rule_name, event.value, event.threshold,
                )

    def _dispatch_alert(self, event: AlertEvent):
        """
        分发告警通知

        Args:
            event: 告警事件
        """
        if self._webhook_handler:
            try:
                self._webhook_handler(event)
            except Exception as e:
                logger.error("Error in webhook handler: %s", e)

        if self._webhook_urls:
            for url in self._webhook_urls:
                try:
                    self._send_webhook(url, event)
                except Exception as e:
                    logger.error("Failed to send webhook to %s: %s", url, e)

    def _send_webhook(self, url: str, event: AlertEvent):
        """
        发送Webhook通知（预留接口）

        Args:
            url: Webhook URL
            event: 告警事件
        """
        logger.debug("Would send webhook to %s: %s", url, event.rule_name)

    def set_webhook_handler(self, handler: Callable[[AlertEvent], None]):
        """
        设置自定义Webhook处理器

        Args:
            handler: 处理函数，接收AlertEvent参数
        """
        self._webhook_handler = handler
        logger.info("Custom webhook handler set")

    def add_webhook_url(self, url: str):
        """
        添加Webhook URL

        Args:
            url: Webhook URL
        """
        if url not in self._webhook_urls:
            self._webhook_urls.append(url)
            logger.info("Webhook URL added: %s", url)

    def remove_webhook_url(self, url: str) -> bool:
        """
        移除Webhook URL

        Args:
            url: Webhook URL

        Returns:
            是否成功移除
        """
        if url in self._webhook_urls:
            self._webhook_urls.remove(url)
            logger.info("Webhook URL removed: %s", url)
            return True
        return False

    def get_active_alerts(self) -> List[AlertEvent]:
        """
        获取当前活跃的告警

        Returns:
            活跃告警列表
        """
        return list(self._active_alerts.values())

    def get_alert_history(self, limit: int = 100) -> List[AlertEvent]:
        """
        获取告警历史

        Args:
            limit: 返回数量限制

        Returns:
            告警历史列表（最新的在前）
        """
        return list(reversed(self._alert_history[-limit:]))

    def get_rules(self) -> List[Dict[str, Any]]:
        """
        获取所有告警规则信息

        Returns:
            规则信息列表
        """
        return [
            {
                "name": rule.name,
                "severity": rule.severity.value,
                "description": rule.description,
                "cooldown_seconds": rule.cooldown_seconds,
                "labels": rule.labels,
                "active": rule.name in self._active_alerts,
            }
            for rule in self._rules.values()
        ]

    def evaluate_from_metrics_collector(self, collector) -> List[AlertEvent]:
        """
        从MetricsCollector评估告警

        Args:
            collector: MetricsCollector实例

        Returns:
            触发的告警事件列表
        """
        summary = collector.get_metrics_summary()
        metrics = self._extract_alert_metrics(summary)
        return self.evaluate(metrics)

    def _extract_alert_metrics(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        """
        从指标摘要中提取告警所需的指标

        Args:
            summary: 指标摘要

        Returns:
            告警指标字典
        """
        business = summary.get("business", {})
        cache = summary.get("cache", {})
        quality = summary.get("quality", {})

        error_rate = business.get("qa_error_rate", 0.0)
        avg_latency = business.get("qa_latency_avg_seconds", 0.0)
        cache_hit_rate = cache.get("qa_cache_hit_rate", 0.0)
        bad_case_count = quality.get("bad_case_count", 0)

        bad_case_spike_ratio = 0.0
        if "bad_case_history" in quality:
            history = quality["bad_case_history"]
            if len(history) >= 2:
                prev = history[-2] if isinstance(history[-2], (int, float)) else 0
                curr = history[-1] if isinstance(history[-1], (int, float)) else 0
                if prev > 0:
                    bad_case_spike_ratio = (curr - prev) / prev

        return {
            "error_rate": error_rate,
            "avg_latency": avg_latency,
            "cache_hit_rate": cache_hit_rate,
            "bad_case_count": bad_case_count,
            "bad_case_spike_ratio": bad_case_spike_ratio,
            "total_requests": business.get("qa_requests_total", 0),
            "total_errors": business.get("qa_error_total", 0),
        }

    def clear_history(self):
        """清空告警历史"""
        self._alert_history.clear()
        logger.info("Alert history cleared")

    def reset_all(self):
        """重置所有告警状态"""
        self._active_alerts.clear()
        self._last_fired.clear()
        self._alert_history.clear()
        logger.info("All alert state reset")


# ==================== 全局实例 ====================

_alert_manager: Optional[AlertManager] = None


def get_alert_manager() -> AlertManager:
    """
    获取全局告警管理器单例

    Returns:
        AlertManager实例
    """
    global _alert_manager
    if _alert_manager is None:
        _alert_manager = AlertManager()
    return _alert_manager


def reset_alert_manager():
    """重置全局告警管理器（主要用于测试）"""
    global _alert_manager
    _alert_manager = None
