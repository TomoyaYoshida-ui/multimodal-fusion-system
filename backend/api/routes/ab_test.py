"""
A/B测试 API 路由

提供A/B测试结果查询和对比分析接口。
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from fastapi.responses import StreamingResponse
import io

from services.ab_testing.analytics import (
    ABTestAnalytics,
    ABTestComparisonResult,
    StatisticalTestResult,
    VariantMetricStats,
    get_ab_test_analytics,
)
from services.ab_testing.rollout import (
    RolloutManager,
    RolloutPhase,
    RolloutPlan,
    RolloutStatus,
    get_rollout_manager,
)
from services.ab_testing.visualization import (
    ABTestVisualization,
    get_ab_test_visualization,
)

logger = logging.getLogger(__name__)

router = APIRouter()


class VariantMetricsResponse(BaseModel):
    """变体指标响应"""

    test_id: str
    variant_id: str
    metrics: Dict[str, Dict[str, Any]]


class VariantStatsSchema(BaseModel):
    """变体统计信息"""

    sample_size: int
    mean: float
    std_dev: float
    std_error: float
    confidence_interval: List[float]
    min_value: float
    max_value: float


class TestResultResponse(BaseModel):
    """测试结果响应"""

    test_id: str
    variants: Dict[str, Dict[str, VariantStatsSchema]]
    generated_at: float


class StatisticalTestResultSchema(BaseModel):
    """统计检验结果"""

    metric_name: str
    variant_a_id: str
    variant_b_id: str
    mean_a: float
    mean_b: float
    mean_diff: float
    relative_change: float
    std_dev_a: float
    std_dev_b: float
    sample_size_a: int
    sample_size_b: int
    t_statistic: float
    p_value: float
    degrees_of_freedom: float
    cohens_d: float
    is_statistically_significant: bool
    is_practically_significant: bool
    confidence_level: float
    confidence_interval_diff: List[float]
    winner: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class ComparisonResponse(BaseModel):
    """对比分析响应"""

    test_id: str
    metrics: Dict[str, List[StatisticalTestResultSchema]]
    overall_winner: Optional[str] = None
    is_conclusive: bool
    sample_size_warnings: List[str] = Field(default_factory=list)
    generated_at: float


class CollectMetricRequest(BaseModel):
    """收集指标请求"""

    variant_id: str = Field(..., min_length=1, description="变体ID")
    metric_name: str = Field(..., min_length=1, description="指标名称")
    value: float = Field(..., description="指标值")


def get_analytics_dep() -> ABTestAnalytics:
    """获取A/B测试分析器实例"""
    return get_ab_test_analytics()


def get_rollout_dep() -> RolloutManager:
    """获取灰度发布管理器实例"""
    return get_rollout_manager()


class StartRolloutRequest(BaseModel):
    """开始灰度发布请求"""

    variant_id: str = Field(..., min_length=1, description="变体ID")
    initial_traffic: float = Field(0.1, ge=0.01, le=1.0, description="初始流量比例")
    error_rate_threshold: float = Field(0.05, ge=0.0, le=1.0, description="错误率阈值")
    response_time_degradation_threshold: float = Field(
        0.2, ge=0.0, le=2.0, description="响应时间劣化阈值"
    )
    quality_score_drop_threshold: float = Field(
        0.1, ge=0.0, le=1.0, description="质量分下降阈值"
    )
    min_sample_size: int = Field(100, ge=10, description="最小样本量")


class IncreaseTrafficRequest(BaseModel):
    """增加流量请求"""

    new_traffic_percent: float = Field(..., gt=0, le=100, description="新的流量百分比")


class PauseRolloutRequest(BaseModel):
    """暂停灰度发布请求"""

    reason: Optional[str] = Field(None, description="暂停原因")


class RollbackRolloutRequest(BaseModel):
    """回滚请求"""

    reason: Optional[str] = Field(None, description="回滚原因")


class RolloutStatusResponse(BaseModel):
    """灰度发布状态响应"""

    id: str
    test_id: str
    variant_id: str
    status: RolloutStatus
    current_traffic_percent: float
    current_phase: Optional[RolloutPhase]
    phase_start_time: Optional[float]
    created_at: float
    started_at: Optional[float]
    completed_at: Optional[float]
    rolled_back_at: Optional[float]
    pause_reason: Optional[str]
    rollback_reason: Optional[str]
    error_rate_threshold: float
    response_time_degradation_threshold: float
    quality_score_drop_threshold: float
    min_sample_size: int
    history: List[Dict[str, Any]]


def _rollout_to_response(plan: RolloutPlan) -> RolloutStatusResponse:
    """将灰度发布计划转换为响应"""
    return RolloutStatusResponse(
        id=plan.id,
        test_id=plan.test_id,
        variant_id=plan.variant_id,
        status=plan.status,
        current_traffic_percent=plan.current_traffic_percent,
        current_phase=plan.current_phase,
        phase_start_time=plan.phase_start_time,
        created_at=plan.created_at,
        started_at=plan.started_at,
        completed_at=plan.completed_at,
        rolled_back_at=plan.rolled_back_at,
        pause_reason=plan.pause_reason,
        rollback_reason=plan.rollback_reason,
        error_rate_threshold=plan.error_rate_threshold,
        response_time_degradation_threshold=plan.response_time_degradation_threshold,
        quality_score_drop_threshold=plan.quality_score_drop_threshold,
        min_sample_size=plan.min_sample_size,
        history=plan.history,
    )


@router.post(
    "/{test_id}/rollout/start",
    response_model=RolloutStatusResponse,
    summary="开始灰度发布",
    description="为指定测试创建并开始灰度发布计划",
)
async def start_rollout(
    test_id: str,
    request: StartRolloutRequest,
    rollout_manager: RolloutManager = Depends(get_rollout_dep),
):
    """
    开始灰度发布

    - test_id: 测试ID
    - variant_id: 变体ID
    - initial_traffic: 初始流量比例（0-1）
    """
    try:
        existing = rollout_manager.get_rollout_by_test(test_id)
        if existing:
            if existing.status == RolloutStatus.NOT_STARTED:
                plan = rollout_manager.start_rollout(existing.id)
            else:
                plan = existing
        else:
            plan = rollout_manager.create_rollout(
                test_id=test_id,
                variant_id=request.variant_id,
                initial_traffic=request.initial_traffic,
                error_rate_threshold=request.error_rate_threshold,
                response_time_degradation_threshold=request.response_time_degradation_threshold,
                quality_score_drop_threshold=request.quality_score_drop_threshold,
                min_sample_size=request.min_sample_size,
            )
            plan = rollout_manager.start_rollout(plan.id)

        return _rollout_to_response(plan)
    except ValueError as e:
        from api.exceptions import ValidationError
        raise ValidationError(str(e))
    except Exception as e:
        logger.error(f"Failed to start rollout for {test_id}: {e}", exc_info=True)
        raise


@router.post(
    "/{test_id}/rollout/increase",
    response_model=RolloutStatusResponse,
    summary="增加流量",
    description="增加灰度发布的流量比例",
)
async def increase_rollout_traffic(
    test_id: str,
    request: IncreaseTrafficRequest,
    rollout_manager: RolloutManager = Depends(get_rollout_dep),
):
    """
    增加灰度发布流量

    - test_id: 测试ID
    - new_traffic_percent: 新的流量百分比（0-100）
    """
    try:
        plan = rollout_manager.get_rollout_by_test(test_id)
        if plan is None:
            from api.exceptions import NotFoundError
            raise NotFoundError(f"Rollout not found for test {test_id}")

        updated = rollout_manager.increase_traffic(plan.id, request.new_traffic_percent)
        return _rollout_to_response(updated)
    except ValueError as e:
        from api.exceptions import ValidationError
        raise ValidationError(str(e))
    except Exception as e:
        logger.error(f"Failed to increase rollout traffic for {test_id}: {e}", exc_info=True)
        raise


@router.post(
    "/{test_id}/rollout/pause",
    response_model=RolloutStatusResponse,
    summary="暂停灰度发布",
    description="暂停正在进行的灰度发布",
)
async def pause_rollout(
    test_id: str,
    request: PauseRolloutRequest = PauseRolloutRequest(),
    rollout_manager: RolloutManager = Depends(get_rollout_dep),
):
    """
    暂停灰度发布

    - test_id: 测试ID
    - reason: 暂停原因（可选）
    """
    try:
        plan = rollout_manager.get_rollout_by_test(test_id)
        if plan is None:
            from api.exceptions import NotFoundError
            raise NotFoundError(f"Rollout not found for test {test_id}")

        updated = rollout_manager.pause_rollout(plan.id, reason=request.reason)
        return _rollout_to_response(updated)
    except ValueError as e:
        from api.exceptions import ValidationError
        raise ValidationError(str(e))
    except Exception as e:
        logger.error(f"Failed to pause rollout for {test_id}: {e}", exc_info=True)
        raise


@router.post(
    "/{test_id}/rollout/resume",
    response_model=RolloutStatusResponse,
    summary="恢复灰度发布",
    description="恢复已暂停的灰度发布",
)
async def resume_rollout(
    test_id: str,
    rollout_manager: RolloutManager = Depends(get_rollout_dep),
):
    """
    恢复灰度发布

    - test_id: 测试ID
    """
    try:
        plan = rollout_manager.get_rollout_by_test(test_id)
        if plan is None:
            from api.exceptions import NotFoundError
            raise NotFoundError(f"Rollout not found for test {test_id}")

        updated = rollout_manager.resume_rollout(plan.id)
        return _rollout_to_response(updated)
    except ValueError as e:
        from api.exceptions import ValidationError
        raise ValidationError(str(e))
    except Exception as e:
        logger.error(f"Failed to resume rollout for {test_id}: {e}", exc_info=True)
        raise


@router.post(
    "/{test_id}/rollout/full",
    response_model=RolloutStatusResponse,
    summary="全量发布",
    description="将灰度发布直接推进到全量",
)
async def full_rollout(
    test_id: str,
    rollout_manager: RolloutManager = Depends(get_rollout_dep),
):
    """
    全量发布

    - test_id: 测试ID
    """
    try:
        plan = rollout_manager.get_rollout_by_test(test_id)
        if plan is None:
            from api.exceptions import NotFoundError
            raise NotFoundError(f"Rollout not found for test {test_id}")

        updated = rollout_manager.rollout_full(plan.id)
        return _rollout_to_response(updated)
    except ValueError as e:
        from api.exceptions import ValidationError
        raise ValidationError(str(e))
    except Exception as e:
        logger.error(f"Failed to full rollout for {test_id}: {e}", exc_info=True)
        raise


@router.post(
    "/{test_id}/rollout/rollback",
    response_model=RolloutStatusResponse,
    summary="回滚",
    description="回滚灰度发布，将流量降为0",
)
async def rollback_rollout(
    test_id: str,
    request: RollbackRolloutRequest = RollbackRolloutRequest(),
    rollout_manager: RolloutManager = Depends(get_rollout_dep),
):
    """
    回滚灰度发布

    - test_id: 测试ID
    - reason: 回滚原因（可选）
    """
    try:
        plan = rollout_manager.get_rollout_by_test(test_id)
        if plan is None:
            from api.exceptions import NotFoundError
            raise NotFoundError(f"Rollout not found for test {test_id}")

        updated = rollout_manager.rollback(plan.id, reason=request.reason)
        return _rollout_to_response(updated)
    except ValueError as e:
        from api.exceptions import ValidationError
        raise ValidationError(str(e))
    except Exception as e:
        logger.error(f"Failed to rollback rollout for {test_id}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/rollout/status",
    response_model=RolloutStatusResponse,
    summary="状态查询",
    description="查询灰度发布的当前状态",
)
async def get_rollout_status(
    test_id: str,
    rollout_manager: RolloutManager = Depends(get_rollout_dep),
):
    """
    查询灰度发布状态

    - test_id: 测试ID
    """
    try:
        plan = rollout_manager.get_rollout_by_test(test_id)
        if plan is None:
            from api.exceptions import NotFoundError
            raise NotFoundError(f"Rollout not found for test {test_id}")

        return _rollout_to_response(plan)
    except Exception as e:
        logger.error(f"Failed to get rollout status for {test_id}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/results",
    response_model=TestResultResponse,
    summary="获取测试结果",
    description="获取A/B测试中所有变体的指标统计结果",
)
async def get_test_results(
    test_id: str,
    analytics: ABTestAnalytics = Depends(get_analytics_dep),
):
    """
    获取测试结果

    - test_id: 测试ID

    返回所有变体的各指标统计信息，包括均值、标准差、置信区间等。
    """
    try:
        variant_ids = analytics.store.get_variant_ids(test_id)

        variants_data: Dict[str, Dict[str, VariantStatsSchema]] = {}

        for variant_id in variant_ids:
            metrics = analytics.get_variant_metrics(test_id, variant_id)
            metrics_dict: Dict[str, VariantStatsSchema] = {}
            for metric_name, stats in metrics.items():
                metrics_dict[metric_name] = VariantStatsSchema(
                    sample_size=stats.sample_size,
                    mean=stats.mean,
                    std_dev=stats.std_dev,
                    std_error=stats.std_error,
                    confidence_interval=[
                        stats.confidence_interval[0],
                        stats.confidence_interval[1],
                    ],
                    min_value=stats.min_value,
                    max_value=stats.max_value,
                )
            variants_data[variant_id] = metrics_dict

        import time
        return TestResultResponse(
            test_id=test_id,
            variants=variants_data,
            generated_at=time.time(),
        )
    except Exception as e:
        logger.error(f"Failed to get test results for {test_id}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/compare",
    response_model=ComparisonResponse,
    summary="变体对比分析",
    description="对比A/B测试中所有变体的效果，进行统计显著性检验",
)
async def compare_variants(
    test_id: str,
    analytics: ABTestAnalytics = Depends(get_analytics_dep),
):
    """
    变体对比分析

    - test_id: 测试ID

    返回变体间的统计对比结果，包括：
    - t检验结果（t统计量、p值）
    - 效应量（Cohen's d）
    - 置信区间
    - 统计显著性判断
    - 实际显著性判断
    - 胜出变体判定
    - 样本量不足警告
    """
    try:
        result = analytics.compare_variants(test_id)

        metrics_dict: Dict[str, List[StatisticalTestResultSchema]] = {}
        for metric_name, test_results in result.metrics.items():
            test_result_list = []
            for tr in test_results:
                test_result_list.append(
                    StatisticalTestResultSchema(
                        metric_name=tr.metric_name,
                        variant_a_id=tr.variant_a_id,
                        variant_b_id=tr.variant_b_id,
                        mean_a=tr.mean_a,
                        mean_b=tr.mean_b,
                        mean_diff=tr.mean_diff,
                        relative_change=tr.relative_change,
                        std_dev_a=tr.std_dev_a,
                        std_dev_b=tr.std_dev_b,
                        sample_size_a=tr.sample_size_a,
                        sample_size_b=tr.sample_size_b,
                        t_statistic=tr.t_statistic,
                        p_value=tr.p_value,
                        degrees_of_freedom=tr.degrees_of_freedom,
                        cohens_d=tr.cohens_d,
                        is_statistically_significant=tr.is_statistically_significant,
                        is_practically_significant=tr.is_practically_significant,
                        confidence_level=tr.confidence_level,
                        confidence_interval_diff=[
                            tr.confidence_interval_diff[0],
                            tr.confidence_interval_diff[1],
                        ],
                        winner=tr.winner,
                        warnings=tr.warnings,
                    )
                )
            metrics_dict[metric_name] = test_result_list

        return ComparisonResponse(
            test_id=result.test_id,
            metrics=metrics_dict,
            overall_winner=result.overall_winner,
            is_conclusive=result.is_conclusive,
            sample_size_warnings=result.sample_size_warnings,
            generated_at=result.generated_at,
        )
    except Exception as e:
        logger.error(f"Failed to compare variants for {test_id}: {e}", exc_info=True)
        raise


@router.post(
    "/{test_id}/metrics",
    summary="收集指标数据",
    description="为指定测试的变体收集指标数据点",
)
async def collect_metric(
    test_id: str,
    request: CollectMetricRequest,
    analytics: ABTestAnalytics = Depends(get_analytics_dep),
):
    """
    收集指标数据

    - test_id: 测试ID
    - variant_id: 变体ID
    - metric_name: 指标名称
    - value: 指标值
    """
    try:
        data_point = analytics.collect_metric(
            test_id=test_id,
            variant_id=request.variant_id,
            metric_name=request.metric_name,
            value=request.value,
        )
        return {
            "id": data_point.id,
            "test_id": data_point.test_id,
            "variant_id": data_point.variant_id,
            "metric_name": data_point.metric_name,
            "value": data_point.value,
            "timestamp": data_point.timestamp,
        }
    except Exception as e:
        logger.error(f"Failed to collect metric for {test_id}: {e}", exc_info=True)
        raise


def get_visualization_dep() -> ABTestVisualization:
    """获取A/B测试可视化实例"""
    return get_ab_test_visualization()


@router.get(
    "/{test_id}/visualization/overview",
    summary="总览可视化",
    description="获取A/B测试总览图表数据，包含所有指标的对比",
)
async def get_visualization_overview(
    test_id: str,
    visualization: ABTestVisualization = Depends(get_visualization_dep),
):
    """
    总览可视化

    - test_id: 测试ID

    返回总览图表数据（ECharts兼容格式），包含：
    - 所有指标的柱状对比
    - 显著性标记
    - 总体胜出变体
    - 测试结论状态
    """
    try:
        chart_data = visualization.get_overview_chart(test_id)
        return chart_data
    except Exception as e:
        logger.error(f"Failed to get overview chart for {test_id}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/visualization/metric/{metric_name}",
    summary="指标对比图",
    description="获取指定指标的对比图表数据（柱状图）",
)
async def get_metric_comparison_chart(
    test_id: str,
    metric_name: str,
    visualization: ABTestVisualization = Depends(get_visualization_dep),
):
    """
    指标对比图

    - test_id: 测试ID
    - metric_name: 指标名称

    返回指标对比图表数据（ECharts兼容格式），包含：
    - 各变体的均值柱状图
    - 置信区间误差棒
    - 显著性标记（* 表示p<0.05）
    - 统计检验详细信息
    """
    try:
        chart_data = visualization.get_metric_comparison_chart(test_id, metric_name)
        return chart_data
    except Exception as e:
        logger.error(f"Failed to get metric comparison chart for {test_id}/{metric_name}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/visualization/trend/{metric_name}",
    summary="趋势图",
    description="获取指定指标的趋势图表数据（折线图）",
)
async def get_trend_chart(
    test_id: str,
    metric_name: str,
    days: int = Query(7, ge=1, le=90, description="天数，默认7天"),
    visualization: ABTestVisualization = Depends(get_visualization_dep),
):
    """
    趋势图

    - test_id: 测试ID
    - metric_name: 指标名称
    - days: 天数（1-90），默认7天

    返回趋势图表数据（ECharts兼容格式），包含：
    - 各变体的日均值折线
    - 日期范围
    """
    try:
        chart_data = visualization.get_trend_chart(test_id, metric_name, days=days)
        return chart_data
    except Exception as e:
        logger.error(f"Failed to get trend chart for {test_id}/{metric_name}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/visualization/confidence/{metric_name}",
    summary="置信区间图",
    description="获取指定指标的置信区间图表数据",
)
async def get_confidence_interval_chart(
    test_id: str,
    metric_name: str,
    visualization: ABTestVisualization = Depends(get_visualization_dep),
):
    """
    置信区间图

    - test_id: 测试ID
    - metric_name: 指标名称

    返回置信区间图表数据（ECharts兼容格式），包含：
    - 各变体的均值点
    - 95%置信区间误差棒
    - 均值差的置信区间
    - 是否包含零（是否显著）
    """
    try:
        chart_data = visualization.get_confidence_interval_chart(test_id, metric_name)
        return chart_data
    except Exception as e:
        logger.error(f"Failed to get confidence interval chart for {test_id}/{metric_name}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/visualization/distribution/{metric_name}",
    summary="分布图",
    description="获取指定指标的分布图表数据（直方图）",
)
async def get_distribution_chart(
    test_id: str,
    metric_name: str,
    bins: int = Query(20, ge=5, le=100, description="分箱数，默认20"),
    visualization: ABTestVisualization = Depends(get_visualization_dep),
):
    """
    分布图

    - test_id: 测试ID
    - metric_name: 指标名称
    - bins: 分箱数（5-100），默认20

    返回分布图表数据（ECharts兼容格式），包含：
    - 各变体的直方图
    - 描述性统计（均值、标准差、中位数等）
    """
    try:
        chart_data = visualization.get_distribution_chart(test_id, metric_name, bins=bins)
        return chart_data
    except Exception as e:
        logger.error(f"Failed to get distribution chart for {test_id}/{metric_name}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/visualization/funnel",
    summary="转化漏斗图",
    description="获取转化漏斗图表数据",
)
async def get_conversion_funnel_chart(
    test_id: str,
    visualization: ABTestVisualization = Depends(get_visualization_dep),
):
    """
    转化漏斗图

    - test_id: 测试ID

    返回漏斗图表数据（ECharts兼容格式），包含：
    - 各变体的漏斗图
    - 各步骤的数值
    """
    try:
        chart_data = visualization.get_conversion_funnel_chart(test_id)
        return chart_data
    except Exception as e:
        logger.error(f"Failed to get conversion funnel chart for {test_id}: {e}", exc_info=True)
        raise


@router.get(
    "/{test_id}/visualization/export",
    summary="数据导出",
    description="导出A/B测试数据（CSV或JSON格式）",
)
async def export_test_data(
    test_id: str,
    format: str = Query("json", pattern="^(csv|json)$", description="导出格式：csv或json"),
    visualization: ABTestVisualization = Depends(get_visualization_dep),
):
    """
    数据导出

    - test_id: 测试ID
    - format: 导出格式，csv或json，默认json

    导出A/B测试的完整数据报表。
    """
    try:
        if format == "csv":
            csv_data = visualization.export_csv(test_id)
            output = io.StringIO(csv_data)
            return StreamingResponse(
                iter([output.getvalue()]),
                media_type="text/csv",
                headers={
                    "Content-Disposition": f"attachment; filename=ab_test_{test_id}.csv"
                },
            )
        else:
            report = visualization.export_json_report(test_id)
            return report
    except Exception as e:
        logger.error(f"Failed to export data for {test_id}: {e}", exc_info=True)
        raise
