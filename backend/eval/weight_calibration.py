"""
意图权重标定工具

通过采样查询 + 标注数据，自动化标定各意图类型的检索模式权重。
输出可用于 RetrievalFusionService._intent_weights 的权重配置。

使用方法：
    python -m eval.weight_calibration --samples calibration_queries.json --output intent_weights.json
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services.qa.intent_classifier import IntentType, classify_intent

logger = logging.getLogger(__name__)


@dataclass
class CalibrationSample:
    """标定样本：查询 + 期望的检索策略偏好。"""
    query: str
    expected_intent: Optional[str] = None
    expected_mode: Optional[str] = None  # "semantic", "graph", "both"
    semantic_importance: Optional[float] = None  # 0.0-1.0
    graph_importance: Optional[float] = None     # 0.0-1.0


DEFAULT_CALIBRATION_SAMPLES: List[Dict[str, Any]] = [
    # --- SIMPLE_QUERY ---
    {
        "query": "GraphRAG 是什么？",
        "expected_intent": "simple_query",
        "expected_mode": "semantic",
        "semantic_importance": 0.85,
        "graph_importance": 0.15,
    },
    {
        "query": "如何配置 Neo4j 连接？",
        "expected_intent": "simple_query",
        "expected_mode": "semantic",
        "semantic_importance": 0.80,
        "graph_importance": 0.20,
    },
    {
        "query": "列出所有可用的嵌入模型",
        "expected_intent": "simple_query",
        "expected_mode": "semantic",
        "semantic_importance": 0.75,
        "graph_importance": 0.25,
    },

    # --- DEFINITION ---
    {
        "query": "什么是层次化 Leiden 社区检测？",
        "expected_intent": "definition",
        "expected_mode": "semantic",
        "semantic_importance": 0.90,
        "graph_importance": 0.10,
    },
    {
        "query": "解释一下 Gleanings 在实体提取中的作用",
        "expected_intent": "definition",
        "expected_mode": "semantic",
        "semantic_importance": 0.85,
        "graph_importance": 0.15,
    },

    # --- REASONING ---
    {
        "query": "为什么实体摘要占了索引成本的 75%？",
        "expected_intent": "reasoning",
        "expected_mode": "both",
        "semantic_importance": 0.65,
        "graph_importance": 0.35,
    },
    {
        "query": "如何理解 LazyGraphRAG 的查询时按需构建策略？",
        "expected_intent": "reasoning",
        "expected_mode": "both",
        "semantic_importance": 0.70,
        "graph_importance": 0.30,
    },

    # --- COMPARISON ---
    {
        "query": "比较 GraphRAG 和传统 RAG 的检索性能",
        "expected_intent": "comparison",
        "expected_mode": "both",
        "semantic_importance": 0.55,
        "graph_importance": 0.45,
    },
    {
        "query": "对比 Leiden 算法和 Louvain 算法的效果",
        "expected_intent": "comparison",
        "expected_mode": "both",
        "semantic_importance": 0.60,
        "graph_importance": 0.40,
    },

    # --- CITATION ---
    {
        "query": "Edge et al. 2024 引用了哪些论文？",
        "expected_intent": "citation",
        "expected_mode": "graph",
        "semantic_importance": 0.20,
        "graph_importance": 0.80,
    },
    {
        "query": "Kipf and Welling 2017 被哪些论文引用？",
        "expected_intent": "citation",
        "expected_mode": "graph",
        "semantic_importance": 0.15,
        "graph_importance": 0.85,
    },

    # --- GLOBAL ---
    {
        "query": "这些论文的共同研究主题是什么？",
        "expected_intent": "global",
        "expected_mode": "global",
        "semantic_importance": 0.05,
        "graph_importance": 0.05,
    },
    {
        "query": "当前语料库的整体研究趋势是什么？",
        "expected_intent": "global",
        "expected_mode": "global",
        "semantic_importance": 0.05,
        "graph_importance": 0.05,
    },
    {
        "query": "该领域最近有哪些研究热点？",
        "expected_intent": "global",
        "expected_mode": "global",
        "semantic_importance": 0.10,
        "graph_importance": 0.05,
    },

    # --- DRIFT ---
    {
        "query": "在知识图谱社区检测的背景下，Leiden 算法有什么具体改进？",
        "expected_intent": "drift",
        "expected_mode": "drift",
        "semantic_importance": 0.45,
        "graph_importance": 0.55,
    },
    {
        "query": "结合社区报告背景，分析该语料库中的主要发现",
        "expected_intent": "drift",
        "expected_mode": "drift",
        "semantic_importance": 0.40,
        "graph_importance": 0.60,
    },
]


def load_samples(sample_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """加载标定样本。"""
    if sample_path:
        path = Path(sample_path)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return DEFAULT_CALIBRATION_SAMPLES


def validate_intent_classification(samples: List[Dict[str, Any]]) -> Dict[str, float]:
    """验证意图分类准确率。"""
    correct = 0
    total = 0
    errors: List[Dict] = []

    for s in samples:
        query = s.get("query", "")
        expected = s.get("expected_intent")
        if not query or not expected:
            continue

        predicted = classify_intent(query)
        total += 1
        if predicted.value == expected:
            correct += 1
        else:
            errors.append({
                "query": query,
                "expected": expected,
                "predicted": predicted.value,
            })

    accuracy = correct / total if total > 0 else 0.0

    if errors:
        logger.warning("Intent classification errors: %d/%d", len(errors), total)
        for e in errors[:5]:
            logger.warning("  '%s'  expected=%s  predicted=%s",
                         e["query"][:60], e["expected"], e["predicted"])

    return {
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "errors": len(errors),
        "error_details": errors[:10],
    }


def calibrate_weights(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """根据标定样本计算各意图类型的最佳权重。

    对每个意图类型，聚合其所有样本的 semantic_importance 和 graph_importance，
    取平均值作为推荐权重。
    """
    intent_weights: Dict[str, Tuple[List[float], List[float]]] = {}

    for s in samples:
        intent = s.get("expected_intent")
        if not intent:
            continue

        semantic = s.get("semantic_importance")
        graph = s.get("graph_importance")
        if semantic is None or graph is None:
            continue

        if intent not in intent_weights:
            intent_weights[intent] = ([], [])
        intent_weights[intent][0].append(semantic)
        intent_weights[intent][1].append(graph)

    # 聚合
    results: Dict[str, Any] = {
        "intent_weights": {},
        "query_routing": {},
        "summary": {},
    }

    for intent, (semantic_list, graph_list) in intent_weights.items():
        avg_semantic = sum(semantic_list) / len(semantic_list) if semantic_list else 0.5
        avg_graph = sum(graph_list) / len(graph_list) if graph_list else 0.5
        results["intent_weights"][intent] = {
            "semantic_weight": round(avg_semantic, 2),
            "graph_weight": round(avg_graph, 2),
            "sample_count": len(semantic_list),
        }

        # 决定路由模式
        if avg_graph > avg_semantic * 1.5:
            mode = "graph"
        elif avg_semantic > avg_graph * 1.5:
            mode = "semantic"
        elif intent in ("global", "drift"):
            mode = intent
        else:
            mode = "hybrid"

        results["query_routing"][intent] = {
            "mode": mode,
            "semantic_weight": round(avg_semantic, 2),
            "graph_weight": round(avg_graph, 2),
        }

    return results


def generate_output_config(results: Dict[str, Any]) -> Dict[str, Any]:
    """将标定结果转换为 RetrievalFusionService 可直接使用的配置格式。"""
    intent_weights = {}
    query_routing = {}

    for intent, data in results.get("intent_weights", {}).items():
        intent_weights[intent] = (
            data["semantic_weight"],
            data["graph_weight"],
        )

    for intent, data in results.get("query_routing", {}).items():
        query_routing[intent] = data["mode"]

    return {
        "intent_weights": intent_weights,
        "query_routing": query_routing,
        "generated_from_samples": len(
            {k for v in results.get("intent_weights", {}).values()
             for k in [v.get("sample_count", 0)]}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="意图权重标定工具")
    parser.add_argument("--samples", type=str, default=None,
                       help="标定样本 JSON 文件路径")
    parser.add_argument("--output", type=str, default="intent_weights.json",
                       help="输出配置文件路径")
    parser.add_argument("--quiet", action="store_true",
                       help="不打印详细信息")
    args = parser.parse_args()

    if not args.quiet:
        logging.basicConfig(level=logging.INFO)

    # 1. 加载样本
    samples = load_samples(args.samples)
    print(f"加载 {len(samples)} 条标定样本")

    # 2. 验证意图分类
    intent_accuracy = validate_intent_classification(samples)
    if not args.quiet:
        print(f"\n意图分类准确率: {intent_accuracy['accuracy']:.2%} "
              f"({intent_accuracy['correct']}/{intent_accuracy['total']})")

    # 3. 标定权重
    results = calibrate_weights(samples)

    if not args.quiet:
        print("\n=== 推荐权重 ===")
        for intent, data in results["intent_weights"].items():
            print(f"  {intent}: semantic={data['semantic_weight']:.2f} "
                  f"graph={data['graph_weight']:.2f} "
                  f"({data['sample_count']} samples)")

        print("\n=== 推荐路由 ===")
        for intent, data in results["query_routing"].items():
            print(f"  {intent} → {data['mode']}")

    # 4. 输出配置
    config = generate_output_config(results)
    path = Path(args.output)
    path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n配置已写入: {path.resolve()}")
    return config


if __name__ == "__main__":
    main()
