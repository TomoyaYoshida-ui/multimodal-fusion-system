"""
评测脚本：Recall@K 与延迟 P95（简版）
使用服务层进行离线评测，便于快速形成报告
"""

import statistics
import time
from typing import Any, Dict, List, Tuple

from services.search.search_service import get_search_service


def recall_at_k(ground_truth_ids: List[str], retrieved_ids: List[str], k: int) -> float:
    gt_set = set(ground_truth_ids)
    topk = set(retrieved_ids[:k])
    if not gt_set:
        return 0.0
    hit = len(gt_set & topk)
    return hit / len(gt_set)


def run_eval(
    queries: List[Tuple[str, List[str]]], database_id: str, k: int = 10
) -> Dict[str, Any]:
    search_service = get_search_service()
    recalls = []
    latencies = []
    details = []
    for q, gt in queries:
        t0 = time.time()
        results = []
        try:
            results = search_service.semantic_search.__wrapped__(search_service, q, database_id, k)  # type: ignore
        except Exception:
            results = []
        dt = (time.time() - t0) * 1000.0
        latencies.append(dt)
        retrieved_ids = [r.file_id for r in results]
        r = recall_at_k(gt, retrieved_ids, k)
        recalls.append(r)
        details.append({"query": q, "recall": r, "latency_ms": dt})
    p95 = statistics.quantiles(latencies, n=20)[18] if latencies else 0.0
    return {
        "recall@{}".format(k): sum(recalls) / len(recalls) if recalls else 0.0,
        "latency_ms_p95": p95,
        "samples": len(queries),
        "details": details,
    }


if __name__ == "__main__":
    # 示例：用户可替换为自己的查询与期望文件ID
    sample_queries = [
        ("项目负责人有哪些职责？", ["cf9f4cb7-89d0-4dd5-8aba-9a6112875ac0"]),
        ("系统架构设计包含哪些模块？", []),
    ]
    report = run_eval(sample_queries, database_id="default", k=10)
    from pprint import pprint

    pprint(report)
