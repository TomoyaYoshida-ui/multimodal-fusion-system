"""
QA Reranker 使用示例

展示如何使用学习型重排序模型进行查询-文档相关性重排序
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.qa.reranker import (
    get_default_reranker,
    get_reranker,
    SimpleReranker,
    CrossEncoderReranker,
    HybridReranker
)


def demo_simple_reranker():
    """演示简单重排序器"""
    print("=" * 60)
    print("简单重排序器演示")
    print("=" * 60)
    
    reranker = SimpleReranker()
    
    # 示例候选文档
    candidates = [
        {
            "content": "Python是一种广泛使用的编程语言，适合初学者学习",
            "file_id": "file1",
            "title": "Python入门"
        },
        {
            "content": "机器学习是人工智能的一个重要分支",
            "file_id": "file2",
            "title": "机器学习基础"
        },
        {
            "content": "深度学习使用神经网络来学习复杂的模式",
            "file_id": "file3",
            "title": "深度学习简介"
        }
    ]
    
    query = "Python编程"
    
    print(f"\n查询: {query}")
    print("\n候选文档:")
    for i, candidate in enumerate(candidates):
        print(f"{i+1}. {candidate['content'][:50]}...")
    
    # 进行重排序
    results = reranker.rerank(query, candidates, top_k=2)
    
    print("\n重排序结果:")
    for result in results:
        print(f"位置 {result.index + 1}, 分数 {result.score:.3f}")
        print(f"内容: {result.content[:50]}...")
        print(f"元数据: {result.metadata}")
        print()


def demo_hybrid_reranker():
    """演示混合重排序器"""
    print("=" * 60)
    print("混合重排序器演示（自动降级）")
    print("=" * 60)
    
    reranker = HybridReranker()
    
    candidates = [
        "机器学习算法基础教程",
        "Python数据分析实践",
        "自然语言处理应用案例",
        "计算机视觉技术概述"
    ]
    
    query = "机器学习"
    
    print(f"\n查询: {query}")
    print("\n候选文档:")
    for i, candidate in enumerate(candidates):
        print(f"{i+1}. {candidate}")
    
    # 进行重排序（如果CrossEncoder不可用，会自动降级到简单重排序）
    results = reranker.rerank(query, candidates, top_k=2)
    
    print("\n重排序结果:")
    for result in results:
        print(f"位置 {result.index + 1}, 分数 {result.score:.3f}")
        print(f"内容: {result.content}")
        print()


def demo_factory_functions():
    """演示工厂函数"""
    print("=" * 60)
    print("工厂函数演示")
    print("=" * 60)
    
    # 获取简单重排序器
    simple_reranker = get_reranker(use_cross_encoder=False)
    print(f"\n获取简单重排序器: {type(simple_reranker).__name__}")
    
    # 获取默认重排序器（单例）
    default_reranker1 = get_default_reranker()
    default_reranker2 = get_default_reranker()
    
    print(f"\n默认重排序器类型: {type(default_reranker1).__name__}")
    print(f"单例验证: {default_reranker1 is default_reranker2}")


def demo_api_usage():
    """演示API使用方式"""
    print("=" * 60)
    print("API使用方式演示")
    print("=" * 60)
    
    # 使用API配置
    reranker = CrossEncoderReranker(
        use_api=True,
        api_url="http://localhost:8000/api/rerank",
        batch_size=32
    )
    
    print(f"\nAPI重排序器配置:")
    print(f"- 使用API: {reranker.use_api}")
    print(f"- API地址: {reranker.api_url}")
    print(f"- 批处理大小: {reranker.batch_size}")
    print("\n注意: 实际使用需要有可用的API服务")


def main():
    """主函数"""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "QA 重排序器使用示例" + " " * 27 + "║")
    print("╚" + "═" * 58 + "╝")
    print("\n")
    
    # 演示各种使用场景
    demo_simple_reranker()
    print()
    
    demo_hybrid_reranker()
    print()
    
    demo_factory_functions()
    print()
    
    demo_api_usage()
    print()
    
    print("=" * 60)
    print("演示完成！")
    print("=" * 60)
    print("\n主要功能:")
    print("1. ✓ CrossEncoderReranker - 学习型重排序模型")
    print("2. ✓ SimpleReranker - 基于关键词的降级方案")
    print("3. ✓ HybridReranker - 自动降级的混合方案")
    print("4. ✓ 批处理支持")
    print("5. ✓ 多种候选格式支持（字符串、字典、对象）")
    print("6. ✓ 完善的错误处理和降级逻辑")
    print("\n")


if __name__ == "__main__":
    main()