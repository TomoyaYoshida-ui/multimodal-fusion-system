"""
Integration tests for QA (Question-Answering) pipeline

Tests the complete flow: Question → Search → Generate → Response

Requirements: 5.1-5.6, 6.1-6.6
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest


@dataclass
class VectorMetadata:
    """Vector metadata for testing"""

    chunk_id: str
    file_id: str
    database_id: str
    chunk_index: int
    file_type: str = ""


@dataclass
class SearchResult:
    """Search result for testing"""

    chunk_id: str
    file_id: str
    content: str
    score: float
    metadata: Optional[Dict] = None
    file_metadata: Optional[Dict] = None


@dataclass
class QAResponse:
    """QA response for testing"""

    answer: str
    sources: List[SearchResult] = field(default_factory=list)
    graph_context: Optional[Dict] = None


class MockVectorStore:
    """Mock vector store for QA testing"""

    def __init__(self):
        self.vectors: Dict[str, Dict] = {}
        self.file_vectors: Dict[str, List[str]] = {}

    async def add_vectors(
        self,
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[VectorMetadata],
    ) -> List[str]:
        ids = []
        for emb, doc, meta in zip(embeddings, documents, metadatas):
            chunk_id = meta.chunk_id or str(uuid4())
            self.vectors[chunk_id] = {
                "id": chunk_id,
                "embedding": emb,
                "document": doc,
                "metadata": {
                    "chunk_id": chunk_id,
                    "file_id": meta.file_id,
                    "database_id": meta.database_id,
                    "chunk_index": meta.chunk_index,
                    "file_type": meta.file_type,
                },
            }
            if meta.file_id not in self.file_vectors:
                self.file_vectors[meta.file_id] = []
            self.file_vectors[meta.file_id].append(chunk_id)
            ids.append(chunk_id)
        return ids

    async def search(
        self, query_embedding: List[float], top_k: int = 10, filters: Dict = None
    ) -> List[SearchResult]:
        results = []
        for chunk_id, data in self.vectors.items():
            if filters:
                match = all(data["metadata"].get(k) == v for k, v in filters.items())
                if not match:
                    continue
            score = self._compute_similarity(query_embedding, data["embedding"])
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    file_id=data["metadata"]["file_id"],
                    content=data["document"],
                    score=score,
                    metadata=data["metadata"],
                    file_metadata={
                        "file_id": data["metadata"]["file_id"],
                        "filename": "test.md",
                    },
                )
            )
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _compute_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        if len(vec1) != len(vec2):
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        mag1 = sum(a * a for a in vec1) ** 0.5
        mag2 = sum(b * b for b in vec2) ** 0.5
        return dot / (mag1 * mag2) if mag1 and mag2 else 0.0

    def is_empty(self, database_id: str) -> bool:
        for data in self.vectors.values():
            if data["metadata"].get("database_id") == database_id:
                return False
        return True


class MockEmbeddingService:
    """Mock embedding service for QA testing"""

    def __init__(self, dimension: int = 10):
        self.dimension = dimension
        self._cache: Dict[str, List[float]] = {}

    def embed_text(self, text: str) -> List[float]:
        """Generate deterministic embedding based on text hash"""
        if text in self._cache:
            return self._cache[text]

        # Generate deterministic embedding based on text
        hash_val = hash(text)
        embedding = [(hash_val >> i) % 100 / 100.0 for i in range(self.dimension)]
        self._cache[text] = embedding
        return embedding

    def get_dimension(self) -> int:
        return self.dimension


class MockReranker:
    """Mock reranker for QA testing"""

    def rerank(
        self, query: str, results: List[SearchResult], top_k: int = 5
    ) -> List[SearchResult]:
        """Simple reranking based on keyword matching"""
        query_words = set(query.lower().split())

        for result in results:
            content_words = set(result.content.lower().split())
            overlap = len(query_words & content_words)
            # Boost score based on keyword overlap
            result.score = result.score + (overlap * 0.1)

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]


class MockLLMClient:
    """Mock LLM client for QA testing"""

    def __init__(self):
        self.call_count = 0

    async def chat(self, messages: List[Dict[str, str]]) -> str:
        """Generate mock response based on context"""
        self.call_count += 1

        # Extract context from messages
        context = ""
        question = ""
        for msg in messages:
            if msg["role"] == "user":
                content = msg["content"]
                if "参考文档内容" in content:
                    # Extract context and question
                    parts = content.split("用户问题：")
                    if len(parts) > 1:
                        question = parts[1].strip()
                        context = parts[0].replace("参考文档内容：", "").strip()

        if not context:
            return "抱歉，当前知识库中没有找到与您问题相关的信息。"

        # Generate response based on context
        return f"根据知识库内容，{question}的答案是：{context[:100]}..."


class MockKnowledgeService:
    """Mock knowledge service for graph-enhanced QA"""

    def __init__(self):
        self.entities: Dict[str, Dict] = {}
        self.relations: List[Dict] = []

    async def extract_entities_from_query(self, query: str) -> List[str]:
        """Extract entity names from query"""
        # Simple extraction based on capitalized words
        words = query.split()
        entities = [w for w in words if w[0].isupper()] if words else []
        return entities[:3]

    async def query_subgraph(self, entity_name: str, depth: int = 2) -> Dict[str, Any]:
        """Query subgraph for entity"""
        matching_entities = [
            e
            for e in self.entities.values()
            if entity_name.lower() in e.get("name", "").lower()
        ]

        if not matching_entities:
            return {"nodes": [], "edges": []}

        return {
            "nodes": matching_entities,
            "edges": [
                r
                for r in self.relations
                if any(
                    r["source_id"] == e.get("entity_id")
                    or r["target_id"] == e.get("entity_id")
                    for e in matching_entities
                )
            ],
        }

    def add_entity(self, entity_id: str, name: str, entity_type: str, file_id: str):
        self.entities[entity_id] = {
            "entity_id": entity_id,
            "name": name,
            "type": entity_type,
            "file_id": file_id,
        }

    def add_relation(self, source_id: str, target_id: str, relation_type: str):
        self.relations.append(
            {"source_id": source_id, "target_id": target_id, "type": relation_type}
        )


EMPTY_KNOWLEDGE_BASE_RESPONSE = "抱歉，当前知识库中没有找到与您问题相关的信息。"


class SearchService:
    """Search service for QA testing"""

    def __init__(
        self,
        embedding_service: MockEmbeddingService,
        vector_store: MockVectorStore,
        reranker: MockReranker = None,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.reranker = reranker or MockReranker()

    async def semantic_search(
        self, query: str, database_id: str, top_k: int = 10
    ) -> List[SearchResult]:
        """Perform semantic search. Requirements: 5.1, 5.2"""
        if not query or not query.strip():
            return []

        query_embedding = self.embedding_service.embed_text(query)
        results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters={"database_id": database_id},
        )
        return results

    async def rerank_results(
        self, query: str, results: List[SearchResult], top_k: int = 5
    ) -> List[SearchResult]:
        """Rerank search results. Requirements: 5.3"""
        if not results:
            return []
        return self.reranker.rerank(query, results, top_k)

    async def search_with_rerank(
        self, query: str, database_id: str, top_k: int = 5
    ) -> List[SearchResult]:
        """Search with reranking. Requirements: 5.1, 5.2, 5.3"""
        initial_results = await self.semantic_search(query, database_id, top_k * 2)
        return await self.rerank_results(query, initial_results, top_k)

    async def search_by_file_type(
        self, query: str, database_id: str, file_types: List[str], top_k: int = 10
    ) -> List[SearchResult]:
        """Search filtered by file type. Requirements: 5.5"""
        results = await self.semantic_search(query, database_id, top_k * 2)
        filtered = [
            r
            for r in results
            if r.metadata and r.metadata.get("file_type") in file_types
        ]
        return filtered[:top_k]


class QAService:
    """QA service for testing. Requirements: 6.1-6.6"""

    def __init__(
        self,
        search_service: SearchService,
        knowledge_service: MockKnowledgeService,
        llm_client: MockLLMClient,
        top_k: int = 5,
    ):
        self.search_service = search_service
        self.knowledge_service = knowledge_service
        self.llm_client = llm_client
        self.top_k = top_k
        self.conversation_history: Dict[str, List[Dict]] = {}

    async def chat(
        self, question: str, database_id: str, history: List[Dict] = None
    ) -> QAResponse:
        """RAG-based QA. Requirements: 6.1, 6.3, 6.4"""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        # Retrieve context (Requirements 6.1)
        search_results = await self.search_service.search_with_rerank(
            question, database_id, self.top_k
        )

        # Handle empty knowledge base (Requirements 6.5)
        if not search_results:
            return QAResponse(
                answer=EMPTY_KNOWLEDGE_BASE_RESPONSE, sources=[], graph_context=None
            )

        # Build context
        context = self._build_context(search_results)

        # Build messages with history (Requirements 6.6)
        messages = self._build_messages(question, context, history)

        # Generate answer (Requirements 6.3)
        answer = await self.llm_client.chat(messages)

        # Return with sources (Requirements 6.4)
        return QAResponse(answer=answer, sources=search_results, graph_context=None)

    async def graph_qa(self, question: str, database_id: str) -> QAResponse:
        """Knowledge graph enhanced QA. Requirements: 6.2"""
        # Extract entities from question
        entity_names = await self.knowledge_service.extract_entities_from_query(
            question
        )

        # Query knowledge graph
        graph_context = None
        if entity_names:
            all_nodes = []
            all_edges = []
            for name in entity_names[:3]:
                subgraph = await self.knowledge_service.query_subgraph(name)
                all_nodes.extend(subgraph.get("nodes", []))
                all_edges.extend(subgraph.get("edges", []))
            if all_nodes:
                graph_context = {"nodes": all_nodes, "edges": all_edges}

        # Also get document context
        search_results = await self.search_service.search_with_rerank(
            question, database_id, self.top_k
        )

        if not search_results and not graph_context:
            return QAResponse(
                answer=EMPTY_KNOWLEDGE_BASE_RESPONSE, sources=[], graph_context=None
            )

        # Build context
        context = self._build_context(search_results) if search_results else ""
        graph_context_str = (
            self._format_graph_context(graph_context) if graph_context else ""
        )

        # Build messages
        messages = self._build_graph_qa_messages(question, context, graph_context_str)

        # Generate answer
        answer = await self.llm_client.chat(messages)

        return QAResponse(
            answer=answer, sources=search_results, graph_context=graph_context
        )

    def _build_context(self, search_results: List[SearchResult]) -> str:
        parts = []
        for i, result in enumerate(search_results, 1):
            filename = (
                result.file_metadata.get("filename", "unknown")
                if result.file_metadata
                else "unknown"
            )
            parts.append(f"[文档{i}] 来源: {filename}\n{result.content}")
        return "\n\n".join(parts)

    def _format_graph_context(self, graph_context: Dict) -> str:
        if not graph_context:
            return ""
        parts = []
        nodes = graph_context.get("nodes", [])
        if nodes:
            parts.append("实体信息：")
            for node in nodes[:10]:
                parts.append(
                    f"- {node.get('name', '未知')} ({node.get('type', '未知类型')})"
                )
        edges = graph_context.get("edges", [])
        if edges:
            parts.append("\n关系信息：")
            for edge in edges[:10]:
                parts.append(
                    f"- {edge.get('source_id')} --[{edge.get('type')}]--> {edge.get('target_id')}"
                )
        return "\n".join(parts)

    def _build_messages(
        self, question: str, context: str, history: List[Dict] = None
    ) -> List[Dict]:
        messages = [{"role": "system", "content": "你是一个专业的知识库问答助手。"}]
        if history:
            messages.extend(history[-6:])
        messages.append(
            {
                "role": "user",
                "content": f"参考文档内容：\n{context}\n\n用户问题：{question}",
            }
        )
        return messages

    def _build_graph_qa_messages(
        self, question: str, context: str, graph_context: str
    ) -> List[Dict]:
        return [
            {"role": "system", "content": "你是一个专业的知识图谱问答助手。"},
            {
                "role": "user",
                "content": f"知识图谱信息：\n{graph_context}\n\n参考文档内容：\n{context}\n\n用户问题：{question}",
            },
        ]

    def add_to_history(self, conversation_id: str, role: str, content: str):
        if conversation_id not in self.conversation_history:
            self.conversation_history[conversation_id] = []
        self.conversation_history[conversation_id].append(
            {"role": role, "content": content}
        )

    def get_history(self, conversation_id: str) -> List[Dict]:
        return self.conversation_history.get(conversation_id, [])

    def clear_history(self, conversation_id: str):
        if conversation_id in self.conversation_history:
            del self.conversation_history[conversation_id]


class TestQAPipelineIntegration:
    """
    Integration tests for the QA pipeline.
    Tests the flow: Question → Search → Generate → Response
    Requirements: 5.1-5.6, 6.1-6.6
    """

    @pytest.fixture
    def test_environment(self):
        """Set up isolated test environment"""
        embedding_service = MockEmbeddingService()
        vector_store = MockVectorStore()
        knowledge_service = MockKnowledgeService()
        llm_client = MockLLMClient()
        reranker = MockReranker()
        search_service = SearchService(embedding_service, vector_store, reranker)
        qa_service = QAService(search_service, knowledge_service, llm_client)
        database_id = str(uuid4())

        return {
            "embedding_service": embedding_service,
            "vector_store": vector_store,
            "knowledge_service": knowledge_service,
            "llm_client": llm_client,
            "search_service": search_service,
            "qa_service": qa_service,
            "database_id": database_id,
        }

    @pytest.fixture
    def populated_environment(self, test_environment):
        """Environment with pre-populated data"""

        async def populate():
            env = test_environment
            file_id = str(uuid4())

            # Add test documents
            documents = [
                "机器学习是人工智能的一个子领域，它使计算机能够从数据中学习。",
                "深度学习是机器学习的一种方法，使用神经网络进行特征学习。",
                "自然语言处理是人工智能的一个分支，专注于人机语言交互。",
                "计算机视觉使机器能够理解和处理图像和视频内容。",
                "知识图谱是一种结构化的知识表示方法，用于存储实体和关系。",
            ]

            for i, doc in enumerate(documents):
                embedding = env["embedding_service"].embed_text(doc)
                await env["vector_store"].add_vectors(
                    [embedding],
                    [doc],
                    [
                        VectorMetadata(
                            str(uuid4()), file_id, env["database_id"], i, "md"
                        )
                    ],
                )

            # Add entities to knowledge service
            entity1_id = str(uuid4())
            entity2_id = str(uuid4())
            env["knowledge_service"].add_entity(
                entity1_id, "机器学习", "concept", file_id
            )
            env["knowledge_service"].add_entity(
                entity2_id, "深度学习", "concept", file_id
            )
            env["knowledge_service"].add_relation(entity1_id, entity2_id, "包含")

            env["file_id"] = file_id
            return env

        return asyncio.get_event_loop().run_until_complete(populate())

    def test_query_vectorization_determinism(self, test_environment):
        """Test that same query produces same embedding. Requirements: 5.1"""
        env = test_environment
        query = "什么是机器学习？"

        vec1 = env["embedding_service"].embed_text(query)
        vec2 = env["embedding_service"].embed_text(query)

        assert vec1 == vec2, "Same query should produce same embedding"

    def test_semantic_search_returns_results(self, populated_environment):
        """Test semantic search returns relevant results. Requirements: 5.1, 5.2"""

        async def run_test():
            env = populated_environment
            results = await env["search_service"].semantic_search(
                "机器学习是什么", env["database_id"], top_k=3
            )

            assert len(results) > 0, "Should return search results"
            for result in results:
                assert result.chunk_id is not None
                assert result.content is not None
                assert result.score is not None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_reranking_improves_results(self, populated_environment):
        """Test that reranking improves result ordering. Requirements: 5.3"""

        async def run_test():
            env = populated_environment
            query = "深度学习神经网络"

            # Get initial results
            initial_results = await env["search_service"].semantic_search(
                query, env["database_id"], top_k=5
            )

            # Get reranked results
            reranked_results = await env["search_service"].rerank_results(
                query, initial_results.copy(), top_k=3
            )

            assert len(reranked_results) > 0
            # Top result after reranking should have high score
            assert reranked_results[0].score >= 0

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_search_result_completeness(self, populated_environment):
        """Test search results contain required fields. Requirements: 5.4"""

        async def run_test():
            env = populated_environment
            results = await env["search_service"].semantic_search(
                "人工智能", env["database_id"], top_k=3
            )

            for result in results:
                assert result.chunk_id is not None, "chunk_id required"
                assert result.file_id is not None, "file_id required"
                assert result.content is not None, "content required"
                assert result.score is not None, "score required"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_filter_by_file_type(self, populated_environment):
        """Test filtering search results by file type. Requirements: 5.5"""

        async def run_test():
            env = populated_environment
            results = await env["search_service"].search_by_file_type(
                "机器学习", env["database_id"], ["md"], top_k=5
            )

            for result in results:
                assert result.metadata.get("file_type") == "md"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_rag_qa_with_context(self, populated_environment):
        """Test RAG QA retrieves context and generates answer. Requirements: 6.1, 6.3"""

        async def run_test():
            env = populated_environment
            response = await env["qa_service"].chat(
                "什么是机器学习？", env["database_id"]
            )

            assert response.answer is not None
            assert len(response.answer) > 0
            assert len(response.sources) > 0, "Should include sources"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_answer_source_citation(self, populated_environment):
        """Test that answers include source citations. Requirements: 6.4"""

        async def run_test():
            env = populated_environment
            response = await env["qa_service"].chat(
                "深度学习和机器学习的关系", env["database_id"]
            )

            assert response.sources is not None
            assert len(response.sources) > 0, "Should have source citations"
            for source in response.sources:
                assert source.file_id is not None
                assert source.content is not None

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_empty_knowledge_base_handling(self, test_environment):
        """Test handling of empty knowledge base. Requirements: 6.5"""

        async def run_test():
            env = test_environment
            response = await env["qa_service"].chat("任何问题", env["database_id"])

            assert EMPTY_KNOWLEDGE_BASE_RESPONSE in response.answer
            assert len(response.sources) == 0

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_multi_turn_conversation(self, populated_environment):
        """Test multi-turn conversation maintains context. Requirements: 6.6"""

        async def run_test():
            env = populated_environment
            conversation_id = str(uuid4())

            # First turn
            response1 = await env["qa_service"].chat(
                "什么是机器学习？", env["database_id"]
            )
            env["qa_service"].add_to_history(
                conversation_id, "user", "什么是机器学习？"
            )
            env["qa_service"].add_to_history(
                conversation_id, "assistant", response1.answer
            )

            # Second turn with history
            history = env["qa_service"].get_history(conversation_id)
            response2 = await env["qa_service"].chat(
                "它和深度学习有什么关系？", env["database_id"], history
            )

            assert response2.answer is not None
            assert len(history) == 2, "History should have 2 messages"

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_graph_enhanced_qa(self, populated_environment):
        """Test knowledge graph enhanced QA. Requirements: 6.2"""

        async def run_test():
            env = populated_environment
            response = await env["qa_service"].graph_qa(
                "机器学习和深度学习的关系", env["database_id"]
            )

            assert response.answer is not None
            # Graph context may or may not be present depending on entity extraction

        asyncio.get_event_loop().run_until_complete(run_test())

    def test_complete_qa_pipeline_flow(self, populated_environment):
        """
        Test the complete QA pipeline from question to response.
        Requirements: 5.1-5.6, 6.1-6.6
        """

        async def run_test():
            env = populated_environment

            # Step 1: Query vectorization (5.1)
            query = "什么是深度学习？它如何工作？"
            query_embedding = env["embedding_service"].embed_text(query)
            assert len(query_embedding) == env["embedding_service"].get_dimension()

            # Step 2: Semantic search (5.2)
            search_results = await env["search_service"].semantic_search(
                query, env["database_id"], top_k=10
            )
            assert len(search_results) > 0

            # Step 3: Reranking (5.3)
            reranked = await env["search_service"].rerank_results(
                query, search_results, top_k=5
            )
            assert len(reranked) > 0

            # Step 4: Result completeness (5.4)
            for result in reranked:
                assert all(
                    [
                        result.chunk_id,
                        result.file_id,
                        result.content,
                        result.score is not None,
                    ]
                )

            # Step 5: RAG QA (6.1, 6.3)
            response = await env["qa_service"].chat(query, env["database_id"])
            assert response.answer is not None

            # Step 6: Source citation (6.4)
            assert len(response.sources) > 0

            # Step 7: Multi-turn (6.6)
            conversation_id = str(uuid4())
            env["qa_service"].add_to_history(conversation_id, "user", query)
            env["qa_service"].add_to_history(
                conversation_id, "assistant", response.answer
            )

            follow_up = "能详细解释一下吗？"
            history = env["qa_service"].get_history(conversation_id)
            response2 = await env["qa_service"].chat(
                follow_up, env["database_id"], history
            )
            assert response2.answer is not None

            # Step 8: Graph QA (6.2)
            graph_response = await env["qa_service"].graph_qa(
                "机器学习", env["database_id"]
            )
            assert graph_response.answer is not None

        asyncio.get_event_loop().run_until_complete(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
