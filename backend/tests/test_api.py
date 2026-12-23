"""
Integration + unit tests for the RAG API.
Uses FastAPI TestClient (synchronous) for all HTTP tests.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def mock_settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    with patch.dict(
        "os.environ",
        {
            "OPENAI_API_KEY": "sk-test-key",
            "LLM_PROVIDER": "openai",
            "VECTOR_STORE_PATH": str(tmp / "vectors"),
            "UPLOAD_DIR": str(tmp / "uploads"),
            "ENVIRONMENT": "testing",
        },
    ):
        yield


# Module-level list keeps patch objects alive for the whole session.
# If patches lived inside a `with` block that `yield`s, the context managers
# would exit (undoing the patches) as soon as the first test ran.
_session_patches: list = []


@pytest.fixture(scope="session")
def app(mock_settings):
    """
    Build the FastAPI app once for the whole test session.

    Patching strategy
    -----------------
    * ``app.services.rag_pipeline.VectorStoreService`` — patched *where it is
      used at class-definition time* (NamespacedRetriever field annotation),
      not just where it is defined.  ``spec=_RealVS`` is mandatory: pydantic
      v1's ``find_validators`` calls ``issubclass()`` on the field type; a bare
      MagicMock is not a class and raises RuntimeError.
    * ``app.services.llm_factory.build_llm_and_embeddings`` — prevents any
      real API calls during import / app construction.
    * FastAPI ``dependency_overrides`` — injects mock service instances into
      every route that uses Depends(), bypassing startup-guard assertions.
    """
    from app.services.vector_store import VectorStoreService as _RealVS

    # Start patches manually so they stay alive for the full session scope.
    p_factory = patch("app.services.llm_factory.build_llm_and_embeddings")
    p_vs = patch("app.services.rag_pipeline.VectorStoreService", spec=_RealVS)

    mock_factory = p_factory.start()
    MockVS = p_vs.start()

    _session_patches.extend([p_factory, p_vs])

    mock_llm = MagicMock()
    mock_embeddings = MagicMock()
    mock_factory.return_value = (mock_llm, mock_embeddings)

    mock_vs_instance = MagicMock(spec=_RealVS)
    mock_vs_instance.get_store_stats = AsyncMock(return_value={"total_vectors": 0})
    mock_vs_instance.add_documents = AsyncMock(return_value=["chunk-1"])
    mock_vs_instance.similarity_search = AsyncMock(return_value=[])
    mock_vs_instance.mmr_search = AsyncMock(return_value=[])
    MockVS.return_value = mock_vs_instance

    from app.main import create_app

    _app = create_app()

    # Build mock services
    from app.services.rag_pipeline import RAGPipeline
    from app.services.evaluation import EvaluationService

    mock_rag = MagicMock(spec=RAGPipeline)
    mock_rag.query = AsyncMock(
        return_value=MagicMock(
            answer="ok",
            sources=[],
            session_id="s1",
            evaluation=None,
            processing_time=0.1,
        )
    )
    # The real service returns an empty list for unknown sessions.
    mock_rag.get_history = MagicMock(return_value=[])
    mock_rag.clear_session = MagicMock()

    mock_eval = MagicMock(spec=EvaluationService)

    # Wire dependency overrides
    from app.core.dependencies import get_eval_service, get_rag_pipeline, get_vector_store

    _app.dependency_overrides[get_vector_store] = lambda: mock_vs_instance
    _app.dependency_overrides[get_rag_pipeline] = lambda: mock_rag
    _app.dependency_overrides[get_eval_service] = lambda: mock_eval

    yield _app

    # Teardown: clear overrides and stop patches
    _app.dependency_overrides.clear()
    for p in reversed(_session_patches):
        p.stop()
    _session_patches.clear()


@pytest.fixture(scope="session")
def client(app):
    """
    Session-scoped TestClient.

    Using it as a context manager triggers the app's lifespan (startup /
    shutdown) exactly once for the whole session, matching the session-scoped
    ``app`` fixture and avoiding repeated startup overhead.
    """
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ── Health Tests ──────────────────────────────────────────────────────────────


class TestHealth:
    def test_liveness(self, client):
        r = client.get("/health/live")
        assert r.status_code == 200
        assert r.json()["status"] == "alive"

    def test_health_structure(self, client):
        r = client.get("/health/")
        assert r.status_code in (200, 503)
        if r.status_code == 200:
            data = r.json()
            assert "version" in data
            assert "components" in data
            assert isinstance(data["components"], list)

    def test_root_endpoint(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "version" in r.json()


class TestEvaluationMetrics:
    def test_metrics_returns_vector_store_stats(self, client, app):
        from app.core.dependencies import get_vector_store

        store = app.dependency_overrides[get_vector_store]()
        with patch.object(
            store, "get_store_stats", new=AsyncMock(return_value={"total_vectors": 2})
        ) as stats:
            r = client.get("/api/v1/evaluate/metrics", params={"namespace": "example"})
            stats.assert_awaited_once_with("example")
        assert r.status_code == 200
        assert r.json()["namespace"] == "example"
        assert r.json()["vector_store_stats"]["total_vectors"] == 2


# ── Document Upload Tests ─────────────────────────────────────────────────────


class TestDocumentUpload:
    def test_upload_unsupported_format(self, client):
        r = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.xyz", b"content", "application/octet-stream")},
            data={"namespace": "test"},
        )
        assert r.status_code == 415

    def test_upload_empty_file_list(self, client):
        r = client.get("/api/v1/documents/")
        assert r.status_code == 200
        data = r.json()
        assert "documents" in data
        assert "total" in data

    def test_get_nonexistent_document(self, client):
        r = client.get("/api/v1/documents/nonexistent-id")
        assert r.status_code == 404

    def test_delete_nonexistent_document(self, client):
        r = client.delete("/api/v1/documents/nonexistent-id")
        assert r.status_code == 404


# ── Chat Tests ────────────────────────────────────────────────────────────────


class TestChat:
    def test_chat_request_validation(self, client):
        # Empty message is rejected by pydantic field validation → 422.
        # FastAPI rejects the payload before any handler or dependency runs,
        # so no mock patching of the chat handler is needed.
        r = client.post(
            "/api/v1/chat/",
            json={"message": "", "namespace": "default"},
        )
        assert r.status_code == 422

    def test_chat_history_not_found(self, client):
        # The route converts the service’s empty history into an HTTP 404.
        r = client.get("/api/v1/chat/nonexistent-session/history")
        assert r.status_code == 404
        assert r.json()["detail"] == "Session not found or empty"

    def test_chat_history_found(self, client, app):
        from app.core.dependencies import get_rag_pipeline
        from app.models.schemas import ChatMessage, MessageRole

        rag = app.dependency_overrides[get_rag_pipeline]()
        messages = [ChatMessage(role=MessageRole.USER, content="Hello")]
        with patch.object(rag, "get_history", return_value=messages) as get_history:
            r = client.get("/api/v1/chat/example/history")
            get_history.assert_called_once_with("example")
        assert r.status_code == 200
        assert r.json()["session_id"] == "example"
        assert r.json()["messages"][0]["content"] == "Hello"
        assert r.json()["turn_count"] == 1

    def test_clear_nonexistent_session(self, client):
        # DELETE is idempotent; 204 is correct even for unknown sessions.
        r = client.delete("/api/v1/chat/nonexistent-session")
        assert r.status_code == 204


# ── RAG Pipeline Unit Tests ───────────────────────────────────────────────────


class TestRAGPipeline:
    def test_format_context(self):
        from langchain_core.documents import Document
        from app.services.rag_pipeline import RAGPipeline

        docs = [
            Document(page_content="Hello world", metadata={"filename": "test.pdf", "page": 1}),
            Document(page_content="Foo bar", metadata={"filename": "other.pdf"}),
        ]
        ctx = RAGPipeline._format_context(docs)
        assert "test.pdf" in ctx
        assert "Hello world" in ctx
        assert "Foo bar" in ctx

    def test_build_sources(self):
        from langchain_core.documents import Document
        from app.services.rag_pipeline import RAGPipeline

        docs = [
            Document(
                page_content="Sample content",
                metadata={
                    "document_id": "doc-1",
                    "filename": "sample.pdf",
                    "chunk_id": "abc123",
                    "page": 2,
                },
            )
        ]
        sources = RAGPipeline._build_sources(docs, [0.85])
        assert len(sources) == 1
        assert sources[0].document_id == "doc-1"
        assert sources[0].relevance_score == 0.85

    def test_build_sources_deduplication(self):
        from langchain_core.documents import Document
        from app.services.rag_pipeline import RAGPipeline

        docs = [
            Document(
                page_content="A",
                metadata={"chunk_id": "same", "document_id": "d1", "filename": "f.pdf"},
            ),
            Document(
                page_content="B",
                metadata={"chunk_id": "same", "document_id": "d1", "filename": "f.pdf"},
            ),
        ]
        sources = RAGPipeline._build_sources(docs, [0.9, 0.8])
        assert len(sources) == 1


class TestSecurityAndCompatibility:
    def test_chunk_id_is_stable(self, client):
        from app.services.document_processor import _make_chunk_id

        assert _make_chunk_id("doc-1", 0) == "f84c3d2ac742e306fb806f976a911a65"
        assert _make_chunk_id("doc-1", 1) != _make_chunk_id("doc-1", 0)

    def test_chat_response_preserves_model_used(self, client):
        from app.models.schemas import ChatResponse

        result = ChatResponse(
            session_id="test",
            answer="ok",
            conversation_turn=1,
            latency_ms=1.0,
            model_used="test-model",
        )
        assert result.model_dump()["model_used"] == "test-model"

    @pytest.mark.asyncio
    async def test_retriever_ainvoke(self, client):
        from langchain_core.documents import Document
        from app.services.rag_pipeline import NamespacedRetriever

        docs = [Document(page_content="retrieved")]
        store = MagicMock()
        store.mmr_search = AsyncMock(return_value=docs)
        # Construct without Pydantic validation because the real service is mocked.
        retriever = NamespacedRetriever.construct(vector_store=store, namespace="test")
        assert await retriever.ainvoke("question") == docs
        store.mmr_search.assert_awaited_once()


# ── Evaluation Unit Tests ─────────────────────────────────────────────────────


class TestEvaluation:
    def test_heuristic_scores_range(self):
        from app.services.evaluation import EvaluationService

        scores = EvaluationService._heuristic_scores(
            question="What is Python?",
            answer="Python is a programming language.",
            contexts=["Python is a high-level programming language."],
        )
        assert scores.answer_relevance is not None
        assert 0.0 <= scores.answer_relevance <= 1.0
        assert scores.faithfulness is not None
        assert 0.0 <= scores.faithfulness <= 1.0

    def test_heuristic_empty_context(self):
        from app.services.evaluation import EvaluationService

        scores = EvaluationService._heuristic_scores(
            question="What?", answer="I don't know", contexts=[]
        )
        assert scores.answer_relevance is not None


# ── Document Processor Unit Tests ─────────────────────────────────────────────


class TestDocumentProcessor:
    def test_chunk_id_deterministic(self):
        from app.services.document_processor import _make_chunk_id

        id1 = _make_chunk_id("doc-abc", 0)
        id2 = _make_chunk_id("doc-abc", 0)
        id3 = _make_chunk_id("doc-abc", 1)
        assert id1 == id2
        assert id1 != id3

    def test_unsupported_extension_raises(self):
        from pathlib import Path
        from app.services.document_processor import DocumentProcessor

        processor = DocumentProcessor(vector_store=MagicMock())

        # asyncio.run() is correct for Python 3.10+.
        # asyncio.get_event_loop().run_until_complete() is deprecated and errors
        # in Python 3.12 when there is no running event loop.
        with pytest.raises(ValueError, match="Unsupported file type"):
            asyncio.run(processor._load(Path("test.xyz")))


# ── Prometheus Metrics Tests ──────────────────────────────────────────────────


class TestMetrics:
    def test_metrics_endpoint_accessible(self, client):
        r = client.get("/metrics")
        assert r.status_code == 200
        assert "http_requests_total" in r.text
