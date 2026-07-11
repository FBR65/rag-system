from dataclasses import dataclass
from rag.llm.client import LLMClient
from rag.llm.embedder import EmbedderClient
from rag.store.base import VectorStore, SearchResult
from rag.router.query_router import QueryRouter, RouterResult
from rag.retrieval.retriever import Retriever

RAG_SYSTEM_PROMPT = """\
You are a helpful assistant. Answer the user's question based on the provided context.
If the context does not contain enough information, say so clearly.
Always cite the source type (okf, email, blog) for your claims.

Context:
{context}
"""


@dataclass
class RAGResult:
    answer: str
    sources: list[SearchResult]
    routing: RouterResult


class RAGPipeline:
    """End-to-end RAG: query -> router (collection + filter + graph flag)
    -> retriever (vector + graph expansion) -> LLM generation."""

    def __init__(self, llm: LLMClient, embedder: EmbedderClient,
                 store: VectorStore, router: QueryRouter, retriever: Retriever):
        self._llm = llm
        self._embedder = embedder
        self._store = store
        self._router = router
        self._retriever = retriever

    def query(self, question: str) -> str:
        """Simple query interface — returns answer string."""
        result = self.query_with_sources(question)
        return result.answer

    def query_with_sources(self, question: str) -> RAGResult:
        """Full query interface — returns answer + sources + routing info."""
        # 1. Route
        routing = self._router.route(question)

        # 2. Retrieve (with metadata filter + graph expansion from router)
        context = self._retriever.retrieve_and_assemble(
            query=question,
            collections=routing.collections,
            metadata_filter=routing.metadata_filter or None,
            graph_expansion=routing.graph_expansion,
        )
        sources = self._retriever.retrieve(
            query=question,
            collections=routing.collections,
            metadata_filter=routing.metadata_filter or None,
            graph_expansion=routing.graph_expansion,
        )

        # 3. Generate
        system_prompt = RAG_SYSTEM_PROMPT.format(context=context)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        answer = self._llm.chat(messages)

        return RAGResult(answer=answer, sources=sources, routing=routing)