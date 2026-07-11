from rag.store.base import VectorStore, SearchResult
from rag.llm.embedder import EmbedderClient
from rag.retrieval.graph_expander import GraphExpander


class Retriever:
    """Orchestrates vector search across collections, applies metadata filters,
    optionally expands results via graph traversal, and assembles context."""

    def __init__(self, store: VectorStore, embedder: EmbedderClient,
                 top_k: int = 10, graph_expander: GraphExpander | None = None):
        self._store = store
        self._embedder = embedder
        self._top_k = top_k
        self._graph_expander = graph_expander

    def retrieve(self, query: str, collections: list[str],
                 metadata_filter: dict | None = None,
                 graph_expansion: bool = False) -> list[SearchResult]:
        """Embed query, search all specified collections, optionally expand via graph,
        merge + deduplicate results."""
        query_vec = self._embedder.embed(query)

        all_results: list[SearchResult] = []
        for collection in collections:
            results = self._store.search(
                collection=collection,
                query_vector=query_vec,
                top_k=self._top_k,
                filter=metadata_filter,
            )
            all_results.extend(results)

        # Graph expansion (only for collections with cross-links, i.e. OKF)
        if graph_expansion and self._graph_expander:
            for collection in collections:
                expanded = self._graph_expander.expand(all_results, collection)
                all_results.extend(expanded)

        # Deduplicate by ID
        seen_ids = set()
        unique_results = []
        for r in all_results:
            if r.id not in seen_ids:
                seen_ids.add(r.id)
                unique_results.append(r)

        # Sort by score ascending (LanceDB returns distance — lower is better)
        unique_results.sort(key=lambda r: r.score)
        return unique_results[:self._top_k]

    def retrieve_and_assemble(self, query: str, collections: list[str],
                               metadata_filter: dict | None = None,
                               graph_expansion: bool = False) -> str:
        """Retrieve results and format them as a context string for the LLM."""
        results = self.retrieve(query, collections, metadata_filter, graph_expansion)

        parts = []
        for r in results:
            source = r.metadata.get("source_type", "unknown")
            title = r.metadata.get("title", r.metadata.get("subject", ""))
            header = f"[{source}]"
            if title:
                header += f" {title}"
            parts.append(f"{header}\n{r.text}")

        return "\n\n---\n\n".join(parts) if parts else "(no results found)"