from rag.store.base import VectorStore, SearchResult


class GraphExpander:
    """Expands search results by following OKF cross-links.

    After vector search, the GraphExpander:
    1. Extracts cross-links from the metadata of initial search results.
    2. For each linked file_path, fetches matching chunks from the VectorDB
       via search_by_metadata (no vector needed).
    3. Deduplicates against the initial set and previously expanded results.
    4. Repeats for max_hops (multi-hop traversal), following links from
       the expanded results in each hop.
    5. Stops when max_nodes is reached or no more links to follow.

    Only meaningful for OKF knowledge (which has cross-links).
    Emails and blogs have empty links lists.
    """

    def __init__(self, store: VectorStore, max_hops: int = 1, max_nodes: int = 20):
        self._store = store
        self._max_hops = max_hops
        self._max_nodes = max_nodes

    def expand(self, initial_results: list[SearchResult],
               collection: str) -> list[SearchResult]:
        """Follow cross-links from initial results to find related chunks.

        Returns NEW results (not in initial_results) found via graph traversal.
        """
        seen_ids = {r.id for r in initial_results}
        expanded: list[SearchResult] = []

        current_results = initial_results

        for hop in range(self._max_hops):
            if len(expanded) >= self._max_nodes:
                break

            # Collect all cross-links from current results
            linked_paths = set()
            for r in current_results:
                links = r.metadata.get("links", [])
                for link in links:
                    if link and link not in linked_paths:
                        linked_paths.add(link)

            if not linked_paths:
                break

            # Fetch chunks matching linked file_paths
            next_results: list[SearchResult] = []
            for path in linked_paths:
                if len(expanded) + len(next_results) >= self._max_nodes:
                    break
                try:
                    results = self._store.search_by_metadata(
                        collection=collection,
                        filter={"file_path": path},
                        top_k=5,
                    )
                    for r in results:
                        if r.id not in seen_ids:
                            seen_ids.add(r.id)
                            expanded.append(r)
                            next_results.append(r)
                            if len(expanded) >= self._max_nodes:
                                break
                except Exception:
                    continue

            if not next_results:
                break

            current_results = next_results

        return expanded