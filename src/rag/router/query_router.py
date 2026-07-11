import json
from dataclasses import dataclass, field
from rag.llm.client import LLMClient
from rag.config import CollectionConfig, GraphExpansionConfig

ROUTER_SYSTEM_PROMPT = """\
You are a query router for a RAG system. Your job is to determine:
1. Which knowledge collections should be searched for a given user query.
2. Whether metadata filters should be applied (e.g. only type=policy from OKF).
3. Whether graph expansion via cross-links should be enabled.

Available collections:
- {okf}: Company knowledge in OKF format — policies, concepts, how-tos, internal documentation. \
Has cross-links between documents, enabling graph expansion.
- {emails}: Emails — correspondence, decisions discussed via email, announcements.
- {blogs}: Blog posts and external articles — industry news, technical blogs.

Metadata filter keys (for OKF): type (concept, policy, how-to, etc.), tags (list of strings).

Rules:
1. Analyze the user query and determine which collection(s) are relevant.
2. Return 1-3 collections. Never return an empty list.
3. If unsure, include "{okf}" as a safe default.
4. Set metadata_filter to narrow results if the query asks for a specific document type \
(e.g. {{"type": "policy"}} for policy questions). Empty dict {{}} means no filter.
5. Set graph_expansion to true ONLY if okf_knowledge is in collections AND the query \
would benefit from related/linked context (e.g. "explain the relationship between X and Y", \
"what is connected to this policy"). Set to false for simple lookups.

Respond ONLY as JSON, no markdown:
{{"collections": ["collection_name"], "metadata_filter": {{}}, "graph_expansion": false, "reasoning": "one sentence why"}}
"""


@dataclass
class RouterResult:
    collections: list[str]
    metadata_filter: dict = field(default_factory=dict)
    graph_expansion: bool = False
    reasoning: str = ""


class QueryRouter:
    """LLM-based query router. Classifies queries, selects collections,
    sets metadata filters, and decides on graph expansion."""

    def __init__(self, llm_client: LLMClient, collections: CollectionConfig,
                 graph_expansion_config: GraphExpansionConfig):
        self._llm = llm_client
        self._collections = collections
        self._graph_cfg = graph_expansion_config
        self._system_prompt = ROUTER_SYSTEM_PROMPT.format(
            okf=collections.okf,
            emails=collections.emails,
            blogs=collections.blogs,
        )

    def route(self, query: str) -> RouterResult:
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": query},
        ]
        raw = self._llm.chat(messages, temperature=0.0, max_tokens=300)

        try:
            parsed = json.loads(raw.strip())
        except json.JSONDecodeError:
            return RouterResult(
                collections=[self._collections.okf, self._collections.emails, self._collections.blogs],
                metadata_filter={},
                graph_expansion=False,
                reasoning="JSON parse failed — fallback to all collections",
            )

        collections = parsed.get("collections", [self._collections.okf])
        metadata_filter = parsed.get("metadata_filter", {})
        graph_expansion = parsed.get("graph_expansion", False)

        # Guard: graph expansion only valid when okf_knowledge is in collections
        if graph_expansion and self._collections.okf not in collections:
            graph_expansion = False

        # Guard: respect global config
        if not self._graph_cfg.enabled:
            graph_expansion = False

        return RouterResult(
            collections=collections,
            metadata_filter=metadata_filter,
            graph_expansion=graph_expansion,
            reasoning=parsed.get("reasoning", ""),
        )