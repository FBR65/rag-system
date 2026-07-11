import json
import lancedb
import pyarrow as pa
from rag.store.base import SearchResult

METADATA_COLUMNS = ["source_type", "type", "file_path", "file_name",
                     "title", "timestamp"]
LIST_COLUMNS = ["tags", "links"]


class LanceDBStore:
    """LanceDB implementation of VectorStore protocol.

    Stores metadata as structured Arrow columns for queryability:
    - source_type, type, file_path, file_name, title, timestamp (string)
    - tags, links (list[string])
    - metadata (string: JSON catch-all for remaining fields)
    """

    def __init__(self, config):
        self._config = config
        self._db = lancedb.connect(config.path)
        self._tables: dict[str, object] = {}

    def _build_schema(self, dimension: int) -> pa.Schema:
        fields = [
            pa.field("id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dimension)),
            pa.field("text", pa.string()),
        ]
        for col in METADATA_COLUMNS:
            fields.append(pa.field(col, pa.string()))
        for col in LIST_COLUMNS:
            fields.append(pa.field(col, pa.list_(pa.string())))
        fields.append(pa.field("metadata", pa.string()))
        return pa.schema(fields)

    def create_collection(self, name: str, dimension: int) -> None:
        if name in self._db.table_names():
            self._tables[name] = self._db.open_table(name)
            return
        schema = self._build_schema(dimension)
        self._db.create_table(name, schema=schema, mode="overwrite")
        self._tables[name] = self._db.open_table(name)

    def _get_table(self, collection: str):
        table = self._tables.get(collection)
        if table is None:
            table = self._db.open_table(collection)
            self._tables[collection] = table
        return table

    def add(self, collection: str, ids: list[str], vectors: list[list[float]],
            texts: list[str], metadata: list[dict]) -> None:
        table = self._get_table(collection)

        cols = {
            "id": pa.array(ids, type=pa.string()),
            "vector": pa.array(vectors, type=pa.list_(pa.float32())),
            "text": pa.array(texts, type=pa.string()),
        }
        for col in METADATA_COLUMNS:
            cols[col] = pa.array([str(m.get(col, "")) if m.get(col) is not None else "" for m in metadata],
                                  type=pa.string())
        for col in LIST_COLUMNS:
            cols[col] = pa.array([list(m.get(col, [])) if m.get(col) else [] for m in metadata],
                                 type=pa.list_(pa.string()))
        reserved = set(METADATA_COLUMNS) | set(LIST_COLUMNS)
        cols["metadata"] = pa.array(
            [json.dumps({k: v for k, v in m.items() if k not in reserved}) for m in metadata],
            type=pa.string(),
        )

        names = ["id", "vector", "text", *METADATA_COLUMNS, *LIST_COLUMNS, "metadata"]
        data = pa.Table.from_arrays([cols[n] for n in names], names=names)
        table.add(data)

    def _build_where_clause(self, filter: dict) -> str:
        conditions = []
        for k, v in filter.items():
            if k in LIST_COLUMNS:
                if isinstance(v, list):
                    for item in v:
                        conditions.append(f"ARRAY_CONTAINS({k}, '{item}')")
                else:
                    conditions.append(f"ARRAY_CONTAINS({k}, '{v}')")
            else:
                conditions.append(f"{k} = '{v}'")
        return " AND ".join(conditions)

    def _row_to_search_result(self, row: dict) -> SearchResult:
        meta = {}
        for col in METADATA_COLUMNS:
            if col in row and row[col] is not None:
                meta[col] = row[col]
        for col in LIST_COLUMNS:
            if col in row and row[col] is not None:
                meta[col] = list(row[col])
        json_meta = row.get("metadata", "")
        if json_meta:
            try:
                extra = json.loads(json_meta)
                meta.update(extra)
            except (json.JSONDecodeError, TypeError):
                pass

        return SearchResult(
            id=row["id"],
            score=row.get("_distance", 0.0),
            text=row["text"],
            metadata=meta,
        )

    def search(self, collection: str, query_vector: list[float], top_k: int = 10,
               filter: dict | None = None) -> list[SearchResult]:
        table = self._get_table(collection)

        q = table.search(query_vector).limit(top_k)
        if filter:
            where = self._build_where_clause(filter)
            q = q.where(where)

        results = q.to_list()
        return [self._row_to_search_result(row) for row in results]

    def search_by_metadata(self, collection: str, filter: dict,
                           top_k: int = 10) -> list[SearchResult]:
        """Metadata-only search (no vector). Used for graph expansion."""
        table = self._get_table(collection)
        where = self._build_where_clause(filter)

        schema = table.schema
        dim = schema.field("vector").type.list_size
        zero_vec = [0.0] * dim

        q = table.search(zero_vec).where(where).limit(top_k)
        results = q.to_list()

        out = []
        for row in results:
            sr = self._row_to_search_result(row)
            sr.score = 0.0
            out.append(sr)
        return out

    def delete(self, collection: str, ids: list[str]) -> None:
        table = self._get_table(collection)
        table.delete('id IN (' + ','.join(f'"{i}"' for i in ids) + ')')

    def drop_collection(self, name: str) -> None:
        if name in self._db.table_names():
            self._db.drop_table(name)
        self._tables.pop(name, None)