import re
import uuid
from collections import Counter
from typing import Optional
from qdrant_client import QdrantClient, models
from app.core.config import settings

_BOLUM_TAG_RE = re.compile(r"^\[Bölüm:[^\]]+\]\s*", flags=re.MULTILINE)


def _stitch_two_texts(left: str, right: str) -> str:
    """Ardışık iki komşu parçayı aralarındaki karakter örtüşmesini (overlap) temizleyerek birleştirir."""
    if not left:
        return right
    if not right:
        return left
    right_body = _BOLUM_TAG_RE.sub("", right).strip() or right
    max_ov = min(400, len(left), len(right_body))
    for length in range(max_ov, 12, -1):
        if left.endswith(right_body[:length]):
            return left + right_body[length:]
    return left + "\n\n" + right_body


def _merge_page_labels(labels: list) -> int | str:
    nums: list[int] = []
    for lb in labels:
        for n in re.findall(r"\d+", str(lb)):
            nums.append(int(n))
    if not nums:
        return 1
    lo, hi = min(nums), max(nums)
    return lo if lo == hi else f"{lo}-{hi}"


class LocalVectorStore:
    def __init__(self, path: Optional[str] = None, collection_name: Optional[str] = None):
        self.path = path or settings.QDRANT_PATH
        self.collection_name = collection_name or settings.COLLECTION_NAME
        self._client: Optional[QdrantClient] = None

    @property
    def client(self) -> QdrantClient:
        """İstemciyi ilk erişimde tembel (lazy) olarak başlatır; import anında .lock kilidi oluşturmaz."""
        if self._client is None:
            if self.path == ":memory:":
                self._client = QdrantClient(location=":memory:")
            else:
                self._client = QdrantClient(path=self.path)
            self._ensure_collection()
        return self._client

    def initialize(self) -> None:
        """Sunucu açılışında (lifespan) bağlantıyı ve koleksiyonu hazırlar."""
        _ = self.client

    def close(self) -> None:
        """Sunucu kapanışında Qdrant dosya kilidini güvenli biçimde serbest bırakır."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def _ensure_collection(self) -> None:
        """Koleksiyon yoksa Dense (1024 boyut) + Sparse yapılandırmasıyla oluşturur."""
        assert self._client is not None
        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=1024,
                        distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams()
                }
            )

    def delete_by_source(self, source_name: str) -> None:
        """Aynı PDF tekrar yüklendiğinde veya silindiğinde eski parçaları temizler."""
        if not source_name:
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source_name)
                        )
                    ]
                )
            )
        )

    def clear_all(self) -> None:
        """Koleksiyonu tamamen sıfırlar ve yeniden oluşturur."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self._ensure_collection()

    def list_sources(self) -> list[dict]:
        """Veritabanında kayıtlı olan tüm dokümanları ve parça sayılarını listeler."""
        counts: Counter[str] = Counter()
        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=None,
                limit=256,
                offset=offset,
                with_payload=["source"],
                with_vectors=False
            )
            for rec in records:
                src = (rec.payload or {}).get("source") or "Bilinmeyen Doküman"
                counts[src] += 1
            if next_offset is None:
                break
            offset = next_offset

        return [
            {"source": src, "chunks": cnt}
            for src, cnt in sorted(counts.items(), key=lambda x: x[0].lower())
        ]

    def upsert_chunks(
        self,
        chunks: list[dict],
        dense_vecs: list,
        sparse_vecs: list,
        replace_existing: bool = True
    ) -> None:
        """Metin parçalarını deterministik UUID5 ile Qdrant'a kaydeder; tekrarlı kopyaları önler."""
        if not chunks:
            return

        if replace_existing:
            sources = {
                c.get("metadata", {}).get("source")
                for c in chunks
                if c.get("metadata", {}).get("source")
            }
            for src in sources:
                self.delete_by_source(src)

        points = []
        for idx, (chunk, d_vec, s_vec) in enumerate(zip(chunks, dense_vecs, sparse_vecs)):
            meta = chunk.get("metadata", {})
            raw_id = chunk.get("chunk_id") or f"{meta.get('source', 'doc')}_chunk_{idx}"
            det_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_id))

            points.append(
                models.PointStruct(
                    id=det_id,
                    vector={
                        "dense": d_vec,
                        "sparse": models.SparseVector(
                            indices=s_vec["indices"],
                            values=s_vec["values"]
                        )
                    },
                    payload={
                        "text": chunk["text"],
                        "source": meta.get("source", ""),
                        "page": meta.get("page", 1),
                        "parent_page": meta.get("parent_page", meta.get("page", 1)),
                        "section": meta.get("section", ""),
                        "chunk_index": meta.get("chunk_index", idx),
                        "parent_id": meta.get("parent_id", ""),
                        "parent_text": meta.get("parent_text", ""),
                    }
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    def hybrid_search(
        self,
        dense_query: list,
        sparse_query: dict,
        limit: int = 10,
        prefetch_limit: Optional[int] = None,
        source_filter: Optional[str] = None
    ) -> list[dict]:
        """Geniş aday havuzlu (prefetch) Dense + Sparse aramayı RRF ile birleştirir."""
        fetch_k = prefetch_limit or max(30, limit * 3)

        q_filter = None
        if source_filter:
            q_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source_filter)
                    )
                ]
            )

        prefetches = [
            models.Prefetch(
                query=dense_query,
                using="dense",
                limit=fetch_k,
                filter=q_filter
            )
        ]

        if sparse_query.get("indices"):
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_query["indices"],
                        values=sparse_query["values"]
                    ),
                    using="sparse",
                    limit=fetch_k,
                    filter=q_filter
                )
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit
        )
        return [
            {
                "id": str(point.id),
                "text": point.payload["text"],
                "rrf_score": float(point.score) if point.score is not None else 0.0,
                "metadata": {
                    "source": point.payload.get("source"),
                    "page": point.payload.get("page"),
                    "parent_page": point.payload.get("parent_page"),
                    "section": point.payload.get("section", ""),
                    "chunk_index": point.payload.get("chunk_index"),
                    "parent_id": point.payload.get("parent_id", ""),
                    "parent_text": point.payload.get("parent_text", ""),
                }
            }
            for point in results.points
        ]

    def expand_context_chunks(
        self,
        top_chunks: list[dict],
        neighbor_window: int = 1,
        max_expanded_chars: int = 2800,
    ) -> list[dict]:
        """
        Small-to-Big (Parent-Child & Komşu Pencere) Bağlam Genişletici:
        - Yeni yüklenen belgelerde Child parçayı tam 'parent_text' (~2000 kar.) bloğuna yükseltir
          ve aynı Parent'a ait kardeş parçaları tek blokta birleştirir.
        - Önceden yüklenmiş (parent_text olmayan) belgelerde ise Qdrant'tan komşu parçaları
          (chunk_index ± 1) çekip overlap tekrarı olmadan birleştirir.
        """
        if not top_chunks:
            return []

        expanded_list: list[dict] = []
        seen_parent_groups: dict[str, dict] = {}
        seen_neighbor_centers: set[tuple[str, int]] = set()

        for item in top_chunks:
            meta = dict(item.get("metadata") or {})
            source = meta.get("source") or ""
            parent_id = meta.get("parent_id") or ""
            parent_text = meta.get("parent_text") or ""

            # Durum 1: Doğrudan Parent-Child hiyerarşisine sahip parça
            if parent_id and parent_text:
                group_key = f"{source}::{parent_id}"
                if group_key in seen_parent_groups:
                    existing = seen_parent_groups[group_key]
                    if item["text"] not in existing["text"]:
                        existing["text"] = existing["text"] + "\n\n" + item["text"]
                    existing["score"] = max(existing["score"], item["score"])
                    existing["metadata"]["child_matches"] = existing["metadata"].get("child_matches", 1) + 1
                    continue

                meta["expansion_mode"] = "parent_block"
                meta["child_matches"] = 1
                if meta.get("parent_page"):
                    meta["child_page"] = meta.get("page")
                    meta["page"] = meta["parent_page"]

                enriched = {
                    **item,
                    "expanded_text": parent_text,
                    "metadata": meta,
                }
                seen_parent_groups[group_key] = enriched
                expanded_list.append(enriched)
                continue

            # Durum 2: Önceden yüklenmiş belgeler için Qdrant Komşu Pencere (chunk_index ± neighbor_window)
            c_idx = meta.get("chunk_index")
            if source and isinstance(c_idx, int) and neighbor_window > 0:
                if any((source, c_idx + d) in seen_neighbor_centers for d in (-1, 0, 1)):
                    # Zaten bitişik komşunun penceresine dahil edildiyse tekrar şişirme
                    pass
                seen_neighbor_centers.add((source, c_idx))

                try:
                    records, _ = self.client.scroll(
                        collection_name=self.collection_name,
                        scroll_filter=models.Filter(
                            must=[
                                models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                                models.FieldCondition(
                                    key="chunk_index",
                                    range=models.Range(
                                        gte=max(0, c_idx - neighbor_window),
                                        lte=c_idx + neighbor_window,
                                    ),
                                ),
                            ]
                        ),
                        limit=neighbor_window * 2 + 3,
                        with_payload=True,
                        with_vectors=False,
                    )
                    neighbors = sorted(
                        records,
                        key=lambda r: (r.payload or {}).get("chunk_index", 0),
                    )
                    if len(neighbors) > 1:
                        stitched = ""
                        pages_acc = []
                        for rec in neighbors:
                            pl = rec.payload or {}
                            t_part = pl.get("text", "")
                            if not t_part:
                                continue
                            candidate = _stitch_two_texts(stitched, t_part) if stitched else t_part
                            if len(candidate) <= max_expanded_chars or not stitched:
                                stitched = candidate
                                pages_acc.append(pl.get("page", meta.get("page", 1)))

                        meta["child_page"] = meta.get("page")
                        meta["page"] = _merge_page_labels(pages_acc) if pages_acc else meta.get("page")
                        meta["expansion_mode"] = "neighbor_window"
                        meta["neighbor_count"] = len(pages_acc)
                        expanded_list.append({
                            **item,
                            "expanded_text": stitched or item["text"],
                            "metadata": meta,
                        })
                        continue
                except Exception:
                    pass

            meta["expansion_mode"] = "single"
            expanded_list.append({
                **item,
                "expanded_text": item["text"],
                "metadata": meta,
            })

        expanded_list.sort(key=lambda x: x["score"], reverse=True)
        return expanded_list

    def fetch_document_chunks(
        self,
        source_name: Optional[str] = None,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
        max_blocks: int = 14,
    ) -> list[dict]:
        """
        Ders Notu Hazırlayıcı için belirli bir dokümanın (veya sayfa/slayt aralığının) parçalarını
        kronolojik sırayla getirir, aynı Parent altındaki tekrarları birleştirir ve çok uzun
        belgelerde tüm bölümleri dengeli kapsayacak şekilde örnekler.
        """
        q_filter = None
        if source_name:
            q_filter = models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source_name))]
            )

        all_records = []
        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=q_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            all_records.extend(records)
            if next_offset is None:
                break
            offset = next_offset

        if not all_records:
            return []

        def _first_page_num(val) -> int:
            nums = re.findall(r"\d+", str(val or "1"))
            return int(nums[0]) if nums else 1

        def _page_span_nums(val) -> tuple[int, int]:
            nums = [int(n) for n in re.findall(r"\d+", str(val or "1"))]
            if not nums:
                return (1, 1)
            return (min(nums), max(nums))

        # Kronolojik sırala: (doküman, sayfa, chunk_index)
        all_records.sort(
            key=lambda r: (
                str((r.payload or {}).get("source") or ""),
                _first_page_num((r.payload or {}).get("page")),
                int((r.payload or {}).get("chunk_index") or 0),
            )
        )

        # Sayfa aralığı filtresi varsa uygula (önce tam aralık içi, boş kalırsa kesişenler)
        strict_records = []
        overlap_records = []
        for rec in all_records:
            pl = rec.payload or {}
            p_lo, p_hi = _page_span_nums(pl.get("page"))
            if start_page is not None and p_hi < start_page:
                continue
            if end_page is not None and p_lo > end_page:
                continue
            overlap_records.append(rec)
            if (start_page is None or p_lo >= start_page) and (end_page is None or p_hi <= end_page):
                strict_records.append(rec)

        filtered_records = strict_records if strict_records else overlap_records

        if not filtered_records:
            return []

        # Parent bazlı tekilleştirme (aynı 2000 kr Parent bloğunu iki kez ekleme)
        blocks: list[dict] = []
        seen_parents: set[str] = set()
        for rec in filtered_records:
            pl = rec.payload or {}
            src = pl.get("source") or ""
            p_id = pl.get("parent_id") or ""
            p_txt = pl.get("parent_text") or ""
            raw_txt = pl.get("text") or ""
            if not raw_txt.strip():
                continue

            if p_id and p_txt:
                g_key = f"{src}::{p_id}"
                if g_key in seen_parents:
                    continue
                seen_parents.add(g_key)
                eff_page = pl.get("parent_page") or pl.get("page", 1)
                # Sayfa aralığı dar seçildiyse parent_page aralığın dışına taşmasın diye child page etiketini koru
                if start_page is not None or end_page is not None:
                    eff_page = pl.get("page", 1)
                blocks.append(
                    {
                        "id": str(rec.id),
                        "text": raw_txt,
                        "expanded_text": p_txt,
                        "score": 1.0,
                        "metadata": {
                            "source": src,
                            "page": eff_page,
                            "child_page": pl.get("page", 1),
                            "section": pl.get("section", ""),
                            "chunk_index": pl.get("chunk_index", 0),
                            "expansion_mode": "parent_block",
                        },
                    }
                )
            else:
                blocks.append(
                    {
                        "id": str(rec.id),
                        "text": raw_txt,
                        "expanded_text": raw_txt,
                        "score": 1.0,
                        "metadata": {
                            "source": src,
                            "page": pl.get("page", 1),
                            "child_page": pl.get("page", 1),
                            "section": pl.get("section", ""),
                            "chunk_index": pl.get("chunk_index", 0),
                            "expansion_mode": "single",
                        },
                    }
                )

        if len(blocks) <= max_blocks:
            return blocks

        # Uzun belge/aralıkta başı, ortası ve sonu eşit temsil eden dengeli (stratified) örnekleme
        n = len(blocks)
        indices = sorted({int(round(i * (n - 1) / float(max(1, max_blocks - 1)))) for i in range(max_blocks)})
        return [blocks[i] for i in indices]


vector_store = LocalVectorStore()
