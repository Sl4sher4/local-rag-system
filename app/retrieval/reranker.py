import re
from typing import Optional
import torch
from FlagEmbedding import FlagReranker
from app.core.config import settings

_PREFIX_TAG_RE = re.compile(r"^\[Bölüm:[^\]]+\]\s*", flags=re.MULTILINE)


class DocumentReranker:
    def __init__(self):
        self._ranker: Optional[FlagReranker] = None
        self.has_cuda: bool = torch.cuda.is_available()

    @property
    def ranker(self) -> FlagReranker:
        """Modeli ilk kullanımda veya sunucu açılışında (lifespan) belleğe yükler."""
        if self._ranker is None:
            self.has_cuda = torch.cuda.is_available()
            print(f"[Reranker] {settings.RERANKER_MODEL} yükleniyor...", flush=True)
            kwargs = {"use_fp16": settings.USE_FP16 and self.has_cuda}
            if settings.RERANKER_DEVICE:
                kwargs["devices"] = settings.RERANKER_DEVICE
            self._ranker = FlagReranker(settings.RERANKER_MODEL, **kwargs)
        return self._ranker

    def load(self) -> None:
        _ = self.ranker

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 4,
        min_score: float = 0.0005
    ) -> list[dict]:
        """
        Aday dokümanları Cross-Encoder ile puanlar.
        Farklı dil çiftlerinde (saf Türkçe sorgu -> İngilizce metin) BGE-Reranker
        sigmoid skorları 0.001-0.05 bandında yoğunlaşabildiği için düşük eşik (0.0005)
        ve en iyi adayları sıfırlamama (fallback) koruması uygular.
        """
        if not candidates:
            return []

        rnk = self.ranker
        batch_size = 16 if self.has_cuda else 4
        # Üst veri başlık etiketinin Cross-Encoder dikkatini dağıtmaması için saf metni puanla
        pairs = [[query, _PREFIX_TAG_RE.sub("", doc["text"]).strip() or doc["text"]] for doc in candidates]
        scores = rnk.compute_score(
            pairs,
            batch_size=batch_size,
            max_length=1024,
            normalize=True
        )

        if isinstance(scores, (float, int)):
            scores = [float(scores)]

        scored_docs = []
        for doc, score in zip(candidates, scores):
            scored_docs.append({
                "id": doc.get("id"),
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": float(score)
            })

        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        filtered_docs = [doc for doc in scored_docs if doc["score"] >= min_score]

        # Qdrant RRF güçlü adaylar bulmuşken dil farkı nedeniyle tüm liste elenirse en yüksek skorlu ilk 3 adayı koru
        if not filtered_docs and scored_docs:
            return scored_docs[: min(3, top_k)]

        return filtered_docs[:top_k]


reranker = DocumentReranker()
