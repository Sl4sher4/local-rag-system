import math
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Optional

from app.core.config import settings

_WS_RE = re.compile(r"\s+")
_PUNCT_TRIM_RE = re.compile(r"[^\wçğıöşüÇĞİÖŞÜ0-9\s]", flags=re.UNICODE)


def normalize_cache_query(question: str) -> str:
    """Büyük/küçük harf ve fazla boşluk farklarını temizleyerek kararlı sorgu anahtarı üretir."""
    cleaned = _WS_RE.sub(" ", (question or "").strip().lower())
    return cleaned


def _l2_normalize_and_variance(vec: list[float]) -> tuple[list[float], bool]:
    """
    Vektörü birim uzunluğa (L2=1.0) normalize eder ve sabit (varyanssız) test vektörlerini tespit eder.
    Sabit vektörlerde (ör. birim testlerdeki [0.5]*1024) yalnızca birebir metin eşleşmesine izin verilir.
    """
    if not vec:
        return [], False
    n = len(vec)
    mean = sum(vec) / float(n)
    variance = sum((x - mean) ** 2 for x in vec) / float(n)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0] * n, False
    unit_vec = [x / norm for x in vec]
    return unit_vec, variance > 1e-7


def _cosine_unit(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


class SemanticQueryCache:
    """
    BGE-M3 yoğun (Dense) vektör kosinüs benzerliği (>= 0.96) tabanlı, kapsam (scope) korumalı,
    LRU tahliyeli ve belge/veritabanı değişiminde otomatik sıfırlanan Anlamsal Önbellek.
    """

    def __init__(
        self,
        threshold: Optional[float] = None,
        max_size: Optional[int] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self._threshold = float(threshold if threshold is not None else settings.SEMANTIC_CACHE_THRESHOLD)
        self._max_size = int(max_size if max_size is not None else settings.SEMANTIC_CACHE_MAX_SIZE)
        self._hits = 0
        self._misses = 0
        self._invalidations = 0
        self._last_invalidation_reason: Optional[str] = None

    @property
    def threshold(self) -> float:
        return self._threshold

    @staticmethod
    def build_scope_key(
        source_filter: Optional[str] = None,
        use_tool_router: bool = True,
        use_parent_context: bool = True,
    ) -> str:
        src = (source_filter or "__ALL__").strip().lower()
        return f"src={src}|router={int(bool(use_tool_router))}|parent={int(bool(use_parent_context))}"

    def _encode_single(
        self,
        norm_q: str,
        encode_fn: Optional[Callable[[list[str]], tuple[list[list[float]], Any]]] = None,
    ) -> tuple[list[float], bool]:
        if encode_fn is None:
            from app.retrieval.embedder import embedder
            encode_fn = embedder.encode
        dense_vecs, _ = encode_fn([norm_q])
        raw_vec = list(dense_vecs[0]) if dense_vecs else []
        return _l2_normalize_and_variance(raw_vec)

    def lookup(
        self,
        question: str,
        scope_key: str,
        encode_fn: Optional[Callable[[list[str]], tuple[list[list[float]], Any]]] = None,
        min_similarity: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Aynı kapsamda (scope_key) >= threshold kosinüs benzerliğine sahip önbellek kaydını arar.
        Eşleşme bulunursa yanıt kopyasını ve benzerlik meta verisini döndürür.
        """
        norm_q = normalize_cache_query(question)
        if not norm_q:
            return None

        t0 = time.perf_counter()
        eff_threshold = float(min_similarity if min_similarity is not None else self._threshold)

        # 1) Hızlı tam metin eşleşmesi (0 ms vektör maliyeti)
        exact_id = f"{scope_key}::{_PUNCT_TRIM_RE.sub('', norm_q).strip()}"
        with self._lock:
            exact_entry = self._entries.get(exact_id)
            if exact_entry is not None:
                self._entries.move_to_end(exact_id)
                exact_entry["hit_count"] += 1
                self._hits += 1
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "payload": dict(exact_entry["payload"]),
                    "cache_meta": {
                        "hit": True,
                        "match_type": "exact",
                        "similarity": 1.0,
                        "matched_question": exact_entry["question"],
                        "lookup_ms": elapsed_ms,
                        "hit_count": exact_entry["hit_count"],
                    },
                }
            has_scope_candidates = any(v["scope_key"] == scope_key for v in self._entries.values())

        if not has_scope_candidates:
            with self._lock:
                self._misses += 1
            return None

        # 2) BGE-M3 vektör kosinüs benzerliği kontrolü
        unit_vec, has_real_variance = self._encode_single(norm_q, encode_fn=encode_fn)
        if not unit_vec or not has_real_variance:
            with self._lock:
                self._misses += 1
            return None

        best_key: Optional[str] = None
        best_sim = -1.0
        with self._lock:
            for k, entry in self._entries.items():
                if entry["scope_key"] != scope_key or not entry["has_variance"]:
                    continue
                sim = _cosine_unit(unit_vec, entry["unit_vec"])
                if sim > best_sim:
                    best_sim = sim
                    best_key = k

            if best_key is not None and best_sim >= eff_threshold:
                matched = self._entries[best_key]
                self._entries.move_to_end(best_key)
                matched["hit_count"] += 1
                self._hits += 1
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "payload": dict(matched["payload"]),
                    "cache_meta": {
                        "hit": True,
                        "match_type": "semantic",
                        "similarity": round(best_sim, 4),
                        "matched_question": matched["question"],
                        "lookup_ms": elapsed_ms,
                        "hit_count": matched["hit_count"],
                    },
                }

            self._misses += 1
            return None

    def store(
        self,
        question: str,
        scope_key: str,
        payload: dict[str, Any],
        encode_fn: Optional[Callable[[list[str]], tuple[list[list[float]], Any]]] = None,
    ) -> bool:
        """Hatasız tamamlanmış yanıtı vektörüyle birlikte LRU önbelleğe kaydeder."""
        norm_q = normalize_cache_query(question)
        answer_txt = str(payload.get("answer") or "").strip()
        if not norm_q or not answer_txt:
            return False
        # Hata veya devre kesici mesajlarını önbelleğe alma
        lower_ans = answer_txt.lower()
        if "hata oluştu" in lower_ans or "halüsinasyon önleme" in lower_ans:
            return False

        unit_vec, has_real_variance = self._encode_single(norm_q, encode_fn=encode_fn)
        entry_id = f"{scope_key}::{_PUNCT_TRIM_RE.sub('', norm_q).strip()}"
        clean_payload = {k: v for k, v in payload.items() if k != "cache_hit"}

        with self._lock:
            if entry_id in self._entries:
                self._entries.move_to_end(entry_id)
            self._entries[entry_id] = {
                "question": question.strip(),
                "norm_q": norm_q,
                "scope_key": scope_key,
                "unit_vec": unit_vec,
                "has_variance": has_real_variance,
                "payload": clean_payload,
                "created_at": time.time(),
                "hit_count": 0,
            }
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)
        return True

    def clear(self, reason: str = "manual") -> int:
        """Belge yüklendiğinde/silindiğinde veya talimat değiştiğinde bayat yanıtları temizler."""
        with self._lock:
            removed = len(self._entries)
            self._entries.clear()
            self._invalidations += 1
            self._last_invalidation_reason = reason
            return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round((self._hits / total) * 100.0, 1) if total > 0 else 0.0
            return {
                "enabled": bool(settings.ENABLE_SEMANTIC_CACHE),
                "threshold": self._threshold,
                "max_size": self._max_size,
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_percent": hit_rate,
                "invalidations": self._invalidations,
                "last_invalidation_reason": self._last_invalidation_reason,
            }


semantic_cache = SemanticQueryCache()
