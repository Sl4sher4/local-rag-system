import json
import re
from typing import Optional

import ollama

from app.core.config import settings
from app.core.error_logger import log_error
from app.generation.llm import sanitize_prompt_injection

_TOC_OR_INDEX_RE = re.compile(
    r"(?:\bINDEXES\b|\bTABLE OF CONTENTS\b|\.{4,}\s*\d+|\bGLOSSARY\b.*?\d+,\s*\d+)",
    flags=re.IGNORECASE,
)


def is_stub_or_index_chunk(chunk: dict) -> bool:
    """Parçanın gerçek içerik yerine yalnızca İçindekiler / İndeks sayfa listesi olup olmadığını tespit eder."""
    sec = (chunk.get("metadata", {}).get("section") or "").upper()
    txt = chunk.get("text", "")
    if "INDEX" in sec or "CONTENTS" in sec:
        return True
    if _TOC_OR_INDEX_RE.search(txt[:400]):
        return True
    return False


def needs_agentic_review(
    sub_queries: list[str],
    per_subquery_results: list[list[dict]],
    confidence_threshold: float = 0.75,
) -> tuple[bool, str, float]:
    """
    Hızlı nicel kalite kapısı (0 ms):
    - Herhangi bir alt sorgu hiç aday bulamadıysa,
    - En iyi Cross-Encoder skoru eşik değerin (< 0.75) altındaysa,
    - Veya en iyi parça yalnızca İndeks/İçindekiler sayfasıysa Agentic incelemeyi tetikler.
    """
    if not per_subquery_results:
        return True, "İlk aramada hiçbir aday parça bulunamadı.", 0.0

    min_top_score = 1.0
    for idx, sq_top in enumerate(per_subquery_results):
        sq_label = sub_queries[idx][:60] if idx < len(sub_queries) else f"Alt sorgu #{idx + 1}"
        if not sq_top:
            return True, f"'{sq_label}' için eşik üstü kanıt bulunamadı.", 0.0

        top_doc = sq_top[0]
        top_score = float(top_doc.get("score", 0.0))
        min_top_score = min(min_top_score, top_score)

        if is_stub_or_index_chunk(top_doc):
            return True, f"İlk sıradaki parça gerçek içerik yerine İndeks/İçindekiler sayfasına ait ('{sq_label}').", top_score

        if top_score < confidence_threshold:
            return True, f"Reranker güven skoru düşük ({top_score:.3f} < {confidence_threshold:.2f}).", top_score

    return False, "İlk arama tüm alt sorular için yüksek güvenli kanıt sağladı.", min_top_score


def plan_agentic_rescue_queries(
    original_question: str,
    clean_sub_queries: list[str],
    current_chunks: list[dict],
) -> dict:
    """
    Mevcut parçaların soruyu yanıtlamaya yetip yetmediğini denetler; eksik kalan boyutlar için
    farklı kavramsal/akademik terimler ve İngilizce-Türkçe eş anlamlılarla 1-3 kurtarma sorgusu üretir.
    """
    safe_q, _ = sanitize_prompt_injection(original_question)

    snippets = []
    for i, c in enumerate(current_chunks[:5], start=1):
        meta = c.get("metadata", {})
        body = (c.get("text") or "")[:320].replace("\n", " ")
        snippets.append(f"[{i}] ({meta.get('source', '?')} S.{meta.get('page', '?')} | Skor:{c.get('score', 0):.3f}): {body}")

    evidence_summary = "\n".join(snippets) if snippets else "(Hiç parça bulunamadı)"

    prompt = (
        "Sen bir Self-Corrective (Öz-Denetimli) RAG Arama Planlayıcısısın.\n"
        "Aşağıdaki kullanıcı sorusunu ve 1. tur aramada bulunan doküman özetlerini incele.\n"
        "- Eğer bulunan parçalar sorunun TÜM kısımlarını doğrudan yanıtlamak için yeterliyse 'is_sufficient': true döndür.\n"
        "- Eğer parçalar yetersizse, sadece indeks/başlık içeriyorsa veya bir alt soru cevapsız kaldıysa 'is_sufficient': false yap "
        "ve Qdrant vektör veritabanında eksik bilgiyi bulmak için ilk sorgudan FARKLI eş anlamlılar, akademik kavramlar ve "
        "hem Türkçe hem İngilizce karşılıklar içeren en fazla 3 adet 'rescue_queries' (kurtarma sorgusu) üret.\n"
        "- Asla doküman dışı genel kültür cevabı yazma; yalnızca arama sorgusu planla.\n\n"
        f"Kullanıcı Sorusu: {safe_q}\n"
        f"Alt Sorular: {json.dumps(clean_sub_queries, ensure_ascii=False)}\n\n"
        f"1. Turda Bulunan Parçalar:\n{evidence_summary}\n\n"
        'JSON Şeması: {"is_sufficient": false, "missing_aspect": "Kısa Türkçe açıklama", "rescue_queries": ["...", "..."]}'
    )

    try:
        res = ollama.chat(
            model=settings.OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={
                "temperature": 0.0,
                "num_predict": 260,
                "num_ctx": 3072,
            },
        )
        parsed = json.loads(res["message"]["content"])
        is_suff = bool(parsed.get("is_sufficient", False))
        missing = str(parsed.get("missing_aspect") or "").strip()
        raw_rq = parsed.get("rescue_queries") or []
        if not isinstance(raw_rq, list):
            raw_rq = []

        cleaned_rq = []
        existing_lower = {sq.lower() for sq in clean_sub_queries}
        for rq in raw_rq[:3]:
            rq_str = sanitize_prompt_injection(str(rq).strip())[0]
            if len(rq_str) >= 6 and rq_str.lower() not in existing_lower:
                cleaned_rq.append(rq_str)
                existing_lower.add(rq_str.lower())

        return {
            "is_sufficient": is_suff or len(cleaned_rq) == 0,
            "missing_aspect": missing or ("Yeterli kanıt bulundu." if is_suff else "Alternatif terimlerle ek arama yapıldı."),
            "rescue_queries": [] if is_suff else cleaned_rq,
        }
    except Exception as exc:
        log_error(
            source="Agentic RAG Planlayıcı",
            title="Kurtarma Sorgusu Planlama Hatası",
            error=exc,
            context={"question": safe_q[:200]},
            resolution="1. tur arama sonuçlarıyla devam edildi.",
        )
        # LLM çağrısı başarısız olursa ve hiç parça yoksa temel İngilizce/Türkçe sadeleştirilmiş yedek sorgu üret
        fallback_rq = []
        if not current_chunks and clean_sub_queries:
            words = re.findall(r"[a-zA-Z0-9ğüşöçıİĞÜŞÖÇ]{4,}", safe_q)
            if words:
                fallback_rq = [" ".join(words[:6])]
        return {
            "is_sufficient": len(fallback_rq) == 0,
            "missing_aspect": "Planlayıcı geri dönüş (fallback) modunda çalıştı.",
            "rescue_queries": fallback_rq,
        }
