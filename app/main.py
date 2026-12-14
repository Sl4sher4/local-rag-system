import base64
import json
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from app.core.config import settings
from app.core.error_logger import get_error_log_path, log_error, read_error_log
from app.core.vram_manager import get_vram_profile_status
from app.db.chat_store import chat_store
from app.db.postgres import company_db, validate_readonly_sql
from app.db.text_to_sql import run_text_to_sql
from app.export.report_exporter import (
    export_answer_to_markdown,
    export_answer_to_pdf_bytes,
    export_sql_results_to_excel_bytes,
    export_study_notes_to_pdf_bytes,
)
from app.ingestion.loader import load_pdf
from app.ingestion.multi_loader import IMAGE_EXTENSIONS, SUPPORTED_EXTENSIONS, load_any_document, load_web_url
from app.ingestion.vision_llm import (
    analyze_image_with_vision_llm,
    get_vision_instruction_path,
    load_vision_instruction,
    save_vision_instruction,
)
from app.ingestion.chunker import chunk_pages
from app.retrieval.agentic import (
    is_stub_or_index_chunk,
    needs_agentic_review,
    plan_agentic_rescue_queries,
)
from app.retrieval.embedder import embedder
from app.retrieval.page_renderer import get_docs_dir, render_highlighted_page
from app.retrieval.semantic_cache import semantic_cache
from app.retrieval.tool_router import route_question_with_tools
from app.retrieval.vector_store import vector_store
from app.retrieval.reranker import reranker
from app.generation.llm import (
    expand_queries_bilingual,
    generate_answer,
    get_instruction_path,
    load_system_instruction,
    save_system_instruction,
    stream_answer,
)
from app.generation.relation_checker import (
    analyze_question_relation,
    get_relation_instruction_path,
    load_relation_instruction,
    save_relation_instruction,
)
from app.generation.study_notes import (
    collect_study_note_chunks,
    generate_study_notes,
    get_study_notes_instruction_path,
    load_study_notes_instruction,
    save_study_notes_instruction,
    stream_study_notes,
)

UPLOAD_DIR = "./temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Sunucu açılışında Qdrant, PostgreSQL ve BGE modellerini hazırlar; ilk yüklemede timeout yaşanmasını önler."""
    print("[Başlangıç 1/4] Qdrant vektör veritabanı hazırlanıyor...", flush=True)
    vector_store.initialize()
    if os.environ.get("SKIP_POSTGRES_INIT") != "1":
        print("[Başlangıç 2/4] PostgreSQL kurumsal şirket veritabanı hazırlanıyor...", flush=True)
        try:
            db_stats = company_db.ensure_initialized_and_seeded()
            print(
                f"   ✅ PostgreSQL hazır ({db_stats['urun_sayisi']} ürün, "
                f"{db_stats['cari_sayisi']} cari, {db_stats['ticari_hareket_sayisi']:,} ticari hareket).",
                flush=True,
            )
        except Exception as db_exc:
            print(f"   ⚠️ PostgreSQL başlangıç uyarısı: {db_exc}", flush=True)
    if os.environ.get("SKIP_MODEL_PRELOAD") != "1":
        print("[Başlangıç 3/4] BGE-M3 Embedding modeli belleğe alınıyor...", flush=True)
        embedder.load()
        print("[Başlangıç 4/4] BGE-Reranker modeli belleğe alınıyor...", flush=True)
        reranker.load()
        print("[Hazır] Lokal Hibrit RAG + PostgreSQL Sunucusu istekleri bekliyor!", flush=True)
    try:
        yield
    finally:
        vector_store.close()
        company_db.close()


app = FastAPI(title="Lokal Hibrit RAG Sistemi", lifespan=lifespan)

# Mayın Tarlası (iframe srcdoc) ve Streamlit sayfalarından arka plan sorgu durumu
# yoklaması (polling) yapılabilmesi için yerel CORS izni
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_JOBS_LOCK = threading.Lock()
_QUERY_JOBS: dict[str, dict[str, Any]] = {}
_LATEST_JOB_ID: Optional[str] = None


@app.exception_handler(HTTPException)
async def http_exception_logger(request: Request, exc: HTTPException):
    # Basit kullanıcı girdisi / 400-404 uyarılarıyla hatalar.md'yi kirletme; yalnızca >=500 sunucu hatalarını kaydet
    if exc.status_code >= 500:
        log_error(
            source=f"FastAPI {request.method} {request.url.path}",
            title=f"HTTP {exc.status_code} Sunucu İstisnası",
            error=str(exc.detail),
            context={"path": request.url.path, "status_code": exc.status_code},
        )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_logger(request: Request, exc: Exception):
    log_error(
        source=f"FastAPI {request.method} {request.url.path}",
        title="Yakalanmayan Sunucu Hatası (500)",
        error=exc,
        context={"path": request.url.path},
    )
    return JSONResponse(status_code=500, content={"detail": str(exc)})


class ChatTurn(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    question: str
    source_filter: Optional[str] = None
    chat_history: Optional[list[ChatTurn]] = None
    use_query_expansion: Optional[bool] = None
    use_parent_context: bool = True
    use_agentic_rag: bool = True
    use_tool_router: bool = True
    use_relation_check: bool = True
    use_memory: bool = True
    use_semantic_cache: bool = True
    session_id: Optional[str] = None
    image_base64: Optional[str] = None
    image_filename: Optional[str] = None


class InstructionUpdateRequest(BaseModel):
    content: str


class PageRenderRequest(BaseModel):
    source: str
    page: int | str
    highlight_text: Optional[str] = None


class UrlIngestRequest(BaseModel):
    url: str


class SqlPreviewRequest(BaseModel):
    sql: str
    max_rows: int = 50


class ChatSessionCreateRequest(BaseModel):
    title: Optional[str] = None
    session_id: Optional[str] = None


class ChatSessionRenameRequest(BaseModel):
    title: str


class ExportReportRequest(BaseModel):
    ask_data: dict[str, Any]


class StudyNotesRequest(BaseModel):
    mode: str = "topic"
    topic: Optional[str] = None
    source_filter: Optional[str] = None
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    style: str = "comprehensive"
    extra_focus: Optional[str] = None
    max_chunks: int = 12


class StudyNotesExportRequest(BaseModel):
    note_data: dict[str, Any]


def _persist_turn_safely(request: QueryRequest, payload: dict[str, Any]) -> None:
    """session_id verilmişse soru + yanıt + tüm meta veriyi PostgreSQL app_meta şemasına kaydeder."""
    if not request.session_id or not request.use_memory:
        return
    ans = str(payload.get("answer") or "").strip()
    if not ans:
        return
    try:
        chat_store.append_turn(
            session_id=request.session_id,
            question=request.question,
            answer=ans,
            metadata=payload,
        )
    except Exception as exc:
        print(f"[ChatStore Uyarı] Sohbet oturumu kaydedilemedi: {exc}", flush=True)


def fast_split_query(question: str) -> list[str]:
    """
    Çok maddeli (1) 2) veya 1. 2.) ve çok cümleli soruları soru işaretlerini veya
    sonraki maddeleri kaybetmeden güvenli biçimde alt sorulara ayırır.
    """
    q = question.strip()
    if not q:
        return []

    has_item_1 = re.search(r"(?:^|\s)1[\)\.]\s+", q)
    has_item_2 = re.search(r"(?:^|\s)2[\)\.]\s+", q)

    if has_item_1 and has_item_2:
        _, rest = re.split(r"(?:^|\s)1[\)\.]\s+", q, maxsplit=1)
        parts = re.split(r"(?:\s+|^)(?:[2-9]|[1-9]\d+)[\)\.]\s+", rest)
        if parts and "?" in parts[-1]:
            q_head, q_tail = parts[-1].split("?", 1)
            if q_tail.strip() and "?" not in q_tail:
                parts[-1] = q_head.strip() + "?"
    else:
        raw_parts = re.split(r"(?<=\?)\s+|\n+", q)
        parts = []
        # Tek cümlede "X nedir/nelerdir ve Y ...?" şeklinde birleşik soruları da ayır
        compound_re = re.compile(
            r"^(.{12,}?\b(?:nedir|nelerdir|hangileridir|nasıldır|kimdir|açıklayınız))\s*(?:,\s*)?\bve\b\s+(.{15,})$",
            flags=re.IGNORECASE,
        )
        for rp in raw_parts:
            m = compound_re.match(rp.strip())
            if m:
                first_q = m.group(1).strip()
                if not first_q.endswith("?"):
                    first_q += "?"
                parts.append(first_q)
                parts.append(m.group(2).strip())
            else:
                parts.append(rp)

    cleaned = [p.strip(" ,;:") for p in parts if len(p.strip(" ,;:")) > 10]
    return cleaned[:8] if cleaned else [q]


def _retrieve_and_rerank_events(request: QueryRequest):
    """Arama ve rerank adımlarını gerçek zamanlı yüzde (%) ilerleme olaylarıyla birlikte yürütür."""
    yield {"type": "progress", "percent": 8, "message": "Sorgu analiz ediliyor ve alt sorulara ayrılıyor..."}
    raw_sub_queries = fast_split_query(request.question)
    history_dicts = (
        [t.model_dump() for t in request.chat_history]
        if request.chat_history
        else None
    )

    yield {"type": "progress", "percent": 20, "message": "Çok dilli arama kavramları hazırlanıyor..."}
    # (temiz_sorgu -> Reranker için, zengin_sorgu -> Qdrant Hibrit Arama için)
    query_pairs = expand_queries_bilingual(
        raw_sub_queries,
        chat_history=history_dicts,
        enabled=request.use_query_expansion
    )

    clean_queries = [cq for cq, _ in query_pairs]
    retrieval_queries = [rq for _, rq in query_pairs]

    yield {"type": "progress", "percent": 38, "message": "BGE-M3 ile Dense + Sparse sorgu vektörleri üretiliyor..."}
    # Tüm alt sorguları tek bir batch çağrısıyla vektörleştir
    dense_vecs, sparse_vecs = embedder.encode(retrieval_queries)
    first_sparse_count = len(sparse_vecs[0]["indices"]) if sparse_vecs else 0

    all_candidates: list[dict] = []
    seen_cand_keys: set[str] = set()

    total_sq = max(1, len(query_pairs))
    per_query_k = 6 if len(query_pairs) == 1 else 4
    max_total_chunks = 10

    per_subquery_results: list[list[dict]] = []
    best_by_key: dict[str, dict] = {}

    for idx, (clean_sq, _) in enumerate(query_pairs):
        search_pct = 45 + int(((idx + 0.4) / total_sq) * 40)
        yield {
            "type": "progress",
            "percent": min(85, search_pct),
            "message": f"Qdrant Hibrit RRF araması yapılıyor ({idx + 1}/{total_sq})..."
        }
        cands = vector_store.hybrid_search(
            dense_vecs[idx],
            sparse_vecs[idx],
            limit=18,
            prefetch_limit=54,
            source_filter=request.source_filter
        )
        non_stub_first = [c for c in cands if not is_stub_or_index_chunk(c)]
        effective_cands = non_stub_first if len(non_stub_first) >= 3 else cands

        for c in effective_cands:
            c_key = c.get("id") or c["text"]
            if c_key not in seen_cand_keys:
                seen_cand_keys.add(c_key)
                all_candidates.append(c)

        rerank_pct = 45 + int(((idx + 1.0) / total_sq) * 43)
        yield {
            "type": "progress",
            "percent": min(89, rerank_pct),
            "message": f"BGE-Reranker-v2-M3 adayları puanlıyor ({idx + 1}/{total_sq})..."
        }
        # ÖNEMLİ: Reranker'a anahtar kelime yığını değil, saf ve doğal soru (clean_sq) verilir
        sq_top = reranker.rerank(clean_sq, effective_cands, top_k=per_query_k)
        per_subquery_results.append(sq_top)

        for item in sq_top:
            i_key = item.get("id") or item["text"]
            if i_key not in best_by_key or item["score"] > best_by_key[i_key]["score"]:
                best_by_key[i_key] = item

    # Her alt sorunun en iyi 1. parçasını garantiye al, kalan bütçeyi en yüksek skorlularla doldur
    selected_keys: set[str] = set()
    final_chunks: list[dict] = []

    for sq_top in per_subquery_results:
        if sq_top:
            top_item = sq_top[0]
            t_key = top_item.get("id") or top_item["text"]
            if t_key not in selected_keys and len(final_chunks) < max_total_chunks:
                selected_keys.add(t_key)
                final_chunks.append(best_by_key[t_key])

    remaining = sorted(
        (v for k, v in best_by_key.items() if k not in selected_keys),
        key=lambda x: x["score"],
        reverse=True
    )
    for item in remaining:
        if len(final_chunks) >= max_total_chunks:
            break
        final_chunks.append(item)

    final_chunks.sort(key=lambda x: x["score"], reverse=True)

    # --- FAZ 5: AGENTIC / SELF-CORRECTIVE RAG (2. TUR KURTARMA DÖNGÜSÜ) ---
    agentic_info: dict = {
        "enabled": request.use_agentic_rag,
        "triggered_rescue": False,
        "gate_reason": "",
        "missing_aspect": "",
        "first_pass_min_score": 0.0,
        "rescue_queries": [],
        "rescued_chunks_count": 0,
    }

    if request.use_agentic_rag:
        should_review, gate_reason, min_top_score = needs_agentic_review(
            clean_queries,
            per_subquery_results,
        )
        agentic_info["gate_reason"] = gate_reason
        agentic_info["first_pass_min_score"] = round(min_top_score, 4)

        if should_review:
            yield {
                "type": "progress",
                "percent": 87,
                "message": "🤖 Agentic RAG: İlk kanıtlar denetleniyor ve kurtarma sorgusu planlanıyor...",
            }
            plan = plan_agentic_rescue_queries(
                original_question=request.question,
                clean_sub_queries=clean_queries,
                current_chunks=final_chunks,
            )
            agentic_info["missing_aspect"] = plan["missing_aspect"]
            rescue_qs = plan.get("rescue_queries") or []

            if not plan.get("is_sufficient", True) and rescue_qs:
                agentic_info["triggered_rescue"] = True
                agentic_info["rescue_queries"] = rescue_qs

                yield {
                    "type": "progress",
                    "percent": 89,
                    "message": f"🤖 Agentic RAG: {len(rescue_qs)} alternatif sorguyla 2. tur kurtarma araması yapılıyor...",
                }
                r_dense_vecs, r_sparse_vecs = embedder.encode(rescue_qs)
                rescued_new: list[dict] = []

                for r_idx, rq in enumerate(rescue_qs):
                    r_cands = vector_store.hybrid_search(
                        r_dense_vecs[r_idx],
                        r_sparse_vecs[r_idx],
                        limit=18,
                        prefetch_limit=54,
                        source_filter=request.source_filter,
                    )
                    # Gerçek içerik parçaları varsa saf İndeks/İçindekiler parçalarını geri plana it
                    non_stub_cands = [c for c in r_cands if not is_stub_or_index_chunk(c)]
                    eval_cands = non_stub_cands if non_stub_cands else r_cands

                    for c in eval_cands:
                        c_key = c.get("id") or c["text"]
                        if c_key not in seen_cand_keys:
                            seen_cand_keys.add(c_key)
                            all_candidates.append(c)

                    r_top = reranker.rerank(rq, eval_cands, top_k=3)
                    for r_item in r_top:
                        r_key = r_item.get("id") or r_item["text"]
                        prev_entry = best_by_key.get(r_key)
                        if prev_entry is None or r_item["score"] > prev_entry["score"] + 0.10:
                            r_meta = dict(r_item.get("metadata") or {})
                            r_meta["rescued_by_agent"] = True
                            r_meta["rescue_query"] = rq
                            upgraded = {**r_item, "metadata": r_meta}
                            best_by_key[r_key] = upgraded
                            rescued_new.append(upgraded)
                        elif r_item["score"] > prev_entry["score"]:
                            prev_entry["score"] = r_item["score"]

                agentic_info["rescued_chunks_count"] = len(rescued_new)

                # İndeks olmayan kaliteli parçaları önceliklendirerek nihai listeyi güncelle
                merged_pool = list(best_by_key.values())
                real_content_pool = [c for c in merged_pool if not is_stub_or_index_chunk(c)]
                chosen_pool = real_content_pool if len(real_content_pool) >= 2 else merged_pool
                chosen_pool.sort(key=lambda x: x["score"], reverse=True)
                final_chunks = chosen_pool[:max_total_chunks]

    if request.use_parent_context and final_chunks:
        yield {
            "type": "progress",
            "percent": 90,
            "message": "Parent-Child / Komşu bağlam penceresi genişletiliyor..."
        }
        final_chunks = vector_store.expand_context_chunks(final_chunks, neighbor_window=1)

    yield {
        "type": "result",
        "data": {
            "clean_queries": clean_queries,
            "retrieval_queries": retrieval_queries,
            "sparse_tokens_count": first_sparse_count,
            "raw_candidates": all_candidates[:20],
            "sources": final_chunks,
            "history_dicts": history_dicts,
            "agentic": agentic_info,
        },
    }


def _orchestrate_query_events(request: QueryRequest):
    """
    1) Sohbet geçmişi varsa önce relation_instruction.txt ile sorunun önceki turlarla
       ilişkili olup olmadığını denetler (ilişkisizse eski geçmişi izole eder; ilişkiliyse zamirleri çözer).
    2) Function Calling Yönlendirici ile RAG mı, PostgreSQL (Text-to-SQL) mi, yoksa İkisi Birden mi
       çağrılacağına karar verir ve seçilen kanalları yürütür.
    """
    raw_history_dicts = (
        [t.model_dump() for t in request.chat_history]
        if request.chat_history
        else None
    )

    if raw_history_dicts and request.use_relation_check:
        yield {
            "type": "progress",
            "percent": 4,
            "message": "🔗 Bağlı Soru Analizi (relation_instruction.txt): Önceki sorularla ilişki kontrol ediliyor...",
        }
        relation_info = analyze_question_relation(
            current_question=request.question,
            chat_history=raw_history_dicts,
            enabled=True,
        )
    else:
        relation_info = analyze_question_relation(
            current_question=request.question,
            chat_history=raw_history_dicts,
            enabled=False,
        )

    effective_question = relation_info.get("standalone_question") or request.question
    effective_history = raw_history_dicts if relation_info.get("is_related") else None

    # --- ANLAMSAL ÖNBELLEK (SEMANTIC CACHE >= 0.96) KONTROLÜ ---
    cache_scope = semantic_cache.build_scope_key(
        source_filter=request.source_filter,
        use_tool_router=request.use_tool_router,
        use_parent_context=request.use_parent_context,
    )
    if request.use_semantic_cache and settings.ENABLE_SEMANTIC_CACHE and not request.image_base64:
        cached = semantic_cache.lookup(effective_question, scope_key=cache_scope)
        if cached is not None:
            c_payload = cached["payload"]
            c_meta = cached["cache_meta"]
            yield {
                "type": "progress",
                "percent": 98,
                "message": f"⚡ Anlamsal Önbellek Eşleşti (Benzerlik: %{c_meta['similarity'] * 100:.1f})!",
            }
            yield {
                "type": "result",
                "data": {
                    "clean_queries": c_payload.get("sub_queries", []),
                    "retrieval_queries": c_payload.get("retrieval_queries", []),
                    "sparse_tokens_count": c_payload.get("sparse_tokens_count", 0),
                    "raw_candidates": c_payload.get("raw_candidates", []),
                    "sources": c_payload.get("sources", []),
                    "history_dicts": effective_history,
                    "agentic": c_payload.get("agentic") or {"enabled": False},
                    "effective_question": effective_question,
                    "relation": relation_info,
                    "router": c_payload.get("router"),
                    "sql_results": c_payload.get("sql_results", []),
                    "vision": c_payload.get("vision"),
                    "cache_hit": c_meta,
                    "cached_answer": c_payload.get("answer", ""),
                    "cache_scope": cache_scope,
                },
            }
            return

    vision_info: Optional[dict] = None
    if request.image_base64:
        yield {
            "type": "progress",
            "percent": 6,
            "message": "👁️ Vision LLM (vision_instruction.txt): Görselde okunabilir yazı olup olmadığı kontrol ediliyor...",
        }
        img_name = os.path.basename(request.image_filename or "eklenen_gorsel.png").strip() or "eklenen_gorsel.png"
        img_raw = base64.b64decode(request.image_base64)
        # Görselden metin çıkarıldıktan hemen sonra metin modeli (qwen2.5:7b) için 8 GB VRAM serbest bırakılır
        v_res = analyze_image_with_vision_llm(img_raw, source_hint=img_name, release_after=True)
        vision_info = {"filename": img_name, **v_res}

    if request.use_tool_router:
        yield {
            "type": "progress",
            "percent": 7,
            "message": "🧭 Function Calling Router: Veri kaynağı seçiliyor (RAG / PostgreSQL / İkisi)...",
        }
        loaded_doc_names = [d["source"] for d in vector_store.list_sources()]
        # relation_instruction.txt zaten zamirleri çözdüyse yönlendiriciye eski PDF atıflarıyla dolu geçmişi
        # gönderip kafa karıştırma; yalnızca çözülmüş müstakil soruya (effective_question) göre araç seçtir
        router_history = None if relation_info.get("checked") else effective_history
        router_info = route_question_with_tools(
            question=effective_question,
            loaded_documents=loaded_doc_names,
            source_filter=request.source_filter,
            chat_history=router_history,
        )
    else:
        router_info = {
            "route": "rag",
            "badge": "📚 Doküman Arama (Doğrudan RAG)",
            "use_rag": True,
            "use_postgres": False,
            "rag_queries": [effective_question],
            "db_questions": [],
            "tool_calls": [],
            "reason": "Function Calling yönlendirici kapalı",
        }

    sql_results: list[dict] = []
    if router_info.get("use_postgres"):
        raw_db_qs = router_info.get("db_questions") or [effective_question]
        seen_db_qs: list[str] = []
        for dq in raw_db_qs:
            dq_clean = dq.strip()
            if dq_clean and dq_clean.lower() not in {x.lower() for x in seen_db_qs}:
                seen_db_qs.append(dq_clean)

        for idx, dq in enumerate(seen_db_qs[:2], start=1):
            yield {
                "type": "progress",
                "percent": 14 + (idx * 6),
                "message": f"🗄️ PostgreSQL Text-to-SQL sorgusu üretiliyor ve çalıştırılıyor ({idx}/{len(seen_db_qs[:2])})...",
            }
            sql_res = run_text_to_sql(dq, chat_history=effective_history)
            sql_results.append(sql_res)

    if router_info.get("use_rag"):
        # relation_instruction.txt zaten zamirleri çözdüyse RAG tarafında ikinci kez eski sohbetle zamir tahmini yaptırma
        rag_history_for_expansion = None if relation_info.get("checked") else effective_history
        rag_target_q = effective_question
        if router_info.get("route") == "hybrid" and router_info.get("rag_queries"):
            focused_rag_q = " ".join(q.strip() for q in router_info["rag_queries"] if q.strip())
            if focused_rag_q:
                rag_target_q = focused_rag_q

        rag_req = request.model_copy(
            update={
                "question": rag_target_q,
                "chat_history": [ChatTurn(**t) for t in rag_history_for_expansion] if rag_history_for_expansion else None,
            }
        )

        rag_data: dict = {}
        for evt in _retrieve_and_rerank_events(rag_req):
            if evt.get("type") == "progress":
                yield evt
            elif evt.get("type") == "result":
                rag_data = evt["data"]
        rag_data["history_dicts"] = effective_history
    else:
        rag_data = {
            "clean_queries": [],
            "retrieval_queries": [],
            "sparse_tokens_count": 0,
            "raw_candidates": [],
            "sources": [],
            "history_dicts": effective_history,
            "agentic": {"enabled": False},
        }

    rag_data["effective_question"] = effective_question
    rag_data["relation"] = relation_info
    rag_data["router"] = router_info
    rag_data["sql_results"] = sql_results
    rag_data["vision"] = vision_info
    rag_data["cache_hit"] = None
    rag_data["cache_scope"] = cache_scope
    yield {"type": "result", "data": rag_data}


def _retrieve_and_rerank(request: QueryRequest) -> dict:
    """Senkron uç noktalar için tüm adımları çalıştırıp nihai arama sonucunu döndürür."""
    result_data: dict = {}
    for evt in _orchestrate_query_events(request):
        if evt.get("type") == "result":
            result_data = evt["data"]
    return result_data


@app.get("/errors")
def get_errors():
    """hatalar.md dosyasının yolunu ve güncel içeriğini döndürür."""
    path = get_error_log_path()
    return {
        "path": str(path),
        "exists": path.exists(),
        "content": read_error_log(),
    }


@app.get("/instruction")
def get_instruction():
    """Aktif instruction.txt dosyasının yolunu ve güncel içeriğini döndürür."""
    path = get_instruction_path()
    return {
        "path": str(path),
        "exists": path.exists(),
        "content": load_system_instruction(),
    }


@app.put("/instruction")
def update_instruction(req: InstructionUpdateRequest):
    """instruction.txt dosyasını günceller."""
    path = save_system_instruction(req.content)
    semantic_cache.clear(reason="instruction_updated")
    return {
        "status": "updated",
        "path": str(path),
        "content": load_system_instruction(),
    }


@app.get("/relation-instruction")
def get_relation_instruction():
    """Aktif relation_instruction.txt dosyasının yolunu ve güncel içeriğini döndürür."""
    path = get_relation_instruction_path()
    return {
        "path": str(path),
        "exists": path.exists(),
        "content": load_relation_instruction(),
    }


@app.put("/relation-instruction")
def update_relation_instruction(req: InstructionUpdateRequest):
    """relation_instruction.txt dosyasını günceller."""
    path = save_relation_instruction(req.content)
    return {
        "status": "updated",
        "path": str(path),
        "content": load_relation_instruction(),
    }


@app.get("/vision-instruction")
def get_vision_instruction():
    """Aktif vision_instruction.txt dosyasının yolunu ve güncel içeriğini döndürür."""
    path = get_vision_instruction_path()
    return {
        "path": str(path),
        "exists": path.exists(),
        "content": load_vision_instruction(),
    }


@app.put("/vision-instruction")
def update_vision_instruction(req: InstructionUpdateRequest):
    """vision_instruction.txt dosyasını günceller."""
    path = save_vision_instruction(req.content)
    return {
        "status": "updated",
        "path": str(path),
        "content": load_vision_instruction(),
    }


@app.get("/documents")
def list_documents():
    """Yüklü dokümanların listesini ve parça sayılarını döndürür."""
    return {"documents": vector_store.list_sources()}


@app.delete("/documents")
def delete_document(source: Optional[str] = Query(default=None)):
    """Belirli bir dokümanı veya source verilmezse tüm koleksiyonu ve saklanan PDF kopyalarını siler."""
    docs_dir = get_docs_dir()
    semantic_cache.clear(reason="document_deleted")
    if source:
        safe_src = os.path.basename(source).strip()
        vector_store.delete_by_source(source)
        stored_file = docs_dir / safe_src
        if stored_file.is_file():
            stored_file.unlink(missing_ok=True)
        return {"status": "deleted", "source": source}

    vector_store.clear_all()
    for stored_f in docs_dir.iterdir():
        if stored_f.is_file() and stored_f.suffix.lower() in {".pdf", *IMAGE_EXTENSIONS}:
            stored_f.unlink(missing_ok=True)
    return {"status": "cleared_all"}


@app.post("/render-page")
def render_pdf_page(req: PageRenderRequest):
    """Belirtilen PDF sayfasını PNG olarak çizer ve highlight_text alanlarını sarı fosforlu vurgular."""
    try:
        png_bytes, resolved_page, box_count = render_highlighted_page(
            source_name=req.source,
            page_label=req.page,
            highlight_text=req.highlight_text,
        )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Resolved-Page": str(resolved_page),
                "X-Highlight-Count": str(box_count),
            },
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        log_error(
            source="FastAPI /render-page",
            title="PDF Sayfa Görselleştirme Hatası",
            error=exc,
            context={"source": req.source, "page": str(req.page)},
        )
        raise HTTPException(status_code=500, detail=f"Sayfa görseli oluşturulamadı: {exc}")


@app.post("/upload")
def upload_document(file: UploadFile = File(...), enable_ocr: bool = True, use_vision_llm: bool = False):
    safe_filename = os.path.basename(file.filename or "").strip()
    ext = os.path.splitext(safe_filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed_str = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Desteklenmeyen dosya türü ({ext or 'uzantısız'}). Desteklenen formatlar: {allowed_str}",
        )

    # Path traversal ve eşzamanlı yükleme çakışmasını önlemek için benzersiz geçici dosya adı
    temp_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Görsel sayfa önizleyici için PDF ve resim dosyalarının kalıcı kopyasını sakla
        if ext in {".pdf", *IMAGE_EXTENSIONS}:
            stored_doc_path = get_docs_dir() / safe_filename
            shutil.copy2(temp_path, stored_doc_path)

        print(f"[Upload] '{safe_filename}' ({ext}) metni çıkarılıyor...", flush=True)
        try:
            pages = (
                load_pdf(temp_path, enable_ocr=enable_ocr, use_vision_llm=use_vision_llm)
                if ext == ".pdf"
                else load_any_document(
                    temp_path,
                    enable_ocr=enable_ocr,
                    use_vision_llm=use_vision_llm,
                    source_hint=safe_filename,
                )
            )
        except ValueError as val_err:
            # Görselde okunabilir yazı bulunmadığında kayıtlı boş resmi de temizleyip 400 döndür
            if ext in IMAGE_EXTENSIONS:
                (get_docs_dir() / safe_filename).unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(val_err))
        if not pages:
            raise HTTPException(status_code=400, detail="Dosya içinden okunabilir metin çıkarılamadı.")

        ocr_pages_count = sum(1 for p in pages if p.get("ocr"))
        chunks = chunk_pages(
            pages,
            chunk_size=600,
            overlap=110,
            source_name=safe_filename,
            parent_chunk_size=2000,
        )
        texts = [c["text"] for c in chunks]
        print(f"[Upload] {len(pages)} sayfa -> {len(chunks)} parçaya bölündü. BGE-M3 vektörleri üretiliyor...", flush=True)
        dense_vecs, sparse_vecs = embedder.encode(texts)

        vector_store.upsert_chunks(chunks, dense_vecs, sparse_vecs, replace_existing=True)
        semantic_cache.clear(reason=f"uploaded:{safe_filename}")
        print(f"[Upload] '{safe_filename}' Qdrant veritabanına kaydedildi.", flush=True)

        return {
            "status": "success",
            "filename": safe_filename,
            "total_pages": len(pages),
            "ocr_pages": ocr_pages_count,
            "total_chunks": len(chunks),
            "pages_preview": pages,
            "chunks_preview": chunks,
            "debug": {
                "raw_pages": pages,
                "chunks": chunks
            }
        }
    except HTTPException:
        raise
    except Exception as exc:
        log_error(
            source="FastAPI /upload",
            title="Doküman Yükleme ve Vektörleştirme Hatası",
            error=exc,
            context={"filename": safe_filename},
        )
        raise
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/ingest-url")
def ingest_web_url(req: UrlIngestRequest):
    """Web makalesi veya dokümantasyon URL'sini indirir, parçalar ve Qdrant'a kaydeder."""
    try:
        print(f"[URL Ingest] '{req.url}' indiriliyor ve ayrıştırılıyor...", flush=True)
        source_label, pages = load_web_url(req.url)
        if not pages:
            raise HTTPException(status_code=400, detail="Web sayfasından okunabilir içerik çıkarılamadı.")

        chunks = chunk_pages(
            pages,
            chunk_size=600,
            overlap=110,
            source_name=source_label,
            parent_chunk_size=2000,
        )
        texts = [c["text"] for c in chunks]
        dense_vecs, sparse_vecs = embedder.encode(texts)
        vector_store.upsert_chunks(chunks, dense_vecs, sparse_vecs, replace_existing=True)
        semantic_cache.clear(reason=f"ingested_url:{source_label}")
        print(f"[URL Ingest] '{source_label}' ({len(chunks)} parça) Qdrant'a kaydedildi.", flush=True)

        return {
            "status": "success",
            "filename": source_label,
            "total_pages": len(pages),
            "ocr_pages": 0,
            "total_chunks": len(chunks),
            "pages_preview": pages,
            "chunks_preview": chunks,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        log_error(
            source="FastAPI /ingest-url",
            title="Web URL İndirme veya Vektörleştirme Hatası",
            error=exc,
            context={"url": req.url},
        )
        raise HTTPException(status_code=500, detail=f"Web adresi işlenemedi: {exc}")


@app.post("/ask")
def ask_question(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    rag_data = _retrieve_and_rerank(request)
    synth_question = rag_data.get("effective_question") or request.question
    cache_hit = rag_data.get("cache_hit")

    if cache_hit:
        answer = rag_data.get("cached_answer", "")
    else:
        answer = generate_answer(
            synth_question,
            rag_data["sources"],
            chat_history=rag_data["history_dicts"],
            sql_results=rag_data.get("sql_results"),
            vision_result=rag_data.get("vision"),
        )

    resp_payload = {
        "question": request.question,
        "effective_question": synth_question,
        "sub_queries": rag_data["clean_queries"],
        "retrieval_queries": rag_data["retrieval_queries"],
        "answer": answer,
        "sparse_tokens_count": rag_data["sparse_tokens_count"],
        "raw_candidates": rag_data["raw_candidates"],
        "sources": rag_data["sources"],
        "agentic": rag_data.get("agentic"),
        "relation": rag_data.get("relation"),
        "router": rag_data.get("router"),
        "sql_results": rag_data.get("sql_results", []),
        "vision": rag_data.get("vision"),
        "cache_hit": cache_hit,
        "session_id": request.session_id,
    }

    if not cache_hit and request.use_semantic_cache and settings.ENABLE_SEMANTIC_CACHE and not request.image_base64:
        scope_key = rag_data.get("cache_scope") or semantic_cache.build_scope_key(
            request.source_filter, request.use_tool_router, request.use_parent_context
        )
        semantic_cache.store(synth_question, scope_key=scope_key, payload=resp_payload)

    _persist_turn_safely(request, resp_payload)
    return resp_payload


@app.post("/ask/stream")
def ask_question_stream(request: QueryRequest):
    """Gerçek zamanlı % ilerleme durumunu, yönlendirme/SQL/RAG verisini ve canlı Ollama yanıtını akıtır."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    def event_stream():
        rag_data: dict = {}
        try:
            for step_evt in _orchestrate_query_events(request):
                if step_evt.get("type") == "progress":
                    yield json.dumps(step_evt, ensure_ascii=False) + "\n"
                elif step_evt.get("type") == "result":
                    rag_data = step_evt["data"]
        except Exception as exc:
            log_error(
                source="FastAPI /ask/stream (Orchestration)",
                title="Yönlendirme, SQL veya Arama Aşamasında Hata",
                error=exc,
                context={"question": request.question, "source_filter": request.source_filter},
            )
            yield json.dumps(
                {"type": "error", "content": f"Sorgu işleme aşamasında hata oluştu ({type(exc).__name__}: {exc})"},
                ensure_ascii=False,
            ) + "\n"
            yield json.dumps({"type": "done"}, ensure_ascii=False) + "\n"
            return

        yield json.dumps(
            {
                "type": "progress",
                "percent": 92,
                "message": "Kanıtlar hazırlandı, Ollama yanıt üretiyor..."
            },
            ensure_ascii=False
        ) + "\n"

        synth_question = rag_data.get("effective_question") or request.question
        cache_hit = rag_data.get("cache_hit")
        meta_payload = {
            "type": "metadata",
            "question": request.question,
            "effective_question": synth_question,
            "sub_queries": rag_data["clean_queries"],
            "retrieval_queries": rag_data["retrieval_queries"],
            "sparse_tokens_count": rag_data["sparse_tokens_count"],
            "raw_candidates": rag_data["raw_candidates"],
            "sources": rag_data["sources"],
            "agentic": rag_data.get("agentic"),
            "relation": rag_data.get("relation"),
            "router": rag_data.get("router"),
            "sql_results": rag_data.get("sql_results", []),
            "vision": rag_data.get("vision"),
            "cache_hit": cache_hit,
            "session_id": request.session_id,
        }
        yield json.dumps(meta_payload, ensure_ascii=False) + "\n"

        stream_buf: list[str] = []
        if cache_hit:
            cached_ans = rag_data.get("cached_answer", "")
            stream_buf.append(cached_ans)
            yield json.dumps({"type": "token", "content": cached_ans}, ensure_ascii=False) + "\n"
        else:
            try:
                for token in stream_answer(
                    synth_question,
                    rag_data["sources"],
                    chat_history=rag_data["history_dicts"],
                    sql_results=rag_data.get("sql_results"),
                    vision_result=rag_data.get("vision"),
                ):
                    stream_buf.append(token)
                    yield json.dumps({"type": "token", "content": token}, ensure_ascii=False) + "\n"
            except Exception as exc:
                log_error(
                    source="FastAPI /ask/stream (Ollama)",
                    title="Ollama Canlı Yanıt Üretim Hatası",
                    error=exc,
                    context={"question": request.question},
                )
                yield json.dumps(
                    {
                        "type": "error",
                        "content": f"Ollama yanıt üretirken hata oluştu ({type(exc).__name__}: {exc}). "
                                   f"Ollama'nın açık olduğundan ve '{os.environ.get('OLLAMA_MODEL', 'qwen2.5:7b')}' modelinin kurulu olduğundan emin olun."
                    },
                    ensure_ascii=False
                ) + "\n"

        final_stream_ans = "".join(stream_buf)
        full_record = {k: v for k, v in meta_payload.items() if k != "type"}
        full_record["answer"] = final_stream_ans
        if not cache_hit and final_stream_ans and request.use_semantic_cache and settings.ENABLE_SEMANTIC_CACHE and not request.image_base64:
            scope_key = rag_data.get("cache_scope") or semantic_cache.build_scope_key(
                request.source_filter, request.use_tool_router, request.use_parent_context
            )
            semantic_cache.store(synth_question, scope_key=scope_key, payload=full_record)
        _persist_turn_safely(request, full_record)

        yield json.dumps({"type": "done"}, ensure_ascii=False) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson; charset=utf-8")


def _run_background_query_job(job_id: str, request: QueryRequest) -> None:
    """
    Kullanıcı Streamlit'te Mayın Tarlası veya Veritabanı sayfasına geçse bile
    kesilmeden arka planda çalışan asenkron sorgu işçisi.
    """
    rag_data: dict[str, Any] = {}
    try:
        for step_evt in _orchestrate_query_events(request):
            if step_evt.get("type") == "progress":
                with _JOBS_LOCK:
                    job = _QUERY_JOBS.get(job_id)
                    if job is not None:
                        job["percent"] = int(step_evt.get("percent", job["percent"]))
                        job["message"] = str(step_evt.get("message", job["message"]))
            elif step_evt.get("type") == "result":
                rag_data = step_evt["data"]

        synth_question = rag_data.get("effective_question") or request.question
        cache_hit = rag_data.get("cache_hit")
        meta_payload = {
            "question": request.question,
            "effective_question": synth_question,
            "sub_queries": rag_data.get("clean_queries", []),
            "retrieval_queries": rag_data.get("retrieval_queries", []),
            "sparse_tokens_count": rag_data.get("sparse_tokens_count", 0),
            "raw_candidates": rag_data.get("raw_candidates", []),
            "sources": rag_data.get("sources", []),
            "agentic": rag_data.get("agentic"),
            "relation": rag_data.get("relation"),
            "router": rag_data.get("router"),
            "sql_results": rag_data.get("sql_results", []),
            "vision": rag_data.get("vision"),
            "cache_hit": cache_hit,
            "session_id": request.session_id,
        }

        with _JOBS_LOCK:
            job = _QUERY_JOBS.get(job_id)
            if job is not None:
                job["metadata"] = meta_payload
                job["percent"] = 94
                job["message"] = "Kanıtlar hazırlandı, Ollama yanıtı oluşturuyor..."

        if cache_hit:
            final_ans = rag_data.get("cached_answer", "")
        else:
            tokens_buf: list[str] = []
            tok_count = 0
            for token in stream_answer(
                synth_question,
                rag_data.get("sources", []),
                chat_history=rag_data.get("history_dicts"),
                sql_results=rag_data.get("sql_results"),
                vision_result=rag_data.get("vision"),
            ):
                tokens_buf.append(token)
                tok_count += 1
                partial = "".join(tokens_buf)
                with _JOBS_LOCK:
                    job = _QUERY_JOBS.get(job_id)
                    if job is not None:
                        job["answer"] = partial
                        if tok_count in (12, 35, 75, 120):
                            job["percent"] = min(99, 94 + (tok_count // 25) + 1)
                            job["message"] = "Ollama yanıtı yazıyor..."
            final_ans = "".join(tokens_buf)

        meta_payload["answer"] = final_ans
        if not cache_hit and final_ans and request.use_semantic_cache and settings.ENABLE_SEMANTIC_CACHE and not request.image_base64:
            scope_key = rag_data.get("cache_scope") or semantic_cache.build_scope_key(
                request.source_filter, request.use_tool_router, request.use_parent_context
            )
            semantic_cache.store(synth_question, scope_key=scope_key, payload=meta_payload)

        _persist_turn_safely(request, meta_payload)

        with _JOBS_LOCK:
            job = _QUERY_JOBS.get(job_id)
            if job is not None:
                job["answer"] = final_ans
                if job["metadata"] is not None:
                    job["metadata"]["answer"] = final_ans
                job["percent"] = 100
                job["message"] = "Sorgulama ve yanıt üretimi tamamlandı!"
                job["status"] = "done"
                job["finished_at"] = time.time()
    except Exception as exc:
        log_error(
            source="FastAPI /ask/async (Background Worker)",
            title="Arka Plan Sorgu İşçisi Hatası",
            error=exc,
            context={"job_id": job_id, "question": request.question},
        )
        with _JOBS_LOCK:
            job = _QUERY_JOBS.get(job_id)
            if job is not None:
                job["status"] = "error"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["message"] = f"Hata oluştu: {exc}"
                job["finished_at"] = time.time()


@app.post("/ask/async")
def ask_question_async(request: QueryRequest):
    """
    Sorguyu arka planda başlatır ve hemen job_id döndürür.
    Böylece kullanıcı Mayın Tarlası veya Veritabanı sekmesine geçse bile işlem kesilmez.
    """
    global _LATEST_JOB_ID
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    job_id = uuid.uuid4().hex[:12]
    job_entry: dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "percent": 3,
        "message": "Sorgu arka planda başlatıldı...",
        "question": request.question.strip(),
        "use_memory": request.use_memory,
        "answer": "",
        "metadata": None,
        "error": None,
        "notified": False,
        "created_at": time.time(),
        "finished_at": None,
    }
    with _JOBS_LOCK:
        # Bellek şişmesini önlemek için en fazla son 15 işi tut
        if len(_QUERY_JOBS) >= 15:
            oldest_key = min(_QUERY_JOBS.keys(), key=lambda k: _QUERY_JOBS[k]["created_at"])
            if _QUERY_JOBS[oldest_key]["status"] != "running":
                _QUERY_JOBS.pop(oldest_key, None)
        _QUERY_JOBS[job_id] = job_entry
        _LATEST_JOB_ID = job_id

    worker = threading.Thread(target=_run_background_query_job, args=(job_id, request), daemon=True)
    worker.start()
    return {"job_id": job_id, "status": "running"}


@app.get("/ask/jobs/latest")
def get_latest_query_job():
    """En son başlatılan arka plan sorgusunun canlı durumunu döndürür."""
    with _JOBS_LOCK:
        if not _LATEST_JOB_ID or _LATEST_JOB_ID not in _QUERY_JOBS:
            return {"job_id": None, "status": "idle"}
        return dict(_QUERY_JOBS[_LATEST_JOB_ID])


@app.get("/ask/job/{job_id}")
def get_query_job_status(job_id: str):
    """Belirli bir arka plan sorgusunun canlı ilerleme, kısmi yanıt ve sonuç verisini döndürür."""
    with _JOBS_LOCK:
        job = _QUERY_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Sorgu işi bulunamadı: {job_id}")
        return dict(job)


@app.post("/ask/job/{job_id}/ack")
def acknowledge_query_job(job_id: str):
    """Bildirim gösterildikten sonra tekrar bildirim çalmaması için işi 'notified=True' işaretler."""
    with _JOBS_LOCK:
        job = _QUERY_JOBS.get(job_id)
        if job is not None:
            job["notified"] = True
            return {"status": "acked", "job_id": job_id}
    return {"status": "not_found", "job_id": job_id}


@app.get("/db/status")
def get_company_db_status():
    """PostgreSQL kurumsal veri setinin canlı özet istatistiklerini döndürür."""
    stats = company_db.ensure_initialized_and_seeded()
    return {"status": "ready", "stats": stats, "schema_summary": company_db.get_schema_prompt()}


@app.get("/db/schema-details")
def get_company_db_schema_details():
    """Tüm PostgreSQL tablolarının PK/FK kısıtlarını, sütun yapılarını ve SQL View'larını döndürür."""
    stats = company_db.ensure_initialized_and_seeded()
    details = company_db.get_detailed_schema_metadata()
    return {"status": "ready", "stats": stats, **details}


@app.post("/db/seed")
def reseed_company_db(reset: bool = True):
    """Kurumsal PostgreSQL veri setini sıfırdan oluşturur / yeniler."""
    stats = company_db.ensure_initialized_and_seeded(force_reseed=reset)
    semantic_cache.clear(reason="postgres_reseeded")
    return {"status": "seeded", "stats": stats}


@app.post("/db/readonly-query")
def run_readonly_company_query(req: SqlPreviewRequest):
    """Doğrulanmış salt-okunur SELECT sorgusunu PostgreSQL üzerinde çalıştırır."""
    try:
        safe_limit = max(1, min(int(req.max_rows), 200))
        return company_db.execute_readonly_query(req.sql, max_rows=safe_limit)
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as db_err:
        raise HTTPException(status_code=422, detail=f"PostgreSQL sorgu hatası: {db_err}")


@app.get("/cache/stats")
def get_semantic_cache_stats():
    """Anlamsal önbelleğin (Semantic Cache) doluluk ve isabet istatistiklerini döndürür."""
    return semantic_cache.stats()


@app.delete("/cache")
def clear_semantic_cache():
    """Anlamsal önbellekteki tüm kayıtları temizler."""
    removed = semantic_cache.clear(reason="manual_api_clear")
    return {"status": "cleared", "removed_entries": removed, "stats": semantic_cache.stats()}


@app.get("/system/vram")
def get_system_vram_status():
    """RTX 4060 CUDA bellek durumu ile Ollama aktif yüklü model VRAM profilini döndürür."""
    return get_vram_profile_status()


@app.get("/chat/sessions")
def list_chat_sessions(limit: int = Query(default=40, ge=1, le=200)):
    """PostgreSQL app_meta şemasında kayıtlı kalıcı sohbet oturumlarını listeler."""
    return {"sessions": chat_store.list_sessions(limit=limit)}


@app.post("/chat/sessions")
def create_chat_session(req: ChatSessionCreateRequest):
    """Yeni bir kalıcı sohbet oturumu oluşturur."""
    return chat_store.create_session(title=req.title, session_id=req.session_id)


@app.get("/chat/sessions/{session_id}")
def get_chat_session(session_id: str):
    """Belirtilen sohbet oturumunun tüm mesaj geçmişini ve son yanıt meta verisini getirir."""
    session = chat_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Sohbet oturumu bulunamadı: {session_id}")
    return session


@app.put("/chat/sessions/{session_id}")
def rename_chat_session(session_id: str, req: ChatSessionRenameRequest):
    """Sohbet oturumunun başlığını günceller."""
    ok = chat_store.rename_session(session_id, req.title)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Sohbet oturumu güncellenemedi: {session_id}")
    return {"status": "renamed", "session_id": session_id, "title": req.title.strip()}


@app.delete("/chat/sessions/{session_id}")
def delete_chat_session(session_id: str):
    """Belirtilen sohbet oturumunu ve mesajlarını siler."""
    ok = chat_store.delete_session(session_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Sohbet oturumu bulunamadı: {session_id}")
    return {"status": "deleted", "session_id": session_id}


@app.post("/export/pdf")
def export_report_pdf(req: ExportReportRequest):
    """Yanıtı ve kanıtlarını A4 PDF rapor baytları olarak döndürür."""
    pdf_bytes = export_answer_to_pdf_bytes(req.ask_data)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="yanit_raporu.pdf"'},
    )


@app.post("/export/excel")
def export_report_excel(req: ExportReportRequest):
    """SQL sonuç tablolarını ve yanıt özetini Excel (.xlsx) olarak döndürür."""
    xlsx_bytes = export_sql_results_to_excel_bytes(req.ask_data)
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="sql_analiz_raporu.xlsx"'},
    )


@app.post("/export/markdown")
def export_report_markdown(req: ExportReportRequest):
    """Yanıtı ve kanıtlarını Markdown (.md) olarak döndürür."""
    md_text = export_answer_to_markdown(req.ask_data)
    return {"markdown": md_text}


@app.get("/study-notes-instruction")
def get_study_notes_instruction():
    """Aktif study_notes_instruction.txt dosyasının yolunu ve güncel içeriğini döndürür."""
    path = get_study_notes_instruction_path()
    return {
        "path": str(path),
        "exists": path.exists(),
        "content": load_study_notes_instruction(),
    }


@app.put("/study-notes-instruction")
def update_study_notes_instruction(req: InstructionUpdateRequest):
    """study_notes_instruction.txt dosyasını günceller."""
    path = save_study_notes_instruction(req.content)
    return {
        "status": "updated",
        "path": str(path),
        "content": load_study_notes_instruction(),
    }


@app.post("/study-notes")
def create_study_notes(req: StudyNotesRequest):
    """Seçilen konu, sayfa aralığı veya doküman için kaynak referanslı yapılandırılmış ders notu üretir."""
    try:
        collected = collect_study_note_chunks(
            mode=req.mode,
            topic=req.topic,
            source_filter=req.source_filter,
            start_page=req.start_page,
            end_page=req.end_page,
            max_chunks=req.max_chunks,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))

    title_hint = (req.topic or "").strip() or collected["scope_label"]
    notes_md = generate_study_notes(
        title_hint=title_hint,
        chunks=collected["chunks"],
        style=req.style,
        extra_focus=req.extra_focus,
        chapter_groups=collected.get("chapter_groups"),
    )
    return {
        "title": title_hint,
        "mode": collected["mode"],
        "style": req.style,
        "scope_label": collected["scope_label"],
        "retrieval_queries": collected["retrieval_queries"],
        "notes_markdown": notes_md,
        "sources": collected["chunks"],
    }


@app.post("/study-notes/stream")
def create_study_notes_stream(req: StudyNotesRequest):
    """Ders notu üretimini canlı % ilerleme çubuğu ve akıcı Markdown tokenlarıyla döndürür."""
    if (req.mode or "topic").strip().lower() == "topic" and not (req.topic or "").strip():
        raise HTTPException(status_code=400, detail="Konu modunda ders notu hazırlamak için lütfen bir konu başlığı yazın.")

    def event_stream():
        yield json.dumps(
            {"type": "progress", "percent": 15, "message": "📚 Ders dokümanı parçaları toplanıyor ve sayfa sırasına diziliyor..."},
            ensure_ascii=False,
        ) + "\n"
        try:
            collected = collect_study_note_chunks(
                mode=req.mode,
                topic=req.topic,
                source_filter=req.source_filter,
                start_page=req.start_page,
                end_page=req.end_page,
                max_chunks=req.max_chunks,
            )
        except Exception as exc:
            yield json.dumps({"type": "error", "content": str(exc)}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done"}, ensure_ascii=False) + "\n"
            return

        title_hint = (req.topic or "").strip() or collected["scope_label"]
        yield json.dumps(
            {
                "type": "progress",
                "percent": 65,
                "message": f"✍️ {len(collected['chunks'])} kaynak bölüm doğrulandı; Ollama ders notunu yazıyor...",
            },
            ensure_ascii=False,
        ) + "\n"

        yield json.dumps(
            {
                "type": "metadata",
                "title": title_hint,
                "mode": collected["mode"],
                "style": req.style,
                "scope_label": collected["scope_label"],
                "retrieval_queries": collected["retrieval_queries"],
                "sources": collected["chunks"],
            },
            ensure_ascii=False,
        ) + "\n"

        try:
            for tok in stream_study_notes(
                title_hint=title_hint,
                chunks=collected["chunks"],
                style=req.style,
                extra_focus=req.extra_focus,
                chapter_groups=collected.get("chapter_groups"),
            ):
                yield json.dumps({"type": "token", "content": tok}, ensure_ascii=False) + "\n"
        except Exception as exc:
            log_error(
                source="FastAPI /study-notes/stream",
                title="Canlı Ders Notu Üretim Hatası",
                error=exc,
                context={"topic": req.topic, "source_filter": req.source_filter},
            )
            yield json.dumps({"type": "error", "content": f"Ders notu üretilirken hata oluştu: {exc}"}, ensure_ascii=False) + "\n"

        yield json.dumps({"type": "done"}, ensure_ascii=False) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson; charset=utf-8")


@app.post("/export/study-notes-pdf")
def export_study_notes_pdf(req: StudyNotesExportRequest):
    """Üretilen ders notunu A4 PDF baytları olarak döndürür."""
    pdf_bytes = export_study_notes_to_pdf_bytes(req.note_data)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="ders_notu.pdf"'},
    )
