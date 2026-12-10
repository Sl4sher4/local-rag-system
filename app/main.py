import json
import os
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from app.core.error_logger import get_error_log_path, log_error, read_error_log
from app.ingestion.loader import load_pdf
from app.ingestion.multi_loader import SUPPORTED_EXTENSIONS, load_any_document, load_web_url
from app.ingestion.chunker import chunk_pages
from app.retrieval.agentic import (
    is_stub_or_index_chunk,
    needs_agentic_review,
    plan_agentic_rescue_queries,
)
from app.retrieval.embedder import embedder
from app.retrieval.page_renderer import get_docs_dir, render_highlighted_page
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

UPLOAD_DIR = "./temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Sunucu açılışında Qdrant ve modelleri hazırlar; ilk yüklemede timeout yaşanmasını önler."""
    print("[Başlangıç 1/3] Qdrant veritabanı hazırlanıyor...", flush=True)
    vector_store.initialize()
    if os.environ.get("SKIP_MODEL_PRELOAD") != "1":
        print("[Başlangıç 2/3] BGE-M3 Embedding modeli belleğe alınıyor...", flush=True)
        embedder.load()
        print("[Başlangıç 3/3] BGE-Reranker modeli belleğe alınıyor...", flush=True)
        reranker.load()
        print("[Hazır] Lokal Hibrit RAG Sunucusu istekleri bekliyor!", flush=True)
    try:
        yield
    finally:
        vector_store.close()


app = FastAPI(title="Lokal Hibrit RAG Sistemi", lifespan=lifespan)


@app.exception_handler(HTTPException)
async def http_exception_logger(request: Request, exc: HTTPException):
    log_error(
        source=f"FastAPI {request.method} {request.url.path}",
        title=f"HTTP {exc.status_code} İstisnası",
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


class InstructionUpdateRequest(BaseModel):
    content: str


class PageRenderRequest(BaseModel):
    source: str
    page: int | str
    highlight_text: Optional[str] = None


class UrlIngestRequest(BaseModel):
    url: str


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
    per_query_k = 6 if len(query_pairs) == 1 else 3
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
            limit=16,
            prefetch_limit=48,
            source_filter=request.source_filter
        )
        for c in cands:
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
        sq_top = reranker.rerank(clean_sq, cands, top_k=per_query_k)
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


def _retrieve_and_rerank(request: QueryRequest) -> dict:
    """Senkron uç noktalar için tüm adımları çalıştırıp nihai arama sonucunu döndürür."""
    result_data: dict = {}
    for evt in _retrieve_and_rerank_events(request):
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
    return {
        "status": "updated",
        "path": str(path),
        "content": load_system_instruction(),
    }


@app.get("/documents")
def list_documents():
    """Yüklü dokümanların listesini ve parça sayılarını döndürür."""
    return {"documents": vector_store.list_sources()}


@app.delete("/documents")
def delete_document(source: Optional[str] = Query(default=None)):
    """Belirli bir dokümanı veya source verilmezse tüm koleksiyonu ve saklanan PDF kopyalarını siler."""
    docs_dir = get_docs_dir()
    if source:
        safe_src = os.path.basename(source).strip()
        vector_store.delete_by_source(source)
        stored_file = docs_dir / safe_src
        if stored_file.is_file():
            stored_file.unlink(missing_ok=True)
        return {"status": "deleted", "source": source}

    vector_store.clear_all()
    for pdf_file in docs_dir.glob("*.pdf"):
        pdf_file.unlink(missing_ok=True)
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
def upload_document(file: UploadFile = File(...), enable_ocr: bool = True):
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

        # Görsel sayfa önizleyici (Faz 2) için PDF dosyalarının kalıcı kopyasını sakla
        if ext == ".pdf":
            stored_pdf_path = get_docs_dir() / safe_filename
            shutil.copy2(temp_path, stored_pdf_path)

        print(f"[Upload] '{safe_filename}' ({ext}) metni çıkarılıyor...", flush=True)
        pages = (
            load_pdf(temp_path, enable_ocr=enable_ocr)
            if ext == ".pdf"
            else load_any_document(temp_path, enable_ocr=enable_ocr)
        )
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
    answer = generate_answer(
        request.question,
        rag_data["sources"],
        chat_history=rag_data["history_dicts"]
    )

    return {
        "question": request.question,
        "sub_queries": rag_data["clean_queries"],
        "retrieval_queries": rag_data["retrieval_queries"],
        "answer": answer,
        "sparse_tokens_count": rag_data["sparse_tokens_count"],
        "raw_candidates": rag_data["raw_candidates"],
        "sources": rag_data["sources"],
        "agentic": rag_data.get("agentic"),
    }


@app.post("/ask/stream")
def ask_question_stream(request: QueryRequest):
    """Gerçek zamanlı % ilerleme durumunu, arama/rerank verisini ve canlı Ollama yanıtını akıtır."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    def event_stream():
        rag_data: dict = {}
        try:
            for step_evt in _retrieve_and_rerank_events(request):
                if step_evt.get("type") == "progress":
                    yield json.dumps(step_evt, ensure_ascii=False) + "\n"
                elif step_evt.get("type") == "result":
                    rag_data = step_evt["data"]
        except Exception as exc:
            log_error(
                source="FastAPI /ask/stream (Retrieval)",
                title="Arama veya Reranking Aşamasında Hata",
                error=exc,
                context={"question": request.question, "source_filter": request.source_filter},
            )
            yield json.dumps(
                {"type": "error", "content": f"Arama aşamasında hata oluştu ({type(exc).__name__}: {exc})"},
                ensure_ascii=False,
            ) + "\n"
            yield json.dumps({"type": "done"}, ensure_ascii=False) + "\n"
            return

        yield json.dumps(
            {
                "type": "progress",
                "percent": 92,
                "message": "En alakalı parçalar seçildi, Ollama yanıt üretiyor..."
            },
            ensure_ascii=False
        ) + "\n"

        meta_payload = {
            "type": "metadata",
            "question": request.question,
            "sub_queries": rag_data["clean_queries"],
            "retrieval_queries": rag_data["retrieval_queries"],
            "sparse_tokens_count": rag_data["sparse_tokens_count"],
            "raw_candidates": rag_data["raw_candidates"],
            "sources": rag_data["sources"],
            "agentic": rag_data.get("agentic"),
        }
        yield json.dumps(meta_payload, ensure_ascii=False) + "\n"

        try:
            for token in stream_answer(
                request.question,
                rag_data["sources"],
                chat_history=rag_data["history_dicts"]
            ):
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

        yield json.dumps({"type": "done"}, ensure_ascii=False) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson; charset=utf-8")
