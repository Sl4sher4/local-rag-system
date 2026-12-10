import json
import re
from typing import Optional
import streamlit as st
import requests
from app.core.error_logger import log_error, read_error_log

API_URL = "http://127.0.0.1:8000"
PREVIEW_PAGE_LIMIT = 25
PREVIEW_CHUNK_LIMIT = 30

st.set_page_config(page_title="RAG Pipeline Inspector", layout="wide")
st.title("🔍 Lokal Hibrit RAG — Adım Adım Boru Hattı İzleyici")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "rendered_pages" not in st.session_state:
    st.session_state["rendered_pages"] = {}
if "active_citation_preview" not in st.session_state:
    st.session_state["active_citation_preview"] = None


def request_highlighted_page(source: str, page: int | str, highlight_text: str) -> dict:
    """FastAPI /render-page üzerinden sarı fosforlu çizilmiş PDF sayfası PNG'sini getirir."""
    try:
        res = requests.post(
            f"{API_URL}/render-page",
            json={"source": source, "page": str(page), "highlight_text": highlight_text},
            timeout=45,
        )
        if res.status_code == 200:
            return {
                "ok": True,
                "png": res.content,
                "resolved_page": res.headers.get("X-Resolved-Page", str(page)),
                "highlights": int(res.headers.get("X-Highlight-Count", "0")),
            }
        detail = res.json().get("detail", res.text) if "application/json" in res.headers.get("content-type", "") else res.text
        return {"ok": False, "error": detail}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def extract_answer_citations(answer_text: str) -> list[tuple[str, str]]:
    """Yanıt içindeki [dosya.pdf, Sayfa 36] veya [dosya.pdf, Sayfa 12-14] atıflarını ayıklar."""
    pattern = re.compile(r"\[([^\[\],;]+?\.pdf)\s*,\s*Sayfa\s*([0-9]+(?:\s*[-,]\s*[0-9]+)*)\]", flags=re.IGNORECASE)
    seen: set[tuple[str, str]] = set()
    citations: list[tuple[str, str]] = []
    for match in pattern.finditer(answer_text or ""):
        doc_name = match.group(1).strip()
        first_page_span = match.group(2).split(",")[0].strip()
        key = (doc_name, first_page_span)
        if key not in seen:
            seen.add(key)
            citations.append(key)
    return citations


def fetch_documents() -> tuple[list[dict], bool]:
    try:
        res = requests.get(f"{API_URL}/documents", timeout=5)
        if res.status_code == 200:
            return res.json().get("documents", []), True
    except requests.RequestException:
        pass
    return [], False


def fetch_instruction() -> Optional[dict]:
    try:
        res = requests.get(f"{API_URL}/instruction", timeout=5)
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        pass
    return None


# --- SOL PANEL: VERİTABANI VE SORGU AYARLARI ---
with st.sidebar:
    st.page_link("pages/1_Mayin_Tarlasi.py", label="Mola: Mayın Tarlası Oyna", icon="💣")
    st.divider()
    st.header("🗂️ Doküman Yönetimi")
    docs, api_online = fetch_documents()

    if not api_online:
        st.warning("FastAPI sunucusuna (`127.0.0.1:8000`) ulaşılamıyor. Lütfen `uvicorn app.main:app` komutunu başlatın.")
        selected_source = None
    else:
        total_chunks = sum(d["chunks"] for d in docs)
        st.caption(f"Kayıtlı Doküman: **{len(docs)}** | Toplam Parça: **{total_chunks}**")

        source_options = ["Tüm Dokümanlar"] + [f"{d['source']} ({d['chunks']} parça)" for d in docs]
        raw_sources = [None] + [d["source"] for d in docs]
        sel_idx = st.selectbox(
            "Arama Kapsamı (Kaynak Filtresi):",
            range(len(source_options)),
            format_func=lambda i: source_options[i]
        )
        selected_source = raw_sources[sel_idx]

        col_del1, col_del2 = st.columns(2)
        with col_del1:
            if selected_source and st.button("🗑️ Seçiliyi Sil", use_container_width=True):
                requests.delete(f"{API_URL}/documents", params={"source": selected_source}, timeout=15)
                st.rerun()
        with col_del2:
            if docs and st.button("🧹 Tümünü Sil", use_container_width=True):
                requests.delete(f"{API_URL}/documents", timeout=15)
                st.session_state.pop("upload_data", None)
                st.session_state.pop("ask_data", None)
                st.rerun()

    st.divider()
    st.header("⚙️ Sorgu Ayarları")
    use_expansion = st.toggle(
        "Çok Dilli Sorgu Genişletme (LLM)",
        value=True,
        help="Sorguyu doküman diline uygun anahtar kavramlarla Qdrant araması için zenginleştirir; Reranker'a ise saf soruyu gönderir."
    )
    use_memory = st.toggle(
        "Sohbet Hafızası (Takip Soruları)",
        value=True,
        help="Önceki sorulardaki zamirleri ('peki bunun kapsamı nedir?', 'ikinci maddeyi açıkla' vb.) otomatik çözer."
    )
    use_parent_ctx = st.toggle(
        "🧩 Parent-Child / Komşu Bağlam (Small-to-Big)",
        value=True,
        help="Aramayı ve fosforlu vurguyu küçük keskin parça üzerinden yapar; Ollama'ya ise parçanın ait olduğu geniş üst bölümü veya alt/üst komşu parçaları birleştirerek gönderir."
    )
    use_agentic = st.toggle(
        "🤖 Agentic / Self-Corrective RAG",
        value=True,
        help="İlk aramada kanıt skoru zayıfsa veya sadece İndeks/İçindekiler sayfası geldiyse kendi kendine alternatif kurtarma sorguları üretip 2. tur arama yapar."
    )
    turns_count = len(st.session_state["chat_history"]) // 2
    st.caption(f"Aktif Sohbet Geçmişi: **{turns_count}** tur")
    if st.button("🔄 Sohbet Hafızasını Sıfırla", use_container_width=True, key="sidebar_reset_mem"):
        st.session_state["chat_history"] = []
        st.session_state.pop("ask_data", None)
        st.rerun()

    st.divider()
    with st.expander("📜 Sistem Talimatı (instruction.txt)", expanded=False):
        inst_data = fetch_instruction() if api_online else None
        if inst_data:
            st.caption(f"Aktif Dosya: `instruction.txt` ({len(inst_data['content'])} karakter)")
            st.code(inst_data["content"], language="markdown")
        else:
            st.caption("Sunucu çevrimiçi olduğunda `instruction.txt` içeriği burada görüntülenir.")

    with st.expander("📋 Hata Günlüğü (hatalar.md)", expanded=False):
        err_log_text = read_error_log()
        if err_log_text:
            st.caption("Karşılaşılan tüm geçmiş ve canlı hatalar otomatik kaydedilir:")
            st.code(err_log_text[-3500:], language="markdown")
        else:
            st.caption("Henüz hata kaydı bulunmuyor.")

tab1, tab2 = st.tabs(["📄 1. Çoklu Doküman & URL Yükleme (Ingestion)", "🧠 2. Arama, Rerank & Cevap (Retrieval)"])

# --- SEKME 1: INGESTION INSPECTOR ---
with tab1:
    st.subheader("Çoklu Format (PDF, Word, PPTX, Excel, CSV, MD, TXT) & Web URL Yükleyici")
    up_col1, up_col2 = st.columns([3, 2])

    with up_col1:
        uploaded_file = st.file_uploader(
            "Analiz edilecek dosyayı seç",
            type=["pdf", "docx", "pptx", "xlsx", "csv", "md", "txt"],
        )
        enable_ocr = st.checkbox(
            "🔍 PDF Taranmış / Resim Sayfalarda Otomatik Lokal OCR Kullan (RapidOCR)",
            value=True,
            help="Metin katmanı olmayan fotoğraf/tarama PDF sayfalarını otomatik tespit edip lokal ONNX OCR ile metne çevirir.",
        )

        if uploaded_file is not None:
            if st.button("📥 Dosyayı İşle ve Veritabanına Kaydet", type="primary"):
                with st.spinner(f"`{uploaded_file.name}` okunuyor, BGE-M3 vektörleri üretiliyor ve Qdrant'a yazılıyor..."):
                    try:
                        mime = uploaded_file.type or "application/octet-stream"
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), mime)}
                        res = requests.post(
                            f"{API_URL}/upload",
                            params={"enable_ocr": enable_ocr},
                            files=files,
                            timeout=(10, 3600),
                        )

                        if res.status_code == 200:
                            res_json = res.json()
                            st.session_state["upload_data"] = {
                                "filename": res_json["filename"],
                                "total_pages": res_json["total_pages"],
                                "ocr_pages": res_json.get("ocr_pages", 0),
                                "total_chunks": res_json["total_chunks"],
                                "pages_preview": res_json["pages_preview"][:150],
                                "chunks_preview": res_json["chunks_preview"][:200],
                            }
                            # Yeni belge eklendiğinde eski "bilgi yok" yanıtlarının yeni aramayı kirletmesini önle
                            st.session_state["chat_history"] = []
                            st.rerun()
                        else:
                            log_error(
                                source="Streamlit UI (/upload)",
                                title=f"Doküman Yükleme Sunucu Hatası ({res.status_code})",
                                error=res.text,
                                context={"filename": uploaded_file.name},
                            )
                            st.error(f"Hata: {res.text}")
                    except requests.RequestException as exc:
                        log_error(
                            source="Streamlit UI (/upload)",
                            title="Doküman Yükleme Bağlantı veya Timeout Hatası",
                            error=exc,
                            context={"filename": uploaded_file.name},
                        )
                        st.error(f"Sunucu bağlantı hatası: {exc}")

    with up_col2:
        st.markdown("##### 🌐 Web Makale / Doküman URL'si Ekle")
        web_url = st.text_input(
            "İndekslenecek açık web sayfası adresi:",
            placeholder="https://en.wikipedia.org/wiki/...",
        )
        if st.button("🌐 Web Sayfasını İndir ve Kaydet", use_container_width=True) and web_url.strip():
            with st.spinner("Web sayfası indiriliyor, reklam/menü temizlenip Qdrant'a gömülüyor..."):
                try:
                    u_res = requests.post(f"{API_URL}/ingest-url", json={"url": web_url.strip()}, timeout=(10, 300))
                    if u_res.status_code == 200:
                        u_json = u_res.json()
                        st.session_state["upload_data"] = {
                            "filename": u_json["filename"],
                            "total_pages": u_json["total_pages"],
                            "ocr_pages": 0,
                            "total_chunks": u_json["total_chunks"],
                            "pages_preview": u_json["pages_preview"][:150],
                            "chunks_preview": u_json["chunks_preview"][:200],
                        }
                        st.session_state["chat_history"] = []
                        st.rerun()
                    else:
                        st.error(f"URL Hatası: {u_res.text}")
                except requests.RequestException as exc:
                    st.error(f"Bağlantı hatası: {exc}")

    if "upload_data" in st.session_state:
        data = st.session_state["upload_data"]
        ocr_cnt = data.get("ocr_pages", 0)
        ocr_note = f" (**{ocr_cnt}** görsel sayfa 🔍 OCR ile kurtarıldı)" if ocr_cnt else ""
        st.success(
            f"✅ `{data['filename']}` veritabanında hazır: "
            f"**{data['total_pages']}** sayfa{ocr_note}, **{data['total_chunks']}** parça."
        )

        pages_list = data["pages_preview"]
        chunks_list = data["chunks_preview"]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📃 Adım 1A: PDF'ten Çıkarılan Markdown Metin")
            max_p_start = max(0, len(pages_list) - PREVIEW_PAGE_LIMIT)
            p_start = (
                st.number_input(
                    f"Başlangıç sayfası indeksi (Önizlenen ilk {len(pages_list)} sayfa içinde):",
                    min_value=0,
                    max_value=max_p_start,
                    value=0,
                    step=PREVIEW_PAGE_LIMIT,
                    key="page_offset",
                )
                if len(pages_list) > PREVIEW_PAGE_LIMIT
                else 0
            )
            for p in pages_list[p_start : p_start + PREVIEW_PAGE_LIMIT]:
                ocr_tag = " 🔍 [OCR]" if p.get("ocr") else ""
                with st.expander(f"Sayfa {p['page']}{ocr_tag} (Karakter sayısı: {len(p['text'])})", expanded=False):
                    st.text(p["text"])

        with col2:
            st.markdown("### ✂️ Adım 1B: Chunker Kesim Noktaları, Başlık Bağlamı & Overlap")
            st.caption("Mavi etiketler korunan üst başlık/tablo bağlamını, turuncu alanlar ise önceki parçayla örtüşen (overlap) metni gösterir.")

            max_c_start = max(0, len(chunks_list) - PREVIEW_CHUNK_LIMIT)
            c_start = (
                st.number_input(
                    f"Başlangıç chunk indeksi (Önizlenen ilk {len(chunks_list)} parça içinde):",
                    min_value=0,
                    max_value=max_c_start,
                    value=0,
                    step=PREVIEW_CHUNK_LIMIT,
                    key="chunk_offset",
                )
                if len(chunks_list) > PREVIEW_CHUNK_LIMIT
                else 0
            )

            for offset_i, c in enumerate(chunks_list[c_start : c_start + PREVIEW_CHUNK_LIMIT]):
                idx = c_start + offset_i
                text = c["text"]
                meta = c.get("metadata", {})
                injected_prefix = meta.get("injected_prefix", "")
                overlap_text = meta.get("overlap_text", "")
                overlap_size = meta.get("overlap_size", 0)
                section = meta.get("section", "")

                raw_body = text
                if injected_prefix and raw_body.startswith(injected_prefix):
                    raw_body = raw_body[len(injected_prefix):].lstrip("\n")

                with st.container(border=True):
                    sec_badge = f" | `Bölüm: {section}`" if section else ""
                    parent_len = len(meta.get("parent_text", ""))
                    parent_badge = f" | `Parent: {parent_len} kar.`" if parent_len else ""
                    st.markdown(
                        f"**Child #{idx + 1}** | `Sayfa: {meta.get('page')}`{sec_badge} | "
                        f"`Overlap: {overlap_size} kar.` | `Child: {len(text)} kar.`{parent_badge}"
                    )
                    if injected_prefix:
                        st.markdown(f":blue[**[KORUNAN BAĞLAM]:**\n{injected_prefix}]")
                    if overlap_text and raw_body.startswith(overlap_text):
                        rest_text = raw_body[len(overlap_text):]
                        st.markdown(f":orange[**[OVERLAP]:** {overlap_text}]{rest_text}")
                    else:
                        st.write(raw_body)

# --- SEKME 2: RETRIEVAL & GENERATION INSPECTOR ---
with tab2:
    st.subheader("Hibrit Arama (Qdrant RRF) vs. BGE-Reranker-v2-M3 Kıyaslaması")

    with st.form("rag_search_form", clear_on_submit=False):
        question = st.text_input(
            "Dokümanlara sorunuzu yazın (Enter veya butona basın):",
            placeholder="Örn: Bu dokümanın temel konusu ve öne çıkan başlıkları nelerdir?"
        )
        btn_col1, btn_col2 = st.columns([3, 1])
        with btn_col1:
            submitted = st.form_submit_button("🔍 Sorgula ve Adımları Göster", type="primary", use_container_width=True)
        with btn_col2:
            reset_clicked = st.form_submit_button("🔄 Hafızayı Sıfırla", use_container_width=True)

    if reset_clicked:
        st.session_state["chat_history"] = []
        st.session_state.pop("ask_data", None)
        st.toast("Sohbet hafızası temizlendi.")
        st.rerun()

    if submitted:
        st.session_state["rendered_pages"] = {}
        st.session_state["active_citation_preview"] = None
        if not question.strip():
            st.warning("Lütfen bir soru yazın.")
        elif not api_online:
            st.error("FastAPI sunucusuna (`127.0.0.1:8000`) ulaşılamıyor. Lütfen arka plan sunucusunu kontrol edin.")
        else:
            payload = {
                "question": question.strip(),
                "source_filter": selected_source,
                "chat_history": st.session_state["chat_history"] if use_memory else None,
                "use_query_expansion": use_expansion,
                "use_parent_context": use_parent_ctx,
                "use_agentic_rag": use_agentic,
            }

            progress_slot = st.empty()
            progress_bar = progress_slot.progress(3, text="⏳ %3 — Sunucuya bağlanılıyor ve sorgu başlatılıyor...")

            try:
                with requests.post(f"{API_URL}/ask/stream", json=payload, stream=True, timeout=(10, 300)) as res:
                    if res.status_code == 404:
                        progress_bar.progress(35, text="⏳ %35 — Arama, Reranking ve Ollama yanıtı hazırlanıyor...")
                        fallback_res = requests.post(f"{API_URL}/ask", json=payload, timeout=(10, 300))
                        if fallback_res.status_code == 200:
                            progress_bar.progress(100, text="✅ %100 — Tamamlandı!")
                            ans_json = fallback_res.json()
                            st.session_state["ask_data"] = ans_json
                            if use_memory and ans_json.get("answer"):
                                st.session_state["chat_history"].append({"role": "user", "content": question.strip()})
                                st.session_state["chat_history"].append({"role": "assistant", "content": ans_json["answer"]})
                        else:
                            progress_slot.empty()
                            st.error(f"Sunucu Hatası ({fallback_res.status_code}): {fallback_res.text}")
                    elif res.status_code != 200:
                        progress_slot.empty()
                        st.error(f"Sunucu Hatası ({res.status_code}): {res.text}")
                    else:
                        raw_lines = res.iter_lines(decode_unicode=False)
                        meta_info = None

                        for first_bytes in raw_lines:
                            if not first_bytes:
                                continue
                            evt = json.loads(first_bytes.decode("utf-8"))
                            evt_type = evt.get("type")
                            if evt_type == "progress":
                                pct = int(evt.get("percent", 10))
                                msg = evt.get("message", "İşleniyor...")
                                progress_bar.progress(pct, text=f"⏳ %{pct} — {msg}")
                            elif evt_type == "metadata":
                                meta_info = evt
                                progress_bar.progress(95, text="✍️ %95 — Ollama yanıtı canlı oluşturuyor...")
                                break

                        st.markdown("### 🤖 Adım 4: Ollama Nihai Yanıtı (Canlı Akış)")
                        answer_box = st.container(border=True)
                        stream_error: list[str] = []
                        token_counter = [0]

                        def token_generator():
                            for line_bytes in raw_lines:
                                if not line_bytes:
                                    continue
                                event = json.loads(line_bytes.decode("utf-8"))
                                evt_type = event.get("type")
                                if evt_type == "token":
                                    token_counter[0] += 1
                                    if token_counter[0] in (15, 45, 90):
                                        live_pct = min(99, 95 + (token_counter[0] // 25) + 1)
                                        progress_bar.progress(live_pct, text=f"✍️ %{live_pct} — Ollama yanıtı yazıyor...")
                                    yield event.get("content", "")
                                elif evt_type == "error":
                                    stream_error.append(event.get("content", "Bilinmeyen hata"))

                        with answer_box:
                            full_answer = st.write_stream(token_generator())
                            if stream_error:
                                progress_slot.empty()
                                st.error(stream_error[0])
                            else:
                                progress_bar.progress(100, text="✅ %100 — Sorgulama ve yanıt üretimi tamamlandı!")

                        if meta_info is not None:
                            meta_info["answer"] = full_answer or (stream_error[0] if stream_error else "")
                            st.session_state["ask_data"] = meta_info
                            st.session_state["_streamed_this_turn"] = True

                        if use_memory and full_answer and not stream_error:
                            st.session_state["chat_history"].append({"role": "user", "content": question.strip()})
                            st.session_state["chat_history"].append({"role": "assistant", "content": full_answer})
            except Exception as exc:
                progress_slot.empty()
                log_error(
                    source="Streamlit UI (/ask)",
                    title="Sorgulama Sırasında İstemci/Bağlantı Hatası",
                    error=exc,
                    context={"question": question.strip()},
                )
                st.error(f"Arama sırasında hata oluştu: {exc}")

    if "ask_data" in st.session_state:
        ans_data = st.session_state["ask_data"]
        streamed_now = st.session_state.pop("_streamed_this_turn", False)

        if not streamed_now:
            st.markdown("### 🤖 Adım 4: Ollama Nihai Yanıtı")
            st.info(ans_data.get("answer", ""))

        # Yanıt içindeki kaynak atıfları için tek tıkla fosforlu sayfa açıcı butonlar
        cited_items = extract_answer_citations(ans_data.get("answer", ""))
        sources_list = ans_data.get("sources", [])
        if cited_items:
            st.caption("📖 **Doğrulama — Kaynak Sayfayı Orijinal PDF Üzerinde Fosforlu Vurguyla Aç:**")
            pill_cols = st.columns(min(4, len(cited_items)))
            for c_idx, (c_doc, c_pg) in enumerate(cited_items[:8]):
                with pill_cols[c_idx % len(pill_cols)]:
                    if st.button(f"📄 {c_doc} — S. {c_pg}", key=f"cite_pill_{c_idx}_{c_doc}_{c_pg}", use_container_width=True):
                        # O doküman ve sayfaya ait en yüksek skorlu parçaların metnini birleştirip vurgula
                        matched_texts = [
                            s["text"]
                            for s in sources_list
                            if (s.get("metadata", {}).get("source") or "").lower() == c_doc.lower()
                            and str(c_pg.split("-")[0]) in str(s.get("metadata", {}).get("page", ""))
                        ]
                        if not matched_texts:
                            matched_texts = [
                                s["text"]
                                for s in sources_list
                                if (s.get("metadata", {}).get("source") or "").lower() == c_doc.lower()
                            ]
                        hl_text = "\n".join(matched_texts[:2])
                        cache_key = f"top::{c_doc}::{c_pg}"
                        if cache_key not in st.session_state["rendered_pages"]:
                            with st.spinner(f"`{c_doc}` Sayfa {c_pg} çiziliyor ve kanıt cümleleri sarı fosforlu işaretleniyor..."):
                                st.session_state["rendered_pages"][cache_key] = request_highlighted_page(c_doc, c_pg, hl_text)
                        st.session_state["active_citation_preview"] = (c_doc, c_pg, cache_key)

        active_prev = st.session_state.get("active_citation_preview")
        if active_prev:
            p_doc, p_pg, p_key = active_prev
            prev_res = st.session_state["rendered_pages"].get(p_key)
            if prev_res:
                with st.container(border=True):
                    hdr_col1, hdr_col2 = st.columns([5, 1])
                    with hdr_col1:
                        if prev_res["ok"]:
                            st.markdown(
                                f"**🖼️ `{p_doc}` — Sayfa {prev_res['resolved_page']}** "
                                f"*(✨ {prev_res['highlights']} kanıt alanı sarı fosforlu kalemle işaretlendi)*"
                            )
                        else:
                            st.warning(prev_res["error"])
                    with hdr_col2:
                        if st.button("✖ Kapat", key="close_top_preview", use_container_width=True):
                            st.session_state["active_citation_preview"] = None
                            st.rerun()
                    if prev_res["ok"]:
                        st.image(prev_res["png"], use_container_width=True)

        st.caption(f"Sorgudan çıkarılan Sparse (Kelime) Token Sayısı: **{ans_data.get('sparse_tokens_count', 0)}**")

        agentic_data = ans_data.get("agentic") or {}
        if agentic_data.get("enabled"):
            if agentic_data.get("triggered_rescue"):
                with st.expander(
                    f"🤖 Agentic RAG 2. Tur Kurtarma Devreye Girdi! "
                    f"(+{agentic_data.get('rescued_chunks_count', 0)} yeni kanıt parçası kurtarıldı)",
                    expanded=True,
                ):
                    st.markdown(f"- **Tetiklenme Nedeni:** {agentic_data.get('gate_reason', '-')}")
                    st.markdown(f"- **Teşhis Edilen Eksik:** {agentic_data.get('missing_aspect', '-')}")
                    r_qs = agentic_data.get("rescue_queries", [])
                    if r_qs:
                        st.markdown("**Üretilen 2. Tur Kurtarma Sorguları:**")
                        for rq_i, rq_txt in enumerate(r_qs, start=1):
                            st.code(f"{rq_i}. {rq_txt}", language="text")
            else:
                st.caption(
                    f"🤖 **Agentic Öz-Denetim:** İlk arama kanıtları yüksek güvenli bulundu "
                    f"*(Min. Skor: `{agentic_data.get('first_pass_min_score', 0):.3f}`)* — 2. tur aramaya gerek duyulmadı."
                )

        sub_qs = ans_data.get("sub_queries", [])
        ret_qs = ans_data.get("retrieval_queries", [])
        if len(sub_qs) > 1 or (ret_qs and ret_qs != sub_qs):
            with st.expander("🧩 Alt Sorgular & Çok Dilli Arama Genişletmesi", expanded=False):
                for i, sq in enumerate(sub_qs):
                    rq = ret_qs[i] if i < len(ret_qs) else sq
                    st.markdown(f"**{i + 1}. Reranker (Temiz Soru):** {sq}")
                    if rq != sq:
                        st.caption(f"↳ Qdrant Hibrit Arama Sorgusu: `{rq}`")

        st.divider()
        r_col1, r_col2 = st.columns(2)

        with r_col1:
            raw_cands = ans_data.get("raw_candidates", [])
            st.markdown(f"### 🧲 Adım 2: Qdrant Hibrit Arama ({len(raw_cands)} Aday - RRF)")
            st.caption("Genişletilmiş Prefetch + Dense/Sparse RRF birleşimiyle gelen ham sıralama")
            for i, cand in enumerate(raw_cands):
                c_meta = cand.get("metadata", {})
                c_src = c_meta.get("source") or "Doküman"
                with st.expander(f"#{i + 1} | {c_src} (S. {c_meta.get('page')}) — {cand['text'][:60]}..."):
                    st.write(cand["text"])

        with r_col2:
            sources = ans_data.get("sources", [])
            st.markdown(f"### 🏆 Adım 3: BGE-Reranker-v2-M3 (Seçilen İlk {len(sources)})")
            st.caption("Temiz doğal soru ile Cross-Encoder tarafından puanlanıp LLM'e gönderilen en alakalı parçalar")
            for i, src in enumerate(sources):
                score = src["score"]
                s_meta = src.get("metadata", {})
                s_doc = s_meta.get("source") or "Doküman"
                s_sec = f" | `Bölüm: {s_meta.get('section')}`" if s_meta.get("section") else ""
                exp_text = src.get("expanded_text") or src["text"]
                exp_mode = s_meta.get("expansion_mode", "single")
                exp_badge = ""
                if exp_mode == "parent_block" and len(exp_text) > len(src["text"]):
                    exp_badge = f" | 🧩 `Parent Bağlam: {len(src['text'])} → {len(exp_text)} kar.`"
                elif exp_mode == "neighbor_window" and len(exp_text) > len(src["text"]):
                    exp_badge = f" | 🧩 `Komşu Pencere: {len(src['text'])} → {len(exp_text)} kar.`"

                agent_badge = " | 🤖 `2. Tur Kurtarma`" if s_meta.get("rescued_by_agent") else ""

                # Fosforlu vurgu tüm üst bağlamı değil, tam eşleşen keskin Child parçayı boyasın
                highlight_page = s_meta.get("child_page") or s_meta.get("page", 1)

                with st.container(border=True):
                    st.markdown(
                        f"**Sıra #{i + 1}** | 🎯 **Skor:** `{score:.4f}` | "
                        f"`{s_doc} — Sayfa: {s_meta.get('page')}`{s_sec}{exp_badge}{agent_badge}"
                    )
                    st.write(src["text"])

                    if len(exp_text) > len(src["text"]) + 20:
                        with st.expander(f"🧩 Ollama'ya Gönderilen Genişletilmiş Üst Bağlamı Gör ({len(exp_text)} karakter)", expanded=False):
                            st.write(exp_text)

                    card_key = f"src::{i}::{s_doc}::{highlight_page}"
                    if s_doc.lower().endswith(".pdf"):
                        if st.button(
                            f"🖼️ Sayfa {highlight_page} Görselini Aç (Keskin Fosforlu Vurgu)",
                            key=f"btn_render_{i}",
                            use_container_width=True,
                        ):
                            if card_key in st.session_state["rendered_pages"]:
                                del st.session_state["rendered_pages"][card_key]
                            else:
                                with st.spinner("PDF sayfası çiziliyor ve eşleşen çekirdek parça vurgulanıyor..."):
                                    st.session_state["rendered_pages"][card_key] = request_highlighted_page(
                                        s_doc,
                                        highlight_page,
                                        src["text"],
                                    )

                        if card_key in st.session_state["rendered_pages"]:
                            c_res = st.session_state["rendered_pages"][card_key]
                            if c_res["ok"]:
                                st.caption(
                                    f"✨ Sayfa {c_res['resolved_page']} üzerinde **{c_res['highlights']}** satır/kutu sarı fosforlu işaretlendi:"
                                )
                                st.image(c_res["png"], use_container_width=True)
                            else:
                                st.warning(c_res["error"])
