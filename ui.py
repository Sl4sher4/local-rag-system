import base64
import json
import re
import uuid
from typing import Optional
import pandas as pd
import streamlit as st
import requests
from app.bi.chart_builder import build_altair_bi_chart, humanize_column_name, prepare_bi_dataframe_and_spec
from app.core.error_logger import log_error, read_error_log
from app.export.report_exporter import (
    export_answer_to_markdown,
    export_answer_to_pdf_bytes,
    export_sql_results_to_excel_bytes,
    export_study_notes_to_pdf_bytes,
)
from app.ui_notifier import (
    apply_completed_job_to_session,
    play_chime_html,
    sync_latest_job_into_session,
)

API_URL = "http://127.0.0.1:8000"
PREVIEW_PAGE_LIMIT = 25
PREVIEW_CHUNK_LIMIT = 30

st.set_page_config(page_title="RAG Pipeline Inspector", layout="wide")
st.title("🔍 Lokal Hibrit RAG — Adım Adım Boru Hattı İzleyici")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "current_session_id" not in st.session_state:
    st.session_state["current_session_id"] = uuid.uuid4().hex[:16]
if "rendered_pages" not in st.session_state:
    st.session_state["rendered_pages"] = {}
if "active_citation_preview" not in st.session_state:
    st.session_state["active_citation_preview"] = None

sync_latest_job_into_session(API_URL)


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
    """Yanıt içindeki [dosya.pdf, Sayfa 36] veya [notlar.jpg, Sayfa 1] atıflarını ayıklar."""
    pattern = re.compile(
        r"\[([^\[\],;]+?\.(?:pdf|jpg|jpeg|png|webp))\s*,\s*Sayfa\s*([0-9]+(?:\s*[-,]\s*[0-9]+)*)\]",
        flags=re.IGNORECASE,
    )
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


def fetch_instruction(endpoint: str = "/instruction") -> Optional[dict]:
    try:
        res = requests.get(f"{API_URL}{endpoint}", timeout=5)
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        pass
    return None


def fetch_chat_sessions() -> list[dict]:
    try:
        res = requests.get(f"{API_URL}/chat/sessions", params={"limit": 30}, timeout=4)
        if res.status_code == 200:
            return res.json().get("sessions", [])
    except requests.RequestException:
        pass
    return []


def fetch_cache_stats() -> Optional[dict]:
    try:
        res = requests.get(f"{API_URL}/cache/stats", timeout=3)
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        pass
    return None


def fetch_vram_status() -> Optional[dict]:
    try:
        res = requests.get(f"{API_URL}/system/vram", timeout=3)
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
    use_relation_check = st.toggle(
        "🔗 Bağlı Soru Analizi (relation_instruction.txt)",
        value=True,
        disabled=not use_memory,
        help="Yeni soru geldiğinde ayrı relation_instruction.txt talimatını çalıştırır: Önceki soruyla ilişkiliyse zamirleri çözer, bağımsız yeni bir konuysa eski sohbetin yeni aramayı kirletmesini önler."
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
    use_tool_router = st.toggle(
        "🧭 Function Calling Router & Text-to-SQL",
        value=True,
        help="Soruya ezbere yanıt vermek yerine önce Function Calling ile karar verir: RAG Dokümanları mı, PostgreSQL Şirket Veritabanı (Text-to-SQL) mı, yoksa İkisi Birden mi?"
    )
    use_semantic_cache = st.toggle(
        "⚡ Anlamsal Önbellek (Semantic Cache >=0.96)",
        value=True,
        help="Daha önce sorulmuş veya BGE-M3 kosinüs benzerliği >=0.96 olan soruları önbellekten milisaniyeler içinde döndürür; belge/veritabanı güncellendiğinde otomatik temizlenir."
    )
    turns_count = len(st.session_state["chat_history"]) // 2
    st.caption(f"Aktif Sohbet Geçmişi: **{turns_count}** tur | Oturum: `{st.session_state['current_session_id'][:8]}`")
    if st.button("➕ Yeni Sohbet Oturumu Başlat", use_container_width=True, key="sidebar_reset_mem"):
        st.session_state["current_session_id"] = uuid.uuid4().hex[:16]
        st.session_state["chat_history"] = []
        st.session_state.pop("ask_data", None)
        st.rerun()

    if api_online:
        saved_sessions = fetch_chat_sessions()
        with st.expander(f"💬 Kayıtlı Sohbet Oturumları ({len(saved_sessions)})", expanded=False):
            if not saved_sessions:
                st.caption("Henüz PostgreSQL'e kaydedilmiş bir sohbet oturumu bulunmuyor.")
            else:
                sess_labels = [
                    f"{s['title']} ({s.get('turn_count', 0)} tur)"
                    for s in saved_sessions
                ]
                chosen_s_idx = st.selectbox(
                    "Geçmiş bir konuşmayı seçin:",
                    range(len(saved_sessions)),
                    format_func=lambda i: sess_labels[i],
                    key="saved_session_picker",
                )
                picked_sid = saved_sessions[chosen_s_idx]["session_id"]
                sc1, sc2 = st.columns(2)
                with sc1:
                    if st.button("📂 Yükle", key="btn_load_sess", use_container_width=True):
                        s_res = requests.get(f"{API_URL}/chat/sessions/{picked_sid}", timeout=5)
                        if s_res.status_code == 200:
                            s_obj = s_res.json()
                            st.session_state["current_session_id"] = s_obj["session_id"]
                            st.session_state["chat_history"] = s_obj.get("chat_history", [])
                            if s_obj.get("last_ask_data"):
                                st.session_state["ask_data"] = s_obj["last_ask_data"]
                            st.toast(f"'{s_obj['title']}' oturumu yüklendi.")
                            st.rerun()
                with sc2:
                    if st.button("🗑️ Sil", key="btn_del_sess", use_container_width=True):
                        requests.delete(f"{API_URL}/chat/sessions/{picked_sid}", timeout=5)
                        if st.session_state["current_session_id"] == picked_sid:
                            st.session_state["current_session_id"] = uuid.uuid4().hex[:16]
                            st.session_state["chat_history"] = []
                            st.session_state.pop("ask_data", None)
                        st.rerun()

        cache_info = fetch_cache_stats()
        if cache_info is not None:
            with st.expander(
                f"⚡ Önbellek & RTX 4060 VRAM ({cache_info.get('entries', 0)} kayıt | %{cache_info.get('hit_rate_percent', 0)} isabet)",
                expanded=False,
            ):
                st.caption(
                    f"Kayıt: **{cache_info.get('entries', 0)}** | İsabet: **{cache_info.get('hits', 0)}** | "
                    f"Eşik: **{cache_info.get('threshold', 0.96)}**"
                )
                if st.button("🧹 Anlamsal Önbelleği Temizle", use_container_width=True, key="btn_clear_sem_cache"):
                    requests.delete(f"{API_URL}/cache", timeout=5)
                    st.toast("Anlamsal önbellek temizlendi.")
                    st.rerun()
                vram_st = fetch_vram_status()
                if vram_st:
                    cuda_d = vram_st.get("cuda") or {}
                    st.caption(
                        f"🎮 **GPU:** `{cuda_d.get('device_name', 'CPU')}` "
                        f"*(PyTorch: `{cuda_d.get('torch_allocated_mb', 0):.0f} MB` / `{cuda_d.get('total_mb', 0):.0f} MB`)*"
                    )
                    loaded_m = vram_st.get("ollama_loaded_models") or []
                    if loaded_m:
                        m_str = ", ".join(f"`{m['name']}` ({m['vram_mb']:.0f} MB)" for m in loaded_m)
                        st.caption(f"🧠 **Ollama Aktif VRAM:** {m_str}")

    st.divider()
    with st.expander("📜 Sistem Talimatı (instruction.txt)", expanded=False):
        inst_data = fetch_instruction("/instruction") if api_online else None
        if inst_data:
            st.caption(f"Aktif Dosya: `instruction.txt` ({len(inst_data['content'])} karakter)")
            st.code(inst_data["content"], language="markdown")
        else:
            st.caption("Sunucu çevrimiçi olduğunda `instruction.txt` içeriği burada görüntülenir.")

    with st.expander("🔗 Bağlı Soru Talimatı (relation_instruction.txt)", expanded=False):
        rel_inst_data = fetch_instruction("/relation-instruction") if api_online else None
        if rel_inst_data:
            st.caption(f"Aktif Dosya: `relation_instruction.txt` ({len(rel_inst_data['content'])} karakter)")
            st.code(rel_inst_data["content"], language="markdown")
        else:
            st.caption("Sunucu çevrimiçi olduğunda `relation_instruction.txt` içeriği burada görüntülenir.")

    with st.expander("👁️ Görsel Okuma Talimatı (vision_instruction.txt)", expanded=False):
        vis_inst_data = fetch_instruction("/vision-instruction") if api_online else None
        if vis_inst_data:
            st.caption(f"Aktif Dosya: `vision_instruction.txt` ({len(vis_inst_data['content'])} karakter)")
            st.code(vis_inst_data["content"], language="markdown")
        else:
            st.caption("Sunucu çevrimiçi olduğunda `vision_instruction.txt` içeriği burada görüntülenir.")

    with st.expander("🎓 Ders Notu Talimatı (study_notes_instruction.txt)", expanded=False):
        sn_inst_data = fetch_instruction("/study-notes-instruction") if api_online else None
        if sn_inst_data:
            st.caption(f"Aktif Dosya: `study_notes_instruction.txt` ({len(sn_inst_data['content'])} karakter)")
            st.code(sn_inst_data["content"], language="markdown")
        else:
            st.caption("Sunucu çevrimiçi olduğunda `study_notes_instruction.txt` içeriği burada görüntülenir.")

    with st.expander("📋 Hata Günlüğü (hatalar.md)", expanded=False):
        err_log_text = read_error_log()
        if err_log_text:
            st.caption("Karşılaşılan tüm geçmiş ve canlı hatalar otomatik kaydedilir:")
            st.code(err_log_text[-3500:], language="markdown")
        else:
            st.caption("Henüz hata kaydı bulunmuyor.")

    st.divider()
    st.page_link("pages/2_Sirket_Veritabani.py", label="Şirket Veritabanı (Tablo & PK/FK)", icon="🗄️")
    st.page_link("pages/1_Mayin_Tarlasi.py", label="Mayın Tarlası (Mola Sayfası)", icon="💣")

tab1, tab2, tab3 = st.tabs(
    [
        "📄 1. Çoklu Doküman & URL Yükleme",
        "🧠 2. Arama, Rerank & Cevap",
        "🎓 3. Ders Notu Hazırlayıcı",
    ]
)

# --- SEKME 1: INGESTION INSPECTOR ---
with tab1:
    st.subheader("Çoklu Format (PDF, Word, PPTX, Excel, CSV, MD, TXT), Görsel/El Yazısı (.JPG/.PNG) & Web URL Yükleyici")
    up_col1, up_col2 = st.columns([3, 2])

    with up_col1:
        uploaded_file = st.file_uploader(
            "Analiz edilecek belgeyi veya el yazısı/tablo görselini seç",
            type=["pdf", "docx", "pptx", "xlsx", "csv", "md", "txt", "jpg", "jpeg", "png", "webp"],
        )
        use_vision_llm = st.checkbox(
            "👁️ Görsellerde ve Taranmış/El Yazısı PDF Sayfalarında Vision LLM (qwen3-vl:4b-instruct — RTX 4060) Kullan",
            value=True,
            help="Görselde önce okunabilir yazı olup olmadığını (vision_instruction.txt) denetler; el yazısı defter notlarını, tabloları ve taranmış sayfaları qwen3-vl:4b-instruct Vision LLM ile okur.",
        )

        if uploaded_file is not None:
            if st.button("📥 Dosyayı İşle ve Veritabanına Kaydet", type="primary"):
                with st.spinner(f"`{uploaded_file.name}` Vision LLM / ayrıştırıcı ile okunuyor, BGE-M3 vektörleri üretiliyor..."):
                    try:
                        mime = uploaded_file.type or "application/octet-stream"
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), mime)}
                        res = requests.post(
                            f"{API_URL}/upload",
                            params={"enable_ocr": True, "use_vision_llm": use_vision_llm},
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
    st.subheader("🧭 Function Calling Router (RAG + PostgreSQL Text-to-SQL) & Reranker İzleyici")

    with st.form("rag_search_form", clear_on_submit=False):
        question = st.text_input(
            "Dokümanlara, Görsellere ve/veya Şirket PostgreSQL Veritabanına sorunuzu yazın:",
            placeholder="Örn: 2026'da en çok net kâr getiren 3 satışçımız kimdir? (veya doküman + görsel + DB hibrit soru)"
        )
        attached_query_image = st.file_uploader(
            "🖼️ Soruya Doğrudan Resim / El Yazısı Fotoğrafı Ekle (Opsiyonel — qwen3-vl:4b-instruct Vision LLM):",
            type=["jpg", "jpeg", "png", "webp"],
            key="query_inline_image",
            help="Eklenen görselde önce okunabilir yazı olup olmadığı kontrol edilir; yazı varsa cevaba işlenir, yoksa okunabilir yazı bulunmadığı bildirilir.",
        )
        btn_col1, btn_col2 = st.columns([3, 1])
        with btn_col1:
            submitted = st.form_submit_button("🔍 Sorgula ve Adımları Göster", type="primary", use_container_width=True)
        with btn_col2:
            reset_clicked = st.form_submit_button("🔄 Hafızayı Sıfırla", use_container_width=True)

    if reset_clicked:
        st.session_state["current_session_id"] = uuid.uuid4().hex[:16]
        st.session_state["chat_history"] = []
        st.session_state.pop("ask_data", None)
        st.toast("Yeni sohbet oturumu başlatıldı ve hafıza temizlendi.")
        st.rerun()

    if submitted:
        st.session_state["rendered_pages"] = {}
        st.session_state["active_citation_preview"] = None
        if not question.strip():
            st.warning("Lütfen bir soru yazın.")
        elif not api_online:
            st.error("FastAPI sunucusuna (`127.0.0.1:8000`) ulaşılamıyor. Lütfen arka plan sunucusunu kontrol edin.")
        else:
            img_b64 = None
            img_fname = None
            if attached_query_image is not None:
                img_b64 = base64.b64encode(attached_query_image.getvalue()).decode("ascii")
                img_fname = attached_query_image.name

            payload = {
                "question": question.strip(),
                "source_filter": selected_source,
                "chat_history": st.session_state["chat_history"] if use_memory else None,
                "use_query_expansion": use_expansion,
                "use_parent_context": use_parent_ctx,
                "use_agentic_rag": use_agentic,
                "use_tool_router": use_tool_router,
                "use_relation_check": use_relation_check and use_memory,
                "use_memory": use_memory,
                "use_semantic_cache": use_semantic_cache,
                "session_id": st.session_state["current_session_id"] if use_memory else None,
                "image_base64": img_b64,
                "image_filename": img_fname,
            }

            try:
                async_res = requests.post(f"{API_URL}/ask/async", json=payload, timeout=15)
                if async_res.status_code == 200:
                    job_data = async_res.json()
                    st.session_state["active_job_id"] = job_data["job_id"]
                    st.session_state.pop("ask_data", None)
                elif async_res.status_code == 404:
                    # Eski sunucu sürümü açıksa senkron /ask uç noktasına yedeklen
                    with st.spinner("Sorgu işleniyor..."):
                        fallback_res = requests.post(f"{API_URL}/ask", json=payload, timeout=(10, 300))
                        if fallback_res.status_code == 200:
                            ans_json = fallback_res.json()
                            st.session_state["ask_data"] = ans_json
                            if use_memory and ans_json.get("answer"):
                                st.session_state["chat_history"].append({"role": "user", "content": question.strip()})
                                st.session_state["chat_history"].append({"role": "assistant", "content": ans_json["answer"]})
                        else:
                            st.error(f"Sunucu Hatası ({fallback_res.status_code}): {fallback_res.text}")
                else:
                    st.error(f"Sunucu Hatası ({async_res.status_code}): {async_res.text}")
            except Exception as exc:
                log_error(
                    source="Streamlit UI (/ask/async)",
                    title="Arka Plan Sorgusu Başlatma Hatası",
                    error=exc,
                    context={"question": question.strip()},
                )
                st.error(f"Arama başlatılırken hata oluştu: {exc}")

    if st.session_state.get("active_job_id"):
        @st.fragment(run_every=1.2)
        def _active_query_live_panel():
            j_id = st.session_state.get("active_job_id")
            if not j_id:
                return
            try:
                j_res = requests.get(f"{API_URL}/ask/job/{j_id}", timeout=5)
                if j_res.status_code != 200:
                    st.session_state["active_job_id"] = None
                    return
                job = j_res.json()
            except requests.RequestException:
                st.warning("Sunucudan canlı durum alınamıyor, yeniden deneniyor...")
                return

            status = job.get("status")
            pct = max(3, min(100, int(job.get("percent", 5))))
            msg = job.get("message", "İşleniyor...")

            if status == "running":
                p_col1, p_col2 = st.columns([3, 1])
                with p_col1:
                    st.progress(pct, text=f"⏳ %{pct} — {msg}")
                with p_col2:
                    if st.button("💣 Mayın Tarlası'na Geç", use_container_width=True, help="Sorgu arka planda kesilmeden devam eder ve bittiğinde sesli + görsel bildirim verir!"):
                        st.switch_page("pages/1_Mayin_Tarlasi.py")

                partial_ans = job.get("answer", "")
                if partial_ans:
                    st.markdown("### 🤖 Adım 4: Ollama Nihai Yanıtı (Canlı Akış)")
                    with st.container(border=True):
                        st.markdown(partial_ans + " ▌")
            elif status == "done":
                was_unnotified = not job.get("notified", False)
                apply_completed_job_to_session(API_URL, job)
                if was_unnotified:
                    st.toast("✅ Sorgulama tamamlandı!", icon="🔔")
                    play_chime_html()
                st.rerun()
            elif status == "error":
                st.session_state["active_job_id"] = None
                st.error(f"Arka plan sorgu hatası: {job.get('error')}")

        _active_query_live_panel()

    if "ask_data" in st.session_state:
        ans_data = st.session_state["ask_data"]
        streamed_now = st.session_state.pop("_streamed_this_turn", False)

        if not streamed_now:
            st.markdown("### 🤖 Adım 4: Ollama Nihai Yanıtı")
            cache_hit_meta = ans_data.get("cache_hit") or {}
            if cache_hit_meta.get("hit"):
                st.success(
                    f"⚡ **Anlamsal Önbellekten Getirildi** — Benzerlik: **%{cache_hit_meta.get('similarity', 1.0) * 100:.1f}** "
                    f"*(Arama Süresi: `{cache_hit_meta.get('lookup_ms', 0)} ms` | Eşleşen Soru: `{cache_hit_meta.get('matched_question', '')[:85]}`)*"
                )
            st.info(ans_data.get("answer", ""))

        # Tek tıkla PDF / Excel / Markdown Rapor Dışa Aktarma Çubuğu
        exp_c1, exp_c2, exp_c3 = st.columns(3)
        with exp_c1:
            st.download_button(
                label="📄 Yanıtı PDF Raporu İndir",
                data=export_answer_to_pdf_bytes(ans_data),
                file_name="yanit_kanit_raporu.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="dl_ans_pdf",
            )
        with exp_c2:
            st.download_button(
                label="📥 SQL & Özeti Excel (.xlsx) İndir",
                data=export_sql_results_to_excel_bytes(ans_data),
                file_name="kurumsal_sql_analiz.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="dl_ans_xlsx",
            )
        with exp_c3:
            st.download_button(
                label="📝 Yanıtı Markdown (.md) İndir",
                data=export_answer_to_markdown(ans_data).encode("utf-8"),
                file_name="yanit_raporu.md",
                mime="text/markdown",
                use_container_width=True,
                key="dl_ans_md",
            )

        if len(st.session_state["chat_history"]) >= 2:
            with st.expander(f"💬 Aktif Oturum Konuşma Geçmişi ({len(st.session_state['chat_history']) // 2} Tur)", expanded=False):
                for m_idx, turn in enumerate(st.session_state["chat_history"], start=1):
                    role_icon = "🧑 **Kullanıcı:**" if turn.get("role") == "user" else "🤖 **Asistan:**"
                    st.markdown(f"{role_icon}\n\n{turn.get('content', '')}")
                    if m_idx < len(st.session_state["chat_history"]):
                        st.divider()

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

        rel_data = ans_data.get("relation") or {}
        if rel_data.get("checked"):
            with st.container(border=True):
                if rel_data.get("is_related"):
                    st.markdown(
                        "**🔗 Adım 0 (Bağlı Soru Analizi — `relation_instruction.txt`):** "
                        "`Önceki Soruyla İLİŞKİLİ (Takip Sorusu)`"
                    )
                    if rel_data.get("standalone_question") and rel_data["standalone_question"] != ans_data.get("question"):
                        st.markdown(f"↳ **Çözümlenen Müstakil Soru:** `{rel_data['standalone_question']}`")
                else:
                    st.markdown(
                        "**🆕 Adım 0 (Bağlı Soru Analizi — `relation_instruction.txt`):** "
                        "`Önceki Sorudan BAĞIMSIZ Yeni Konu (Eski sohbet bağlamı izole edildi)`"
                    )
                if rel_data.get("reason"):
                    st.caption(f"Gerekçe: {rel_data['reason']}")

        vis_data = ans_data.get("vision") or {}
        if vis_data:
            with st.container(border=True):
                has_txt = vis_data.get("has_readable_text")
                v_fname = vis_data.get("filename", "Görsel")
                v_model = vis_data.get("model", "qwen3-vl:4b")
                if has_txt:
                    st.markdown(
                        f"**👁️ Vision LLM Görsel Analizi (`{v_model}` — `{v_fname}`):** "
                        "`✅ Okunabilir Yazı Tespit Edildi ve Yanıta İşlendi`"
                    )
                    if vis_data.get("visual_summary"):
                        st.caption(vis_data["visual_summary"])
                    if vis_data.get("extracted_markdown"):
                        with st.expander("📝 Görselden Çıkarılan Metni / El Yazısını Gör", expanded=False):
                            st.markdown(vis_data["extracted_markdown"])
                else:
                    st.markdown(
                        f"**👁️ Vision LLM Görsel Analizi (`{v_model}` — `{v_fname}`):** "
                        "`⚠️ Görselde Okunabilir Bir Yazı Bulunamadı`"
                    )
                    if vis_data.get("visual_summary"):
                        st.caption(vis_data["visual_summary"])

        router_data = ans_data.get("router") or {}
        if router_data:
            r_badge = router_data.get("badge", "📚 Doküman Arama")
            r_reason = router_data.get("reason", "")
            with st.container(border=True):
                st.markdown(f"**🧭 Adım 1 (Function Calling Yönlendirici Kararı):** `{r_badge}`")
                if r_reason and r_reason != r_badge:
                    st.caption(f"Gerekçe: {r_reason}")
                t_calls = router_data.get("tool_calls") or []
                if t_calls:
                    with st.expander(f"🔧 Çağrılan Function Calling Araçları ({len(t_calls)} araç)", expanded=False):
                        st.json(t_calls)

        sql_results_list = ans_data.get("sql_results") or []
        if sql_results_list:
            st.markdown("### 🗄️ Adım 2A: PostgreSQL Text-to-SQL Sorgusu ve Canlı Sonuç Tablosu")
            for s_idx, s_item in enumerate(sql_results_list, start=1):
                retry_tag = " *(🔄 Otomatik Şema Düzeltme Uygulandı)*" if s_item.get("retried") and s_item.get("ok") else ""
                with st.container(border=True):
                    st.markdown(
                        f"**SQL Sorgusu #{s_idx}** — `{s_item.get('row_count', 0)}` satır döndü{retry_tag}"
                    )
                    if s_item.get("explanation"):
                        st.caption(s_item["explanation"])
                    if s_item.get("sql"):
                        st.code(s_item["sql"], language="sql")
                    if s_item.get("ok"):
                        rows_data = s_item.get("rows") or []
                        if rows_data:
                            st.dataframe(pd.DataFrame(rows_data), use_container_width=True, hide_index=True)

                            # --- OTOMATİK İŞ ZEKASI GRAFİĞİ (TEXT-TO-CHART) ---
                            bi_spec = prepare_bi_dataframe_and_spec(rows_data, question=ans_data.get("question", ""))
                            if bi_spec is not None:
                                st.markdown("#### 📊 Otomatik İş Zekası (BI) Görselleştirmesi")
                                kpis = bi_spec["kpis"]
                                k1, k2, k3 = st.columns(3)
                                k1.metric(f"Toplam — {kpis['metric_label']}", f"{kpis['total']:,.2f}")
                                k2.metric(f"Ortalama — {kpis['metric_label']}", f"{kpis['average']:,.2f}")
                                k3.metric(f"Zirve ({kpis['top_label']})", f"{kpis['top_value']:,.2f}")

                                ctrl_c1, ctrl_c2 = st.columns([2, 3])
                                type_options = ["bar", "line"] + (["donut"] if bi_spec["can_donut"] else [])
                                type_labels = {
                                    "bar": "📊 Sütun Grafiği",
                                    "line": "📈 Çizgi Trend Grafiği",
                                    "donut": "🍩 Oransal Dağılım (Donut)",
                                }
                                default_t_idx = type_options.index(bi_spec["recommended_type"]) if bi_spec["recommended_type"] in type_options else 0
                                with ctrl_c1:
                                    chosen_c_type = st.radio(
                                        "Grafik Türü:",
                                        type_options,
                                        index=default_t_idx,
                                        format_func=lambda k: type_labels.get(k, k),
                                        horizontal=True,
                                        key=f"bi_chart_type_{s_idx}",
                                    )
                                with ctrl_c2:
                                    if len(bi_spec["metric_cols"]) > 1 and chosen_c_type != "donut":
                                        chosen_metrics = st.multiselect(
                                            "Karşılaştırılacak Göstergeler:",
                                            options=bi_spec["metric_cols"],
                                            default=bi_spec["metric_cols"][:2],
                                            format_func=humanize_column_name,
                                            key=f"bi_metrics_{s_idx}",
                                        )
                                    else:
                                        chosen_metrics = [bi_spec["primary_metric"]]

                                alt_chart = build_altair_bi_chart(
                                    bi_spec,
                                    chart_type=chosen_c_type,
                                    selected_metrics=chosen_metrics or [bi_spec["primary_metric"]],
                                )
                                st.altair_chart(alt_chart, use_container_width=True)
                        else:
                            st.info("Sorgu başarıyla çalıştı ancak eşleşen satır bulunamadı (0 kayıt).")
                    else:
                        st.error(f"Text-to-SQL Hatası: {s_item.get('error')}")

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

        if router_data.get("use_rag", True):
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
                        if s_doc.lower().endswith((".pdf", ".jpg", ".jpeg", ".png", ".webp")):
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

# --- SEKME 3: DERS NOTU & KONU ÖZETİ HAZIRLAYICI ---
with tab3:
    st.subheader("🎓 Kaynak Doğrulamalı Üniversite Ders Notu & Konu Özeti Hazırlayıcı")
    st.caption(
        "Yüklediğiniz ders kitaplarından, sunum slaytlarından veya el yazısı notlarınızdan **%100 belgeye sadık ve sayfa referanslı (`[Doküman, Sayfa X]`)** "
        "yapılandırılmış ders notu üretir; dışarıdan bilgi uydurmaz ve tek tıkla A4 PDF / Markdown olarak indirir."
    )

    if not api_online:
        st.warning("Ders notu hazırlamak için FastAPI sunucusunun (`127.0.0.1:8000`) çalışır durumda olması gerekir.")
    elif not docs:
        st.info("Henüz yüklü bir ders dokümanı bulunmuyor. Lütfen önce 1. sekmeden PDF, slayt veya ders notu yükleyin.")
    else:
        sn_col1, sn_col2, sn_col3 = st.columns([2, 2, 1])
        sn_doc_options = ["Tüm Yüklü Dokümanlar"] + [f"{d['source']} ({d['chunks']} parça)" for d in docs]
        sn_raw_sources = [None] + [d["source"] for d in docs]

        with sn_col1:
            sn_doc_idx = st.selectbox(
                "📚 Kaynak Ders Dokümanı:",
                range(len(sn_doc_options)),
                index=1 if len(docs) == 1 else 0,
                format_func=lambda i: sn_doc_options[i],
                key="sn_doc_select",
            )
            sn_source = sn_raw_sources[sn_doc_idx]

        mode_map = {
            "topic": "🎯 Konu / Ünite Başlığına Göre",
            "page_range": "📑 Sayfa / Slayt Aralığına Göre",
            "full_doc": "📚 Seçili Belgenin Genel Ders Özeti",
        }
        with sn_col2:
            sn_mode = st.selectbox(
                "🧭 Not Çıkarma Kapsamı:",
                list(mode_map.keys()),
                format_func=lambda k: mode_map[k],
                key="sn_mode_select",
            )

        with sn_col3:
            sn_max_chunks = st.number_input(
                "Bölüm Derinliği:",
                min_value=4,
                max_value=16,
                value=12,
                step=2,
                help="Ders notu çıkarılırken taranacak maksimum geniş (2.000 karakterlik Parent) kaynak bölüm sayısı.",
                key="sn_max_chunks",
            )

        style_map = {
            "comprehensive": "📝 Kapsamlı Ders Notu (Tanımlar + Detaylı Anlatım + Karşılaştırma Tablosu + Vaka Örnekleri + Kritik Noktalar)",
            "exam_cram": "⚡ Sınav Öncesi Hızlı Tekrar Özeti (Vurucu Hap Bilgiler, Kilit Farklar ve Özet Tablo)",
            "tables_and_concepts": "📊 Kavram Sözlüğü & Karşılaştırma Tabloları Odaklı Ders Notu",
        }
        sn_style = st.selectbox(
            "📐 Ders Notu Detay ve Şablon Stili:",
            list(style_map.keys()),
            format_func=lambda k: style_map[k],
            key="sn_style_select",
        )

        sn_topic = ""
        sn_start_pg = None
        sn_end_pg = None

        if sn_mode == "topic":
            sn_topic = st.text_input(
                "🎯 Çalışmak İstediğiniz Konu veya Ünite Başlığı:",
                placeholder="Örn: Porter'ın 5 Rekabetçi Gücü ve Stratejiler | Özel IPv4, NAT ve Kapsülleme | Veri Ambarı ve Hadoop",
                key="sn_topic_input",
            )
        elif sn_mode == "page_range":
            pg_c1, pg_c2, pg_c3 = st.columns([1, 1, 2])
            with pg_c1:
                sn_start_pg = int(st.number_input("Başlangıç Sayfası / Slaytı:", min_value=1, value=1, step=1, key="sn_p_start"))
            with pg_c2:
                sn_end_pg = int(st.number_input("Bitiş Sayfası / Slaytı:", min_value=1, value=20, step=1, key="sn_p_end"))
            with pg_c3:
                sn_topic = st.text_input(
                    "Not Başlığı (Opsiyonel):",
                    placeholder="Örn: Hafta 3 - Ağ Katmanları Ders Notu",
                    key="sn_range_title",
                )
        else:
            sn_topic = st.text_input(
                "Not Başlığı (Opsiyonel):",
                value=f"{sn_source} — Genel Ders Notu" if sn_source else "Genel Ders Özeti",
                key="sn_full_title",
            )

        sn_extra_focus = st.text_input(
            "💡 Özel Öğrenci Vurgusu (Opsiyonel):",
            placeholder="Örn: Vaka analizlerindeki sayısal rakamları ve kavramlar arası farkları özellikle vurgula",
            key="sn_extra_focus",
        )

        if st.button("📖 Yapılandırılmış Ders Notunu Hazırla", type="primary", use_container_width=True, key="btn_gen_study_notes"):
            if sn_mode == "topic" and not sn_topic.strip():
                st.warning("Lütfen ders notu çıkarılacak konu veya ünite başlığını yazın.")
            elif sn_mode == "page_range" and sn_start_pg and sn_end_pg and sn_start_pg > sn_end_pg:
                st.warning("Başlangıç sayfası bitiş sayfasından büyük olamaz.")
            else:
                st.session_state["sn_rendered_pages"] = {}
                st.session_state["sn_active_preview"] = None
                sn_payload = {
                    "mode": sn_mode,
                    "topic": sn_topic.strip() or None,
                    "source_filter": sn_source,
                    "start_page": sn_start_pg,
                    "end_page": sn_end_pg,
                    "style": sn_style,
                    "extra_focus": sn_extra_focus.strip() or None,
                    "max_chunks": int(sn_max_chunks),
                }

                prog_bar = st.progress(8, text="⏳ %8 — Ders dokümanı taranıyor...")
                live_box = st.empty()
                collected_meta: dict = {}
                notes_tokens: list[str] = []
                stream_error: Optional[str] = None

                try:
                    with requests.post(
                        f"{API_URL}/study-notes/stream",
                        json=sn_payload,
                        stream=True,
                        timeout=(10, 600),
                    ) as s_resp:
                        if s_resp.status_code == 404:
                            # Eski sunucu açıksa senkron uç noktaya yedeklen
                            sync_r = requests.post(f"{API_URL}/study-notes", json=sn_payload, timeout=(10, 600))
                            if sync_r.status_code == 200:
                                st.session_state["study_notes_data"] = sync_r.json()
                                prog_bar.empty()
                                st.rerun()
                            else:
                                stream_error = sync_r.text
                        elif s_resp.status_code != 200:
                            stream_error = s_resp.text
                        else:
                            for raw_line in s_resp.iter_lines(decode_unicode=True):
                                if not raw_line:
                                    continue
                                evt = json.loads(raw_line)
                                e_type = evt.get("type")
                                if e_type == "progress":
                                    p_val = max(5, min(100, int(evt.get("percent", 25))))
                                    prog_bar.progress(p_val, text=f"⏳ %{p_val} — {evt.get('message', '')}")
                                elif e_type == "metadata":
                                    collected_meta = {k: v for k, v in evt.items() if k != "type"}
                                elif e_type == "token":
                                    notes_tokens.append(evt.get("content", ""))
                                    if len(notes_tokens) % 6 == 0:
                                        pct_now = min(98, 68 + len(notes_tokens) // 28)
                                        prog_bar.progress(pct_now, text=f"✍️ %{pct_now} — Ders notu yazılıyor...")
                                    with live_box.container(border=True):
                                        st.markdown("".join(notes_tokens) + " ▌")
                                elif e_type == "error":
                                    stream_error = evt.get("content", "Bilinmeyen hata")
                                elif e_type == "done":
                                    break
                except requests.RequestException as exc:
                    stream_error = f"Sunucu bağlantı hatası: {exc}"

                prog_bar.empty()
                live_box.empty()

                if stream_error:
                    st.error(f"Ders notu oluşturulamadı: {stream_error}")
                elif notes_tokens:
                    collected_meta["notes_markdown"] = "".join(notes_tokens).strip()
                    st.session_state["study_notes_data"] = collected_meta
                    st.toast("🎓 Ders notunuz hazırlandı!", icon="📖")

        if "study_notes_data" in st.session_state:
            sn_data = st.session_state["study_notes_data"]
            notes_md_text = sn_data.get("notes_markdown", "")
            sn_sources = sn_data.get("sources", [])

            st.success(
                f"✅ **Kapsam:** `{sn_data.get('scope_label', '')}` — "
                f"**{len(sn_sources)}** doğrulanmış kaynak bölümden kronolojik sırayla üretildi."
            )

            dl_c1, dl_c2 = st.columns(2)
            safe_slug = re.sub(r"[^\w\-]+", "_", (sn_data.get("title") or "ders_notu").lower()).strip("_")[:42] or "ders_notu"
            with dl_c1:
                st.download_button(
                    label="📄 Ders Notunu A4 PDF Olarak İndir",
                    data=export_study_notes_to_pdf_bytes(sn_data),
                    file_name=f"{safe_slug}_ders_notu.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                    key="dl_study_note_pdf",
                )
            with dl_c2:
                st.download_button(
                    label="📝 Ders Notunu Markdown (.md) Olarak İndir",
                    data=notes_md_text.encode("utf-8"),
                    file_name=f"{safe_slug}_ders_notu.md",
                    mime="text/markdown",
                    use_container_width=True,
                    key="dl_study_note_md",
                )

            with st.container(border=True):
                st.markdown(notes_md_text)

            # Ders notundaki [Doküman, Sayfa X] atıflarını orijinal PDF sayfasında sarı fosforlu açma butonları
            sn_citations = extract_answer_citations(notes_md_text)
            if "sn_rendered_pages" not in st.session_state:
                st.session_state["sn_rendered_pages"] = {}
            if sn_citations:
                st.caption("🖍️ **Kaynak Doğrulama — Ders Notundaki Sayfaları Orijinal Belgede Sarı Fosforlu Aç:**")
                sn_pcols = st.columns(min(4, len(sn_citations)))
                for c_i, (c_doc, c_pg) in enumerate(sn_citations[:12]):
                    with sn_pcols[c_i % len(sn_pcols)]:
                        if st.button(f"📄 {c_doc} — S. {c_pg}", key=f"sn_cite_{c_i}_{c_doc}_{c_pg}", use_container_width=True):
                            matched_t = [
                                s["text"]
                                for s in sn_sources
                                if (s.get("metadata", {}).get("source") or "").lower() == c_doc.lower()
                                and str(c_pg.split("-")[0]) in str(s.get("metadata", {}).get("page", ""))
                            ]
                            if not matched_t:
                                matched_t = [
                                    s["text"]
                                    for s in sn_sources
                                    if (s.get("metadata", {}).get("source") or "").lower() == c_doc.lower()
                                ]
                            hl_t = "\n".join(matched_t[:2])
                            c_key = f"sn::{c_doc}::{c_pg}"
                            if c_key not in st.session_state["sn_rendered_pages"]:
                                with st.spinner(f"`{c_doc}` Sayfa {c_pg} çiziliyor..."):
                                    st.session_state["sn_rendered_pages"][c_key] = request_highlighted_page(c_doc, c_pg, hl_t)
                            st.session_state["sn_active_preview"] = (c_doc, c_pg, c_key)

            sn_prev = st.session_state.get("sn_active_preview")
            if sn_prev:
                p_doc, p_pg, p_key = sn_prev
                p_res = st.session_state["sn_rendered_pages"].get(p_key)
                if p_res:
                    with st.container(border=True):
                        hc1, hc2 = st.columns([5, 1])
                        with hc1:
                            if p_res["ok"]:
                                st.markdown(
                                    f"**🖼️ `{p_doc}` — Sayfa {p_res['resolved_page']}** "
                                    f"*(✨ {p_res['highlights']} kanıt alanı sarı fosforlu işaretlendi)*"
                                )
                            else:
                                st.warning(p_res["error"])
                        with hc2:
                            if st.button("✖ Kapat", key="close_sn_preview", use_container_width=True):
                                st.session_state["sn_active_preview"] = None
                                st.rerun()
                        if p_res["ok"]:
                            st.image(p_res["png"], use_container_width=True)

            if sn_sources:
                with st.expander(f"📚 Ders Notunda Kullanılan Kaynak Bölümler ({len(sn_sources)} Bölüm)", expanded=False):
                    for idx_s, s_blk in enumerate(sn_sources, start=1):
                        sm = s_blk.get("metadata", {})
                        st.markdown(
                            f"**Bölüm #{idx_s}** — `{sm.get('source')} | Sayfa {sm.get('page')}` "
                            f"{'(`' + sm.get('section') + '`)' if sm.get('section') else ''}"
                        )
                        st.write(s_blk.get("expanded_text") or s_blk.get("text"))
                        if idx_s < len(sn_sources):
                            st.divider()
