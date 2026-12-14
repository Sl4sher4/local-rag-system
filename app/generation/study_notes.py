import re
from pathlib import Path
from typing import Any, Iterator, Optional

import ollama
import pymupdf

from app.core.config import settings
from app.core.error_logger import log_error
from app.generation.llm import expand_queries_bilingual, sanitize_prompt_injection
from app.retrieval.agentic import is_stub_or_index_chunk
from app.retrieval.embedder import embedder
from app.retrieval.page_renderer import get_docs_dir
from app.retrieval.reranker import reranker
from app.retrieval.vector_store import LocalVectorStore, vector_store

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_PAREN_CITE_RE = re.compile(
    r"\(([^()\n\[\]]+?\.(?:pdf|docx|pptx|xlsx|csv|md|txt|jpg|jpeg|png|webp)\s*,\s*Sayfa\s*[0-9]+(?:\s*[-,]\s*[0-9]+)*)\)",
    flags=re.IGNORECASE,
)
_BACKTICK_CITE_RE = re.compile(
    r"`(\[[^\[\]\n]+?\s*,\s*Sayfa\s*[0-9]+(?:\s*[-,]\s*[0-9]+)*\])`",
    flags=re.IGNORECASE,
)


def _clean_study_note_markdown(raw_text: str) -> str:
    """Kaynak etiketlerini [Doküman, Sayfa X] formatına standartlaştırır ve tablo içi <br> etiketlerini temizler."""
    txt = _CJK_RE.sub("", raw_text or "")
    txt = re.sub(r"<br\s*/?>", "; ", txt, flags=re.IGNORECASE)
    txt = _BACKTICK_CITE_RE.sub(r"\1", txt)
    txt = _PAREN_CITE_RE.sub(r"[\1]", txt)
    # Başlıktaki gereksiz köşeli parantez kalıbını temizle: '# 📖 [Başlık]' -> '# 📖 Başlık'
    txt = re.sub(r"^(#{1,2}\s*(?:📖\s*)?)\[([^\[\]\n]+)\]", r"\1\2", txt, flags=re.MULTILINE)
    txt = re.sub(r"\*\*Türkçe Terim \(English Term\):\*\*\s*", "**", txt)
    # Eğer '**Phishing [' oluştuysa '**Phishing:** [' yap
    txt = re.sub(r"^\-\s*\*\*([^*\n:\[]+?)(\s*\[)", r"- **\1:**\2", txt, flags=re.MULTILINE)
    return txt.strip()

_ENDMATTER_PATTERNS = re.compile(
    r"(?:"
    r"chapter\s+\d+\s+references|"
    r"hands-on\s+mis\s+projects|"
    r"discussion\s+questions|"
    r"management\s+decision\s+problems|"
    r"collaboration\s+and\s+teamwork\s+project|"
    r"interview\s+questions\s*\n|"
    r"job\s+requirements\s*\n|"
    r"_mis\s+quarterly_\s+\d+|"
    r"_journal\s+of\s+management\s+information\s+systems_"
    r")",
    flags=re.IGNORECASE,
)

DEFAULT_FALLBACK_STUDY_NOTES_INSTRUCTION = (
    "Yalnızca <dokuman> içindeki parçalara dayanarak Türkçe, akademik ve yapılandırılmış bir ders notu hazırla. "
    "Dışarıdan bilgi uydurma ve her bilginin sonuna [Doküman, Sayfa X] kaynak etiketini ekle."
)

STYLE_INSTRUCTIONS = {
    "comprehensive": (
        "DETAY SEVİYESİ: Kapsamlı Üniversite Ders Notu. Tüm tanımları, alt başlıkları, işleyiş adımlarını, "
        "karşılaştırma tablosunu, varsa belgedeki vaka/şirket örneklerini ve sınav için kritik noktaları eksiksiz işle."
    ),
    "exam_cram": (
        "DETAY SEVİYESİ: Sınav Öncesi Hızlı Tekrar (Hap Bilgi) Özeti. Uzun paragraflar yerine kısa, vurucu maddeler, "
        "anahtar kelime tanımları, tek bakışlık karşılaştırma tablosu ve sınavda çıkma ihtimali yüksek kritik farkları yaz."
    ),
    "tables_and_concepts": (
        "DETAY SEVİYESİ: Kavram Sözlüğü ve Karşılaştırma Tabloları Odaklı Not. Tüm teknik terimleri madde madde tanımla "
        "ve konudaki kavramları boyutlarına göre (amaç, girdi/çıktı, avantaj/dezavantaj, kaynak sayfa) Markdown tablolarıyla karşılaştır."
    ),
}


def get_study_notes_instruction_path() -> Path:
    configured = Path(settings.STUDY_NOTES_INSTRUCTION_FILE)
    if configured.is_absolute():
        return configured
    cwd_candidate = Path.cwd() / configured
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (_PROJECT_ROOT / configured).resolve()


def load_study_notes_instruction() -> str:
    path = get_study_notes_instruction_path()
    try:
        if path.exists():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
    except OSError:
        pass
    return DEFAULT_FALLBACK_STUDY_NOTES_INSTRUCTION


def save_study_notes_instruction(content: str) -> Path:
    path = get_study_notes_instruction_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _first_page_int(page_label: Any) -> int:
    nums = re.findall(r"\d+", str(page_label or "1"))
    return int(nums[0]) if nums else 1


_BOLUM_PREFIX_RE = re.compile(r"^\[Bölüm:[^\]]+\]\s*", flags=re.MULTILINE)


def _is_chapter_endmatter_noise(chunk: dict[str, Any]) -> bool:
    """Bölüm sonu kaynakça, ödev soruları ve mülakat ipuçları gibi ders teorisi olmayan blokları eler."""
    if is_stub_or_index_chunk(chunk):
        return True
    raw_body = _BOLUM_PREFIX_RE.sub("", chunk.get("text") or "").strip()
    return _ENDMATTER_PATTERNS.search(raw_body) is not None


def extract_requested_chapter_numbers(topic: str) -> list[int]:
    """
    '7, 8 ve 10. chapter', 'Chapter 7, 8, 10', 'Bölüm 7-9', '7. ve 10. ünite' gibi ifadelerden
    istenen bölüm numaralarını sırasıyla çıkarır.
    """
    t = (topic or "").strip().lower()
    if not t:
        return []
    if not re.search(r"\b(?:chapter\w*|ch\.?|bölüm\w*|bolum\w*|ünite\w*|unite\w*)", t):
        return []

    # Önce '7-9' gibi aralıkları aç, sonra tekil sayıları yakala
    nums: list[int] = []
    for m_rng in re.finditer(r"\b(\d{1,2})\s*[-–]\s*(\d{1,2})\b", t):
        a, b = int(m_rng.group(1)), int(m_rng.group(2))
        if 1 <= a <= b <= 40 and (b - a) <= 6:
            for k in range(a, b + 1):
                if k not in nums:
                    nums.append(k)

    for m_num in re.finditer(r"\b(\d{1,2})\b", t):
        val = int(m_num.group(1))
        if 1 <= val <= 40 and val not in nums:
            nums.append(val)
    return nums[:6]


def resolve_chapters_from_pdf_toc(
    source_name: Optional[str],
    chapter_nums: list[int],
    available_sources: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """
    stored_docs altındaki PDF dosyasının gömülü İçindekiler (TOC) ağacını okuyarak
    istenen bölüm numaralarının gerçek [başlangıç_sayfası, bitiş_sayfası] aralıklarını ve tam başlıklarını bulur.
    """
    if not chapter_nums:
        return []

    docs_dir = get_docs_dir()
    candidate_pdfs: list[str] = []
    if source_name and source_name.lower().endswith(".pdf"):
        candidate_pdfs.append(source_name)
    elif available_sources:
        candidate_pdfs.extend([s for s in available_sources if s.lower().endswith(".pdf")])
    else:
        candidate_pdfs.extend([p.name for p in docs_dir.glob("*.pdf")])

    for pdf_name in candidate_pdfs:
        pdf_path = docs_dir / Path(pdf_name).name
        if not pdf_path.is_file():
            continue
        try:
            doc = pymupdf.open(str(pdf_path))
            total_pages = len(doc)
            toc = doc.get_toc()
            doc.close()
        except Exception:
            continue

        if not toc:
            continue

        # Üst seviye (Level 1 ve Level 2) TOC girdilerinden "7 Title..." veya "Chapter 7..." eşleşmelerini çıkar
        chapter_entries: list[dict[str, Any]] = []
        top_entries = [(lvl, " ".join(str(ttl).split()), int(pg)) for lvl, ttl, pg in toc if lvl <= 2 and int(pg) >= 1]
        for idx, (lvl, clean_ttl, start_pg) in enumerate(top_entries):
            m = re.match(r"^(?:chapter\s+|bölüm\s+|ünite\s+)?(\d{1,2})\b[\s\.:\-]*(.+)$", clean_ttl, flags=re.IGNORECASE)
            if not m:
                continue
            c_num = int(m.group(1))
            c_name = m.group(2).strip()
            # Bitiş sayfası: kendisinden sonra gelen bir sonraki L1/L2 başlığının 1 sayfa öncesi
            end_pg = total_pages
            for next_lvl, _, next_pg in top_entries[idx + 1 :]:
                if next_pg > start_pg:
                    end_pg = next_pg - 1
                    break
            chapter_entries.append(
                {
                    "chapter_num": c_num,
                    "chapter_title": f"Chapter {c_num}: {c_name}",
                    "source": pdf_name,
                    "start_page": start_pg,
                    "end_page": max(start_pg, end_pg),
                }
            )

        by_num = {e["chapter_num"]: e for e in chapter_entries}
        matched = [by_num[n] for n in chapter_nums if n in by_num]
        if matched:
            return matched

    return []


def collect_study_note_chunks(
    mode: str = "topic",
    topic: Optional[str] = None,
    source_filter: Optional[str] = None,
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
    max_chunks: int = 12,
    store: Optional[LocalVectorStore] = None,
) -> dict[str, Any]:
    """
    Ders notu üretimi için Qdrant'tan ilgili parçaları toplar ve ders akışının bozulmaması için
    kronolojik sayfa sırasına dizer.
    - Konu modunda 'Chapter 7, 8 ve 10' gibi bölüm numaraları tespit edilirse PDF TOC üzerinden
      her bölümün tam sayfa aralığını çözer ve bölüm sonu kaynakça/ödev sayfalarını temizleyerek
      her bölüme ayrı kanıt grubu (`chapter_groups`) oluşturur.
    """
    active_store = store or vector_store
    norm_mode = (mode or "topic").strip().lower()
    safe_max = max(3, min(int(max_chunks), 18))

    if norm_mode in ("page_range", "full_doc"):
        s_pg = start_page if norm_mode == "page_range" else None
        e_pg = end_page if norm_mode == "page_range" else None
        raw_blocks = active_store.fetch_document_chunks(
            source_name=source_filter,
            start_page=s_pg,
            end_page=e_pg,
            max_blocks=safe_max + 4,
        )
        pure_lecture = [b for b in raw_blocks if not _is_chapter_endmatter_noise(b)]
        non_index = [b for b in raw_blocks if not is_stub_or_index_chunk(b)]
        chosen = (pure_lecture if len(pure_lecture) >= 2 else (non_index if non_index else raw_blocks))[:safe_max]
        scope_desc = (
            f"{source_filter or 'Tüm Dokümanlar'} (Sayfa {s_pg or 1} – {e_pg or 'Son'})"
            if norm_mode == "page_range"
            else f"{source_filter or 'Tüm Dokümanlar'} (Genel Belge Özeti)"
        )
        return {
            "mode": norm_mode,
            "scope_label": scope_desc,
            "retrieval_queries": [],
            "chunks": chosen,
            "chapter_groups": [],
        }

    # mode == 'topic'
    clean_topic = (topic or "").strip()
    if not clean_topic:
        raise ValueError("Konu modunda ders notu hazırlamak için lütfen bir konu başlığı yazın.")

    # 1) Önce 'Chapter 7, 8 ve 10' gibi PDF TOC bölüm numarası isteği var mı kontrol et
    req_ch_nums = extract_requested_chapter_numbers(clean_topic)
    if req_ch_nums:
        avail_srcs = [d["source"] for d in active_store.list_sources()]
        toc_chapters = resolve_chapters_from_pdf_toc(source_filter, req_ch_nums, available_sources=avail_srcs)
        if toc_chapters:
            per_ch_blocks = max(6, min(10, safe_max)) if len(toc_chapters) >= 2 else safe_max
            chapter_groups: list[dict[str, Any]] = []
            combined_chunks: list[dict[str, Any]] = []

            for ch_meta in toc_chapters:
                # Tüm bölüm bloklarını çek, önce bölüm sonu ödev/kaynakçayı temizle, sonra dengeli örnekle
                raw_ch = active_store.fetch_document_chunks(
                    source_name=ch_meta["source"],
                    start_page=ch_meta["start_page"],
                    end_page=ch_meta["end_page"],
                    max_blocks=60,
                )
                clean_ch = [b for b in raw_ch if not _is_chapter_endmatter_noise(b)]
                pool_ch = clean_ch if len(clean_ch) >= 2 else raw_ch
                if len(pool_ch) > per_ch_blocks:
                    n_p = len(pool_ch)
                    idxs = sorted({int(round(i * (n_p - 1) / float(max(1, per_ch_blocks - 1)))) for i in range(per_ch_blocks)})
                    chosen_ch = [pool_ch[i] for i in idxs]
                else:
                    chosen_ch = pool_ch
                if chosen_ch:
                    chapter_groups.append(
                        {
                            "chapter_num": ch_meta["chapter_num"],
                            "chapter_title": ch_meta["chapter_title"],
                            "source": ch_meta["source"],
                            "start_page": ch_meta["start_page"],
                            "end_page": ch_meta["end_page"],
                            "chunks": chosen_ch,
                        }
                    )
                    combined_chunks.extend(chosen_ch)

            if chapter_groups:
                ch_labels = ", ".join(
                    f"Ch.{g['chapter_num']} (S.{g['start_page']}–{g['end_page']})" for g in chapter_groups
                )
                src_lbl = chapter_groups[0]["source"]
                return {
                    "mode": "toc_chapters",
                    "scope_label": f"{src_lbl} — {ch_labels}",
                    "retrieval_queries": [g["chapter_title"] for g in chapter_groups],
                    "chunks": combined_chunks,
                    "chapter_groups": chapter_groups,
                }

    # 2) Standart Kavram / Konu Başlığı Hibrit RAG + Reranker Akışı
    pairs = expand_queries_bilingual([clean_topic], chat_history=None, enabled=settings.ENABLE_QUERY_EXPANSION)
    clean_q, rich_q = pairs[0] if pairs else (clean_topic, clean_topic)
    dense_vecs, sparse_vecs = embedder.encode([rich_q])

    cands = active_store.hybrid_search(
        dense_vecs[0],
        sparse_vecs[0],
        limit=28,
        prefetch_limit=72,
        source_filter=source_filter,
    )
    non_stub = [c for c in cands if not _is_chapter_endmatter_noise(c)]
    if len(non_stub) < 3:
        non_stub = [c for c in cands if not is_stub_or_index_chunk(c)]
    effective_cands = non_stub if len(non_stub) >= 3 else cands

    ranked = reranker.rerank(clean_q, effective_cands, top_k=safe_max)
    expanded = active_store.expand_context_chunks(ranked, neighbor_window=1) if ranked else []

    expanded.sort(
        key=lambda c: (
            str((c.get("metadata") or {}).get("source") or ""),
            _first_page_int((c.get("metadata") or {}).get("page")),
            int((c.get("metadata") or {}).get("chunk_index") or 0),
        )
    )
    scope_desc = f"Konu: {clean_topic}" + (f" ({source_filter})" if source_filter else " (Tüm Dokümanlar)")
    return {
        "mode": "topic",
        "scope_label": scope_desc,
        "retrieval_queries": [rich_q],
        "chunks": expanded[:safe_max],
        "chapter_groups": [],
    }


def build_study_note_messages(
    title_hint: str,
    chunks: list[dict[str, Any]],
    style: str = "comprehensive",
    extra_focus: Optional[str] = None,
) -> list[dict[str, str]]:
    """Ders notu üretimi için XML kaynak çapalı ve prompt injection korumalı mesaj listesi kurar."""
    sys_instruction = load_study_notes_instruction()
    safe_title, _ = sanitize_prompt_injection(title_hint or "Ders Konu Özeti")
    safe_focus, _ = sanitize_prompt_injection(extra_focus or "")
    style_directive = STYLE_INSTRUCTIONS.get(style, STYLE_INSTRUCTIONS["comprehensive"])

    xml_parts: list[str] = []
    for idx, c in enumerate(chunks, start=1):
        meta = c.get("metadata") or {}
        src = meta.get("source") or "Doküman"
        pg = meta.get("page") or 1
        sec = meta.get("section") or ""
        body = (c.get("expanded_text") or c.get("text") or "").strip()
        sec_attr = f' bolum="{sec}"' if sec else ""
        xml_parts.append(
            f'<parca sira="{idx}" kaynak="{src}" sayfa="{pg}"{sec_attr}>\n'
            f"{body}\n"
            f"(Bu parçanın kaynak etiketi: [{src}, Sayfa {pg}])\n"
            f"</parca>"
        )

    dokuman_block = "\n\n".join(xml_parts)
    focus_line = f"\nÖzel Vurgu / Öğrenci İsteği: {safe_focus}\n" if safe_focus.strip() else ""

    user_content = (
        f"<dokuman>\n{dokuman_block}\n</dokuman>\n\n"
        f"<ders_notu_istegi>\n"
        f"Hedef Konu / Kapsam: {safe_title}\n"
        f"{style_directive}"
        f"{focus_line}"
        f"</ders_notu_istegi>\n\n"
        f"<zorunlu_denetim>\n"
        f"- Yalnızca yukarıdaki <dokuman> parçalarında açıkça geçen bilgileri kullan; dış bilgi veya hayali örnek ekleme.\n"
        f"- Her tanım, madde, vaka ve tablo satırında ilgili parçanın `[DokümanAdı, Sayfa X]` etiketini eksiksiz belirt.\n"
        f"- Çıktıyı doğrudan düzenli Türkçe Markdown ders notu olarak başlat.\n"
        f"</zorunlu_denetim>"
    )

    return [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": user_content},
    ]


def _generate_single_section_note(
    title_hint: str,
    chunks: list[dict[str, Any]],
    style: str = "comprehensive",
    extra_focus: Optional[str] = None,
    num_predict: int = 3072,
) -> str:
    messages = build_study_note_messages(title_hint, chunks, style=style, extra_focus=extra_focus)
    res = ollama.chat(
        model=settings.OLLAMA_MODEL,
        messages=messages,
        options={
            "temperature": 0.12,
            "repeat_penalty": 1.10,
            "num_predict": num_predict,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    )
    content = res.get("message", {}).get("content", "")
    return _clean_study_note_markdown(content)


def generate_study_notes(
    title_hint: str,
    chunks: list[dict[str, Any]],
    style: str = "comprehensive",
    extra_focus: Optional[str] = None,
    chapter_groups: Optional[list[dict[str, Any]]] = None,
) -> str:
    if not chunks and not chapter_groups:
        return "Seçilen kapsam veya konuyla eşleşen hiçbir doküman parçası bulunamadı. Lütfen önce ders dokümanınızı yükleyin veya sayfa aralığını kontrol edin."

    try:
        if chapter_groups and len(chapter_groups) >= 2:
            sections_out: list[str] = []
            for grp in chapter_groups:
                ch_heading = f"{grp['chapter_title']} (Sayfa {grp['start_page']}–{grp['end_page']})"
                sec_md = _generate_single_section_note(
                    title_hint=ch_heading,
                    chunks=grp["chunks"],
                    style=style,
                    extra_focus=extra_focus,
                    num_predict=3400,
                )
                sections_out.append(sec_md)
            return "\n\n---\n\n".join(sections_out).strip()

        eff_title = chapter_groups[0]["chapter_title"] if (chapter_groups and len(chapter_groups) == 1) else title_hint
        eff_chunks = chapter_groups[0]["chunks"] if (chapter_groups and len(chapter_groups) == 1) else chunks
        return _generate_single_section_note(eff_title, eff_chunks, style=style, extra_focus=extra_focus, num_predict=3072)
    except Exception as exc:
        log_error(
            source="app.generation.study_notes.generate_study_notes",
            title="Ders Notu Üretim Hatası",
            error=exc,
            context={"title_hint": title_hint, "chunks": len(chunks)},
        )
        raise


def stream_study_notes(
    title_hint: str,
    chunks: list[dict[str, Any]],
    style: str = "comprehensive",
    extra_focus: Optional[str] = None,
    chapter_groups: Optional[list[dict[str, Any]]] = None,
) -> Iterator[str]:
    if not chunks and not chapter_groups:
        yield "Seçilen kapsam veya konuyla eşleşen hiçbir doküman parçası bulunamadı. Lütfen önce ders dokümanınızı yükleyin veya sayfa aralığını kontrol edin."
        return

    if chapter_groups and len(chapter_groups) >= 2:
        for idx, grp in enumerate(chapter_groups):
            if idx > 0:
                yield "\n\n---\n\n"
            ch_heading = f"{grp['chapter_title']} (Sayfa {grp['start_page']}–{grp['end_page']})"
            messages = build_study_note_messages(ch_heading, grp["chunks"], style=style, extra_focus=extra_focus)
            stream = ollama.chat(
                model=settings.OLLAMA_MODEL,
                messages=messages,
                stream=True,
                options={
                    "temperature": 0.12,
                    "repeat_penalty": 1.10,
                    "num_predict": 3400,
                    "num_ctx": settings.OLLAMA_NUM_CTX,
                },
            )
            for part in stream:
                tok = part.get("message", {}).get("content", "")
                if tok:
                    cleaned = _CJK_RE.sub("", tok)
                    if cleaned:
                        yield cleaned
        return

    eff_title = chapter_groups[0]["chapter_title"] if (chapter_groups and len(chapter_groups) == 1) else title_hint
    eff_chunks = chapter_groups[0]["chunks"] if (chapter_groups and len(chapter_groups) == 1) else chunks
    messages = build_study_note_messages(eff_title, eff_chunks, style=style, extra_focus=extra_focus)
    stream = ollama.chat(
        model=settings.OLLAMA_MODEL,
        messages=messages,
        stream=True,
        options={
            "temperature": 0.15,
            "repeat_penalty": 1.08,
            "num_predict": 3072,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    )
    for part in stream:
        tok = part.get("message", {}).get("content", "")
        if tok:
            cleaned = _CJK_RE.sub("", tok)
            if cleaned:
                yield cleaned
