import statistics
import threading
from typing import Optional

import pymupdf
import pymupdf4llm
import pymupdf4llm.helpers.pymupdf_rag as pymupdf_rag

from app.core.config import settings
from app.core.error_logger import log_error

_OCR_LOCK = threading.Lock()
_OCR_ENGINE = None
_OCR_IMPORT_FAILED = False


def _get_ocr_engine():
    """RapidOCR (ONNX) motorunu yalnızca ihtiyaç duyulduğunda bir kez belleğe yükler."""
    global _OCR_ENGINE, _OCR_IMPORT_FAILED
    if _OCR_IMPORT_FAILED:
        return None
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None and not _OCR_IMPORT_FAILED:
                try:
                    from rapidocr_onnxruntime import RapidOCR

                    _OCR_ENGINE = RapidOCR()
                    print("[OCR] Lokal RapidOCR (ONNX) motoru hazır.", flush=True)
                except Exception as exc:
                    _OCR_IMPORT_FAILED = True
                    log_error(
                        source="PDF Loader (RapidOCR)",
                        title="Lokal OCR Motoru Başlatılamadı",
                        error=exc,
                        resolution="rapidocr-onnxruntime paketi kontrol edilmeli.",
                    )
                    return None
    return _OCR_ENGINE


def _format_ocr_boxes(ocr_result: list) -> str:
    """
    RapidOCR kutularını satır hizası, sütun boşlukları, paragraf aralıkları ve
    font yüksekliğine dayalı otomatik Markdown başlıklarıyla (###) metne dönüştürür.
    """
    items = []
    for entry in ocr_result:
        if not entry or len(entry) < 3:
            continue
        box, text, score = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text or score < 0.45:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x_min, x_max = min(xs), max(xs)
        y_top, y_bot = min(ys), max(ys)
        h = max(8.0, y_bot - y_top)
        y_mid = (y_top + y_bot) / 2.0
        items.append((y_mid, y_top, y_bot, x_min, x_max, h, text))

    if not items:
        return ""

    items.sort(key=lambda it: it[0])
    median_h = statistics.median(it[5] for it in items)

    # Aynı yatay hizadaki kutuları tek satırda grupla
    lines: list[list[tuple]] = []
    for it in items:
        if not lines:
            lines.append([it])
            continue
        prev_line = lines[-1]
        line_y_mid = sum(x[0] for x in prev_line) / len(prev_line)
        line_h = sum(x[5] for x in prev_line) / len(prev_line)
        if abs(it[0] - line_y_mid) <= line_h * 0.55:
            prev_line.append(it)
        else:
            lines.append([it])

    output_chunks: list[str] = []
    prev_y_bot: Optional[float] = None
    prev_h: float = median_h

    for line in lines:
        line.sort(key=lambda it: it[3])  # Soldan sağa sırala
        parts = [line[0][6]]
        for idx in range(1, len(line)):
            gap = line[idx][3] - line[idx - 1][4]
            sep = " | " if gap > line[idx - 1][5] * 2.0 else " "
            parts.append(sep + line[idx][6])

        line_text = "".join(parts).strip()
        avg_h = sum(x[5] for x in line) / len(line)
        y_top = min(x[1] for x in line)
        y_bot = max(x[2] for x in line)

        # Gövde metninden belirgin şekilde büyük tek satırlık başlıkları ### olarak işaretle
        is_heading = (
            len(items) >= 4
            and len(line) <= 2
            and 3 <= len(line_text) <= 85
            and not line_text.endswith((".", ",", ";", ":"))
            and avg_h >= median_h * 1.38
        )
        if is_heading and not line_text.startswith("#"):
            line_text = f"### {line_text}"

        if prev_y_bot is not None:
            v_gap = y_top - prev_y_bot
            if is_heading or v_gap > prev_h * 0.85:
                output_chunks.append("\n\n" + line_text)
            else:
                output_chunks.append("\n" + line_text)
        else:
            output_chunks.append(line_text)

        prev_y_bot = y_bot
        prev_h = avg_h

    return "".join(output_chunks).strip()


def ocr_pdf_page(page: pymupdf.Page, dpi: Optional[int] = None, use_vision_llm: bool = False) -> str:
    """
    Tek bir PDF sayfasını bellekte PNG'ye çevirir.
    use_vision_llm=True ise önce Vision LLM (qwen3-vl:4b) ile okunabilir yazı kontrolü ve el yazısı/tablo
    çıkarımı yapar; Vision LLM ulaşılamazsa yedek olarak RapidOCR kullanır.
    """
    render_dpi = dpi or settings.OCR_DPI
    pix = page.get_pixmap(dpi=render_dpi, colorspace=pymupdf.csRGB)
    img_bytes = pix.tobytes("png")

    if use_vision_llm:
        try:
            from app.ingestion.vision_llm import analyze_image_with_vision_llm

            v_res = analyze_image_with_vision_llm(img_bytes, source_hint=f"PDF Sayfa {page.number + 1}")
            if v_res.get("has_readable_text") and (v_res.get("extracted_markdown") or "").strip():
                return v_res["extracted_markdown"].strip()
            if v_res.get("has_readable_text") is False:
                return ""
        except Exception as exc:
            log_error(
                source="PDF Loader (Vision LLM Fallback)",
                title=f"Sayfa {page.number + 1} Vision LLM Okuma Uyarısı (RapidOCR Yedeğine Geçildi)",
                error=exc,
            )

    engine = _get_ocr_engine()
    if engine is None:
        return ""
    ocr_result, _ = engine(img_bytes)
    if not ocr_result:
        return ""
    return _format_ocr_boxes(ocr_result)


def load_pdf(file_path: str, enable_ocr: Optional[bool] = None, use_vision_llm: bool = False) -> list[dict]:
    """
    PDF sayfalarını tablo ve başlık yapısını koruyarak Markdown formatında çıkarır.
    1. Metin katmanlı sayfalarda pymupdf4llm + eksik metin kurtarma (PyMuPDF fallback) uygular.
    2. Metin katmanı olmayan taranmış/resim (image-only) sayfalarda otomatik Lokal RapidOCR çalıştırır.
    """
    use_ocr = settings.ENABLE_OCR if enable_ocr is None else enable_ocr
    doc = pymupdf.open(file_path)
    try:
        total_pages = len(doc)
        # pymupdf4llm OCR katmanını doc içine yerinde (in-place) yazabildiği için orijinal metni başta ölç
        orig_raw_texts = [(doc[i].get_text("text") or "").strip() for i in range(total_pages)]
        orig_has_images = [bool(doc[i].get_images()) for i in range(total_pages)]

        # Çok büyük (ör. 300+ sayfalık) basılı kitaplarda her sayfaya LLM çağrısı saatler sürmesin diye
        # Vision LLM'i makul sayfa sayısına sahip taranmış/el yazısı PDF'lerde etkinleştir
        scanned_candidates = sum(
            1 for i in range(total_pages) if len(orig_raw_texts[i]) < 40 and orig_has_images[i]
        )
        effective_vision_pdf = use_vision_llm and (scanned_candidates <= 25)
        use_pymupdf_builtin_ocr = use_ocr and not effective_vision_pdf

        md_by_page: dict[int, str] = {}
        try:
            md_pages = pymupdf4llm.to_markdown(
                doc,
                page_chunks=True,
                use_ocr=use_pymupdf_builtin_ocr,
                dpi=settings.OCR_DPI,
            )
            for idx, item in enumerate(md_pages):
                meta = item.get("metadata", {})
                p_zero = meta.get("page")
                if p_zero is None:
                    p_num = meta.get("page_number")
                    p_zero = (int(p_num) - 1) if p_num else idx
                md_by_page[int(p_zero)] = (item.get("text") or "").strip()
        except Exception as exc:
            log_error(
                source="PDF Loader (pymupdf4llm)",
                title="Markdown Çıkarım Hatası",
                error=exc,
                context={"file_path": file_path},
                resolution="PyMuPDF ham metin kurtarma moduna otomatik geçildi.",
            )
            md_by_page = {}

        pages: list[dict] = []
        recovered_count = 0
        ocr_success_count = 0
        skipped_image_pages: list[int] = []

        for page_idx in range(total_pages):
            page_obj = doc[page_idx]
            raw_text = orig_raw_texts[page_idx]
            md_text = md_by_page.get(page_idx, "")
            has_images = orig_has_images[page_idx]

            # Durum A: Taranmış / Metin Katmansız Resim Sayfası (veya sadece sayfa no/filigran içeren görsel sayfa)
            if len(raw_text) < 40 and len(md_text) < 40 and has_images:
                if use_ocr or effective_vision_pdf:
                    try:
                        ocr_text = ocr_pdf_page(page_obj, use_vision_llm=effective_vision_pdf)
                    except Exception as exc:
                        log_error(
                            source="PDF Loader (RapidOCR)",
                            title=f"Sayfa {page_idx + 1} OCR İşleme Hatası",
                            error=exc,
                            context={"file_path": file_path, "page": page_idx + 1},
                        )
                        ocr_text = ""

                    if ocr_text:
                        ocr_success_count += 1
                        if ocr_success_count == 1 or ocr_success_count % 25 == 0:
                            print(
                                f"[OCR] Taranmış sayfa metne çevrildi: Sayfa {page_idx + 1}/{total_pages} "
                                f"(Toplam OCR: {ocr_success_count})",
                                flush=True,
                            )
                        pages.append({
                            "page": page_idx + 1,
                            "text": ocr_text,
                            "ocr": True,
                        })
                        continue

                if not raw_text and not md_text:
                    skipped_image_pages.append(page_idx + 1)
                    continue

            # Durum B: Seçilebilir metin var ancak pymupdf4llm layout katmanı metnin %35'inden fazlasını düşürdüyse kurtar
            if len(raw_text) > 60 and len(md_text) < len(raw_text) * 0.65:
                try:
                    rag_md = pymupdf_rag.to_markdown(
                        doc,
                        pages=[page_idx],
                        ignore_images=True,
                        ignore_graphics=True,
                        force_text=True,
                    ).strip()
                except Exception:
                    rag_md = ""

                md_text = rag_md if len(rag_md) >= len(raw_text) * 0.65 else raw_text
                recovered_count += 1

            chosen = md_text if md_text else raw_text
            if chosen:
                is_scanned_ocr = use_ocr and len(raw_text) < 40 and has_images
                if is_scanned_ocr:
                    ocr_success_count += 1
                pages.append({
                    "page": page_idx + 1,
                    "text": chosen,
                    "ocr": is_scanned_ocr,
                })

        if recovered_count > 0:
            print(
                f"[Loader] {recovered_count} sayfada layout kaynaklı eksik metin kurtarıldı.",
                flush=True,
            )

        if ocr_success_count > 0:
            print(
                f"[OCR Tamamlandı] Toplam {ocr_success_count} taranmış görsel sayfa başarıyla metne çevrildi.",
                flush=True,
            )

        if skipped_image_pages:
            sample_pages = ", ".join(str(p) for p in skipped_image_pages[:15])
            more = "..." if len(skipped_image_pages) > 15 else ""
            warn_msg = (
                f"Toplam {total_pages} sayfanın {len(skipped_image_pages)} tanesi metin katmanı olmayan "
                f"görsel sayfa olarak atlandı (OCR kapalı veya metin bulunamadı — Örnek: {sample_pages}{more})."
            )
            print(f"[Loader Uyarı] {warn_msg}", flush=True)

        return pages
    finally:
        doc.close()
