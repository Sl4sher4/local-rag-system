import os
import re
from pathlib import Path
from typing import Optional

import pymupdf

from app.core.config import settings
from app.ingestion.loader import _get_ocr_engine

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PREFIX_RE = re.compile(r"^\[Bölüm:[^\]]+\]\s*", flags=re.MULTILINE)
_MD_CLEAN_RE = re.compile(r"[#*_`|]+")


def get_docs_dir() -> Path:
    configured = Path(settings.DOCS_DIR)
    target = configured if configured.is_absolute() else (_PROJECT_ROOT / configured)
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def resolve_stored_pdf(source_name: str) -> Optional[Path]:
    """Kaydedilmiş PDF dosyasını stored_docs/ veya proje kök dizininde güvenli şekilde bulur."""
    safe_name = os.path.basename(source_name or "").strip()
    if not safe_name:
        return None
    primary = get_docs_dir() / safe_name
    if primary.is_file():
        return primary
    fallback_root = _PROJECT_ROOT / safe_name
    if fallback_root.is_file():
        return fallback_root
    return None


def parse_page_numbers(page_label: int | str, max_pages: int) -> list[int]:
    """'126-129' veya 36 gibi sayfa etiketlerinden geçerli 1-tabanlı sayfa numaralarını çıkarır."""
    raw = str(page_label).strip()
    nums = [int(n) for n in re.findall(r"\d+", raw)]
    if not nums:
        return [1]
    if len(nums) >= 2 and nums[1] >= nums[0]:
        span = list(range(nums[0], min(nums[1], nums[0] + 5) + 1))
    else:
        span = [nums[0]]
    valid = [p for p in span if 1 <= p <= max_pages]
    return valid if valid else [min(max(1, nums[0]), max_pages)]


def _extract_search_phrases(chunk_text: str) -> list[str]:
    """Chunk metninden PDF üzerinde aranacak temiz ve ayırt edici cümle parçaları üretir."""
    cleaned = _PREFIX_RE.sub("", chunk_text or "")
    cleaned = _MD_CLEAN_RE.sub(" ", cleaned)
    phrases: list[str] = []

    for line in cleaned.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" -•·:;,.")
        if len(line) < 14:
            continue
        words = line.split()
        if len(words) <= 9:
            phrases.append(line)
        else:
            # Satır sonu tirelemelerine takılmamak için 6'şar kelimelik pencereler üret
            for idx in range(0, len(words) - 4, 5):
                seg = " ".join(words[idx : idx + 6])
                if len(seg) >= 18:
                    phrases.append(seg)
    return phrases[:28]


def _find_text_layer_rects(page: pymupdf.Page, chunk_text: str) -> list[pymupdf.Rect]:
    """Seçilebilir metin katmanı olan sayfalarda eşleşen dikdörtgen kutuları bulur."""
    phrases = _extract_search_phrases(chunk_text)
    rects: list[pymupdf.Rect] = []
    for phrase in phrases:
        found = page.search_for(phrase)
        if found:
            rects.extend(found)
        elif len(phrase.split()) >= 5:
            # Satır kırılması ihtimaline karşı ilk ve son 3 kelimeyi ayrı dene
            words = phrase.split()
            for sub in (" ".join(words[:3]), " ".join(words[-3:])):
                if len(sub) >= 14:
                    rects.extend(page.search_for(sub))
    return rects


_OCR_STOPWORDS = {
    "that", "with", "from", "this", "have", "will", "more", "than", "been", "they",
    "their", "into", "over", "also", "when", "what", "were", "only", "some", "such",
    "other", "which", "about", "after", "before", "between", "through", "where",
    "olan", "için", "gibi", "daha", "olarak", "ancak", "veya", "kadar", "sonra",
}


def _find_ocr_image_rects(page: pymupdf.Page, chunk_text: str, dpi: int = 150) -> list[pymupdf.Rect]:
    """Metin katmanı olmayan taranmış sayfalarda RapidOCR kutularıyla eşleşen alanları bulur."""
    engine = _get_ocr_engine()
    if engine is None:
        return []

    clean_chunk = _MD_CLEAN_RE.sub(" ", _PREFIX_RE.sub("", chunk_text or "")).lower()
    target_tokens = {
        w for w in re.findall(r"[a-zA-Z0-9ğüşöçıİĞÜŞÖÇ]{4,}", clean_chunk)
        if w not in _OCR_STOPWORDS
    }
    if not target_tokens:
        return []

    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
    ocr_res, _ = engine(pix.tobytes("png"))
    if not ocr_res:
        return []

    scale_x = page.rect.width / max(1, pix.width)
    scale_y = page.rect.height / max(1, pix.height)
    matched_rects: list[pymupdf.Rect] = []

    for entry in ocr_res:
        if not entry or len(entry) < 3:
            continue
        box, line_txt, score = entry[0], str(entry[1]).lower(), float(entry[2])
        if score < 0.45:
            continue
        line_tokens = set(re.findall(r"[a-zA-Z0-9ğüşöçıİĞÜŞÖÇ]{4,}", line_txt))
        if not line_tokens:
            continue
        overlap = len(line_tokens & target_tokens)
        if overlap >= 2 or (len(line_tokens) == 1 and overlap == 1 and len(next(iter(line_tokens))) >= 6):
            xs = [pt[0] * scale_x for pt in box]
            ys = [pt[1] * scale_y for pt in box]
            matched_rects.append(pymupdf.Rect(min(xs) - 2, min(ys) - 1, max(xs) + 2, max(ys) + 1))

    return matched_rects


def render_highlighted_page(
    source_name: str,
    page_label: int | str,
    highlight_text: Optional[str] = None,
    dpi: int = 150,
) -> tuple[bytes, int, int]:
    """
    Belirtilen PDF sayfasını PNG görüntüsüne çevirir ve highlight_text içindeki cümleleri
    hem normal metinli hem de taranmış (image-only) sayfalarda sarı fosforlu kalemle vurgular.
    Dönüş: (png_bytes, resolved_page_number, highlighted_box_count)
    """
    pdf_path = resolve_stored_pdf(source_name)
    if pdf_path is None:
        raise FileNotFoundError(
            f"'{source_name}' dosyasının orijinal kopyası stored_docs/ içinde bulunamadı. "
            "Görsel önizleme için bu dosyayı 1. Sekmeden bir kez yeniden yüklemeniz yeterlidir."
        )

    ext = pdf_path.suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        # Doğrudan yüklenmiş resim / el yazısı defter fotoğrafını PDF sayfasına sarıp (varsa kutu vurgusuyla) PNG döndür
        raw_img = pdf_path.read_bytes()
        img_pix = pymupdf.Pixmap(raw_img)
        doc = pymupdf.open()
        try:
            pg = doc.new_page(width=img_pix.width, height=img_pix.height)
            pg.insert_image(pymupdf.Rect(0, 0, img_pix.width, img_pix.height), stream=raw_img)
            rects = _find_ocr_image_rects(pg, highlight_text, dpi=72) if (highlight_text and highlight_text.strip()) else []
            if rects:
                shape = pg.new_shape()
                for r in rects:
                    shape.draw_rect(pymupdf.Rect(r.x0 - 2, r.y0 - 1, r.x1 + 2, r.y1 + 1))
                shape.finish(color=(0.92, 0.72, 0.0), fill=(1.0, 0.94, 0.15), width=0.8, fill_opacity=0.34)
                shape.commit(overlay=True)
            out_pix = pg.get_pixmap(dpi=72, colorspace=pymupdf.csRGB)
            return out_pix.tobytes("png"), 1, len(rects)
        finally:
            doc.close()

    doc = pymupdf.open(str(pdf_path))
    try:
        candidate_pages = parse_page_numbers(page_label, len(doc))
        chosen_page_num = candidate_pages[0]
        chosen_rects: list[pymupdf.Rect] = []

        if highlight_text and highlight_text.strip():
            # Sayfa aralığı varsa (ör. 126-129), en çok eşleşme bulunan sayfayı otomatik seç
            best_score = -1
            for p_num in candidate_pages:
                pg = doc[p_num - 1]
                has_selectable = len((pg.get_text("text") or "").strip()) >= 40
                rects = (
                    _find_text_layer_rects(pg, highlight_text)
                    if has_selectable
                    else _find_ocr_image_rects(pg, highlight_text, dpi=130)
                )
                if len(rects) > best_score:
                    best_score = len(rects)
                    chosen_page_num = p_num
                    chosen_rects = rects

        target_page = doc[chosen_page_num - 1]
        if chosen_rects:
            shape = target_page.new_shape()
            for r in chosen_rects:
                padded = pymupdf.Rect(r.x0 - 1.5, r.y0 - 1.0, r.x1 + 1.5, r.y1 + 1.0)
                shape.draw_rect(padded)
            # Yarı saydam sarı fosforlu vurgu (altındaki siyah yazı %100 net okunur)
            shape.finish(
                color=(0.92, 0.72, 0.0),
                fill=(1.0, 0.94, 0.15),
                width=0.6,
                fill_opacity=0.36,
            )
            shape.commit()

        pix = target_page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
        return pix.tobytes("png"), chosen_page_num, len(chosen_rects)
    finally:
        doc.close()
