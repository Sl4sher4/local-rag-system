import json
import re
from pathlib import Path
from typing import Any, Optional

import ollama
import pymupdf

from app.core.config import settings
from app.core.error_logger import log_error
from app.core.vram_manager import prepare_vram_for_vision, release_vision_vram_for_text_llm

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)

DEFAULT_FALLBACK_VISION_INSTRUCTION = (
    "Görselin içinde okunabilir yazı, el yazısı veya tablo olup olmadığını kontrol et (has_readable_text). "
    "Okunabilir yazı yoksa ilk satıra 'OKUNABILIR_YAZI: HAYIR', ikinci satıra 'OZET: ...' yaz ve metin uydurma. "
    "Okunabilir yazı varsa 'OKUNABILIR_YAZI: EVET', 'TUR: handwriting|printed_text|table_or_diagram', 'OZET: ...' "
    "yazıp '---' çizgisinin altına görseldeki tüm Türkçe/İngilizce yazıları ve tabloları eksiksiz Markdown olarak çıkar."
)


def get_vision_instruction_path() -> Path:
    """vision_instruction.txt dosyasının tam yolunu çözümler."""
    configured = Path(settings.VISION_INSTRUCTION_FILE)
    if configured.is_absolute():
        return configured
    cwd_candidate = Path.cwd() / configured
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    return (_PROJECT_ROOT / configured).resolve()


def load_vision_instruction() -> str:
    """vision_instruction.txt içeriğini diskten anlık olarak okur."""
    path = get_vision_instruction_path()
    try:
        if path.exists():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
    except OSError:
        pass
    return DEFAULT_FALLBACK_VISION_INSTRUCTION


def save_vision_instruction(content: str) -> Path:
    """vision_instruction.txt dosyasını UTF-8 olarak günceller."""
    path = get_vision_instruction_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _prepare_image_bytes_for_rtx4060(image_input: str | bytes | Path, max_dim: int = 1344) -> bytes:
    """
    RTX 4060 (8 GB VRAM) üzerinde Qwen3-VL ViT görsel token sayısını optimumda (~1100 token) tutarken
    el yazısı netliğini %100 korumak için yüksek çözünürlüklü görselleri JPEG baytlarına normalize eder.
    """
    if isinstance(image_input, (str, Path)):
        raw_bytes = Path(image_input).read_bytes()
    else:
        raw_bytes = bytes(image_input)

    try:
        pix = pymupdf.Pixmap(raw_bytes)
        if pix.alpha:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        longest = max(pix.width, pix.height)
        if longest > max_dim:
            scale = max_dim / float(longest)
            doc = pymupdf.open()
            try:
                new_w = max(64, int(round(pix.width * scale)))
                new_h = max(64, int(round(pix.height * scale)))
                page = doc.new_page(width=new_w, height=new_h)
                page.insert_image(pymupdf.Rect(0, 0, new_w, new_h), stream=raw_bytes)
                resized_pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csRGB)
                return resized_pix.tobytes("jpeg", jpg_quality=90)
            finally:
                doc.close()
        return pix.tobytes("jpeg", jpg_quality=90)
    except Exception:
        return raw_bytes


def _parse_vision_response(raw_text: str) -> dict[str, Any]:
    """
    Vision LLM çıktısını (hem OKUNABILIR_YAZI: EVET/HAYIR başlık protokolünü
    hem de JSON formatını) <think> bloklarını temizleyerek güvenle ayrıştırır.
    """
    cleaned = _THINK_TAG_RE.sub("", raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json|markdown|text)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # 1. Başlık protokolü kontrolü (OKUNABILIR_YAZI: EVET / HAYIR)
    m_hdr = re.search(r"OKUNAB[İI]L[İI]R_YAZI\s*:\s*(EVET|HAYIR|TRUE|FALSE)", cleaned, flags=re.IGNORECASE)
    if m_hdr:
        decision = m_hdr.group(1).upper() in ("EVET", "TRUE")
        m_type = re.search(r"^T[ÜU]R\s*:\s*(.+)$", cleaned, flags=re.IGNORECASE | re.MULTILINE)
        m_sum = re.search(r"^[ÖO]ZET\s*:\s*(.+)$", cleaned, flags=re.IGNORECASE | re.MULTILINE)
        c_type = m_type.group(1).strip() if m_type else ("text" if decision else "no_text")
        v_sum = m_sum.group(1).strip() if m_sum else (
            "Görselden okunabilir metin çıkarıldı." if decision else "Görselde okunabilir bir yazı bulunamadı."
        )

        if not decision:
            return {
                "has_readable_text": False,
                "content_type": "no_text",
                "extracted_markdown": "",
                "visual_summary": v_sum,
            }

        # '---' ayırıcısından sonrasını veya başlık satırlarından sonrasını al
        if "\n---" in cleaned:
            body = cleaned.split("\n---", 1)[1].lstrip("-\r\n ").strip()
        else:
            body_lines = [
                ln
                for ln in cleaned.splitlines()
                if not re.match(r"^\s*(?:OKUNAB[İI]L[İI]R_YAZI|T[ÜU]R|[ÖO]ZET)\s*:", ln, flags=re.IGNORECASE)
            ]
            body = "\n".join(body_lines).strip()

        if not body:
            return {
                "has_readable_text": False,
                "content_type": "no_text",
                "extracted_markdown": "",
                "visual_summary": v_sum,
            }
        return {
            "has_readable_text": True,
            "content_type": c_type,
            "extracted_markdown": body,
            "visual_summary": v_sum,
        }

    # 2. JSON formatı yedek kontrolü (birim testler ve özel JSON şablonları için)
    if cleaned.startswith("{"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                extracted = str(obj.get("extracted_markdown") or "").strip()
                has_text = bool(obj.get("has_readable_text", bool(extracted))) and bool(extracted)
                return {
                    "has_readable_text": has_text,
                    "content_type": str(obj.get("content_type") or ("text" if has_text else "no_text")).strip(),
                    "extracted_markdown": extracted if has_text else "",
                    "visual_summary": str(
                        obj.get("visual_summary")
                        or ("Görselden metin çıkarıldı." if has_text else "Görselde okunabilir bir yazı bulunamadı.")
                    ).strip(),
                }
        except json.JSONDecodeError:
            pass

    # 3. Doğal düz metin çıktısı yedek kontrolü
    no_text_markers = (
        "okunabilir yazı yok",
        "okunabilir bir yazı bulunmamaktadır",
        "okunabilir metin yok",
        "no readable text",
        "yazı içermeyen",
    )
    lower_c = cleaned.lower()
    if not cleaned or (len(cleaned) < 180 and any(mk in lower_c for mk in no_text_markers)):
        return {
            "has_readable_text": False,
            "content_type": "no_text",
            "extracted_markdown": "",
            "visual_summary": cleaned or "Görselde okunabilir bir yazı bulunamadı.",
        }

    return {
        "has_readable_text": True,
        "content_type": "text",
        "extracted_markdown": cleaned,
        "visual_summary": "Görselden okunabilir metin çıkarıldı.",
    }


def analyze_image_with_vision_llm(
    image_input: str | bytes | Path,
    source_hint: str = "",
    release_after: bool = False,
) -> dict[str, Any]:
    """
    Görseli RTX 4060 uyumlu Vision LLM (qwen3-vl:4b) ve vision_instruction.txt ile analiz eder.
    Not: Ollama llamacpp multimodal koşucusunda `format='json'` GBNF dilbilgisi kısıtı uzun el yazısı
    sayfalarında kilitlenmeye/boş çıktıya yol açabildiği için düz başlık protokolüyle çalıştırılır.
    """
    vision_model = (settings.VISION_MODEL or "qwen3-vl:4b-instruct").strip()
    vision_instruction = load_vision_instruction()
    img_bytes = _prepare_image_bytes_for_rtx4060(image_input)
    swap_info = prepare_vram_for_vision(unload_text_llm=True)

    hint_line = f"Dosya Adı: {source_hint}\n" if source_hint else ""
    user_prompt = (
        f"{hint_line}"
        "Görseli incele: İçinde okunabilir yazı, el yazısı not veya tablo yoksa `OKUNABILIR_YAZI: HAYIR` ve `OZET:` yazıp dur. "
        "Okunabilir yazı varsa `OKUNABILIR_YAZI: EVET`, `TUR:` ve `OZET:` satırlarından sonra `---` koyup "
        "görseldeki tüm İngilizce ve Türkçe yazıları, başlıkları ve parantez içi notları satır satır eksiksiz çıkar."
    )

    try:
        call_kwargs: dict[str, Any] = {
            "model": vision_model,
            "messages": [
                {"role": "system", "content": vision_instruction},
                {"role": "user", "content": user_prompt, "images": [img_bytes]},
            ],
            "options": {
                "temperature": 0.0,
                "repeat_penalty": 1.05,
                "num_predict": 2048,
                "num_ctx": 8192,
            },
        }
        try:
            res = ollama.chat(**call_kwargs, think=False)
        except TypeError:
            res = ollama.chat(**call_kwargs)

        raw_out = res.get("message", {}).get("content", "")
        parsed = _parse_vision_response(raw_out)
        parsed["model"] = vision_model
        parsed["vram_swapped"] = bool(swap_info.get("swapped"))
        if release_after:
            release_vision_vram_for_text_llm()
        return parsed
    except Exception as exc:
        log_error(
            source="app.ingestion.vision_llm.analyze_image_with_vision_llm",
            title="Vision LLM Görsel Okuma Hatası",
            error=exc,
            context={"source_hint": source_hint, "vision_model": vision_model},
            resolution=f"Ollama üzerinde '{vision_model}' modelinin kurulu ve çalışır olduğu kontrol edilmeli.",
        )
        raise
