import ipaddress
import os
import re
import socket
import zipfile
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag
from lxml import etree

from app.ingestion.loader import load_pdf
from app.ingestion.vision_llm import analyze_image_with_vision_llm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".md", ".txt", *IMAGE_EXTENSIONS}

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _read_text_with_fallback(file_path: str) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            return Path(file_path).read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return Path(file_path).read_bytes().decode("utf-8", errors="replace")


def _rows_to_markdown_table(rows: list[list[str]]) -> str:
    cleaned_rows = [
        [re.sub(r"\s+", " ", str(cell or "")).replace("|", "\\|").strip() for cell in r]
        for r in rows
    ]
    cleaned_rows = [r for r in cleaned_rows if any(r)]
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep] + body)


def _paginate_markdown_blocks(blocks: list[str], target_chars: int = 2600) -> list[dict]:
    pages: list[dict] = []
    buf: list[str] = []
    buf_len = 0
    page_no = 1

    for blk in blocks:
        blk = blk.strip()
        if not blk:
            continue
        if buf and (buf_len + len(blk)) > target_chars:
            pages.append({"page": page_no, "text": "\n\n".join(buf), "ocr": False})
            page_no += 1
            buf = [blk]
            buf_len = len(blk)
        else:
            buf.append(blk)
            buf_len += len(blk)

    if buf:
        pages.append({"page": page_no, "text": "\n\n".join(buf), "ocr": False})
    return pages


def load_docx(file_path: str) -> list[dict]:
    """Word (.docx) belgelerini başlık düzeyleri, sayfa sonları ve Markdown tablolarıyla okur."""
    pages: list[dict] = []
    current_blocks: list[str] = []
    current_len = 0
    page_no = 1

    def flush_page():
        nonlocal current_blocks, current_len, page_no
        text = "\n\n".join(b for b in current_blocks if b.strip()).strip()
        if text:
            pages.append({"page": page_no, "text": text, "ocr": False})
            page_no += 1
        current_blocks = []
        current_len = 0

    with zipfile.ZipFile(file_path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return []
        root = etree.fromstring(zf.read("word/document.xml"))

    body = root.find(f"{{{_W_NS}}}body")
    if body is None:
        return []

    for elem in body:
        tag = etree.QName(elem).localname
        if tag == "p":
            # Sayfa kırılımı kontrolü
            has_page_break = bool(
                elem.xpath(
                    ".//w:br[@w:type='page'] | .//w:lastRenderedPageBreak",
                    namespaces={"w": _W_NS},
                )
            )
            if has_page_break and current_blocks:
                flush_page()

            texts = elem.xpath(".//w:t/text()", namespaces={"w": _W_NS})
            para_text = "".join(texts).strip()
            if not para_text:
                continue

            style_vals = elem.xpath(".//w:pStyle/@w:val", namespaces={"w": _W_NS})
            style_name = (style_vals[0] if style_vals else "").lower()
            prefix = ""
            for lvl in ("1", "2", "3", "4"):
                if f"heading{lvl}" in style_name or f"heading {lvl}" in style_name or f"baslik{lvl}" in style_name or style_name == f"h{lvl}":
                    prefix = "#" * int(lvl) + " "
                    break
            if not prefix and "title" in style_name:
                prefix = "# "

            block = f"{prefix}{para_text}"
            current_blocks.append(block)
            current_len += len(block)
            if current_len >= 2800:
                flush_page()

        elif tag == "tbl":
            rows_data: list[list[str]] = []
            for tr in elem.findall(f".//{{{_W_NS}}}tr"):
                row_cells: list[str] = []
                for tc in tr.findall(f"./{{{_W_NS}}}tc"):
                    cell_paras = []
                    for p in tc.findall(f".//{{{_W_NS}}}p"):
                        p_txt = "".join(p.xpath(".//w:t/text()", namespaces={"w": _W_NS})).strip()
                        if p_txt:
                            cell_paras.append(p_txt)
                    row_cells.append(" ".join(cell_paras))
                if any(row_cells):
                    rows_data.append(row_cells)
            md_tbl = _rows_to_markdown_table(rows_data)
            if md_tbl:
                current_blocks.append(md_tbl)
                current_len += len(md_tbl)
                if current_len >= 2800:
                    flush_page()

    if current_blocks:
        flush_page()
    return pages


def load_pptx(file_path: str) -> list[dict]:
    """PowerPoint (.pptx) sunumlarında her slaytı kendi sayfa numarasıyla, başlık, tablo ve notlarıyla okur."""
    pages: list[dict] = []
    with zipfile.ZipFile(file_path, "r") as zf:
        slide_files = sorted(
            [n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)],
            key=lambda s: int(re.findall(r"\d+", s)[-1]),
        )

        for idx, slide_path in enumerate(slide_files, start=1):
            slide_num = int(re.findall(r"\d+", slide_path)[-1])
            s_root = etree.fromstring(zf.read(slide_path))

            title_texts: list[str] = []
            body_blocks: list[str] = []

            # Şekilleri (Başlık ve Metin Kutuları) gez
            for sp in s_root.findall(f".//{{{_P_NS}}}sp"):
                ph_types = sp.xpath(".//p:ph/@type", namespaces={"p": _P_NS})
                ph_type = ph_types[0] if ph_types else ""
                paras: list[str] = []
                for a_p in sp.findall(f".//{{{_A_NS}}}p"):
                    runs = a_p.xpath(".//a:t/text()", namespaces={"a": _A_NS})
                    line = "".join(runs).strip()
                    if line:
                        paras.append(line)
                if not paras:
                    continue
                if ph_type in ("title", "ctrTitle"):
                    title_texts.append(" ".join(paras))
                else:
                    body_blocks.append("\n".join(f"- {ln}" if len(paras) > 1 else ln for ln in paras))

            # Slayt içi tablolar
            for tbl in s_root.findall(f".//{{{_A_NS}}}tbl"):
                rows = []
                for tr in tbl.findall(f"./{{{_A_NS}}}tr"):
                    cells = []
                    for tc in tr.findall(f"./{{{_A_NS}}}tc"):
                        c_txt = " ".join(tc.xpath(".//a:t/text()", namespaces={"a": _A_NS})).strip()
                        cells.append(c_txt)
                    if any(cells):
                        rows.append(cells)
                md_tbl = _rows_to_markdown_table(rows)
                if md_tbl:
                    body_blocks.append(md_tbl)

            # Konuşmacı notları (varsa)
            notes_path = f"ppt/notesSlides/notesSlide{slide_num}.xml"
            if notes_path in zf.namelist():
                n_root = etree.fromstring(zf.read(notes_path))
                note_lines = []
                for sp in n_root.findall(f".//{{{_P_NS}}}sp"):
                    ph_types = sp.xpath(".//p:ph/@type", namespaces={"p": _P_NS})
                    if ph_types and ph_types[0] == "sldNum":
                        continue
                    txt = " ".join(sp.xpath(".//a:t/text()", namespaces={"a": _A_NS})).strip()
                    if txt and not txt.isdigit():
                        note_lines.append(txt)
                if note_lines:
                    body_blocks.append("#### Konuşmacı Notları\n" + "\n".join(note_lines))

            slide_parts = []
            if title_texts:
                slide_parts.append(f"### {' — '.join(title_texts)}")
            else:
                slide_parts.append(f"### Slayt {idx}")
            slide_parts.extend(body_blocks)

            full_slide = "\n\n".join(p for p in slide_parts if p.strip()).strip()
            if full_slide and len(body_blocks) + len(title_texts) > 0:
                pages.append({"page": idx, "text": full_slide, "ocr": False})

    return pages


def _dataframe_to_pages(df: pd.DataFrame, sheet_title: str, start_page: int, rows_per_page: int = 35) -> list[dict]:
    df = df.dropna(how="all").dropna(axis=1, how="all").fillna("")
    if df.empty:
        return []
    headers = [str(col).strip() for col in df.columns]
    all_rows = [[str(val).strip() for val in row] for row in df.to_numpy().tolist()]

    pages: list[dict] = []
    pg = start_page
    for start in range(0, len(all_rows), rows_per_page):
        batch = all_rows[start : start + rows_per_page]
        md_tbl = _rows_to_markdown_table([headers] + batch)
        if md_tbl:
            text = f"### {sheet_title} (Satır {start + 1}-{start + len(batch)})\n\n{md_tbl}"
            pages.append({"page": pg, "text": text, "ocr": False})
            pg += 1
    return pages


def load_tabular(file_path: str) -> list[dict]:
    """Excel (.xlsx) ve CSV (.csv) veri dosyalarını sütun başlıklı Markdown tablolarına dönüştürür."""
    ext = Path(file_path).suffix.lower()
    pages: list[dict] = []
    next_pg = 1

    if ext == ".xlsx":
        sheets = pd.read_excel(file_path, sheet_name=None, dtype=str)
        for sheet_name, df in sheets.items():
            sheet_pages = _dataframe_to_pages(df, f"Tablo: {sheet_name}", start_page=next_pg)
            pages.extend(sheet_pages)
            next_pg += max(1, len(sheet_pages))
    else:
        raw_csv = _read_text_with_fallback(file_path)
        from io import StringIO

        df = pd.read_csv(StringIO(raw_csv), sep=None, engine="python", dtype=str)
        pages.extend(_dataframe_to_pages(df, f"Veri Tablosu: {Path(file_path).name}", start_page=1))

    return pages


def load_text_or_markdown(file_path: str) -> list[dict]:
    """Markdown (.md) ve düz metin (.txt) dosyalarını paragraf/başlık bütünlüğüyle sayfalar."""
    raw = _read_text_with_fallback(file_path).strip()
    if not raw:
        return []
    blocks = re.split(r"\n{2,}", raw)
    return _paginate_markdown_blocks(blocks, target_chars=2600)


def load_image(file_path: str, source_hint: str = "") -> list[dict]:
    """
    Görsel dosyalarını (.jpg, .jpeg, .png, .webp) Vision LLM (qwen3-vl:4b) ve vision_instruction.txt ile okur.
    Önce içinde okunabilir yazı olup olmadığını kontrol eder; varsa Markdown metni olarak döndürür,
    okunabilir yazı yoksa kullanıcıya açık bilgi mesajıyla ValueError fırlatır.
    """
    hint = source_hint or Path(file_path).name
    vision_res = analyze_image_with_vision_llm(file_path, source_hint=hint)
    extracted = (vision_res.get("extracted_markdown") or "").strip()
    if not vision_res.get("has_readable_text") or not extracted:
        summary = vision_res.get("visual_summary") or "Görselde okunabilir bir yazı tespit edilemedi."
        raise ValueError(
            f"Görsel incelendi ({vision_res.get('model', 'Vision LLM')}): İçinde okunabilir bir yazı, el yazısı not veya tablo bulunamadı. ({summary})"
        )
    return [
        {
            "page": 1,
            "text": extracted,
            "ocr": True,
            "vision_llm": True,
            "content_type": vision_res.get("content_type", "text"),
            "visual_summary": vision_res.get("visual_summary", ""),
        }
    ]


def load_any_document(
    file_path: str,
    enable_ocr: Optional[bool] = None,
    use_vision_llm: bool = False,
    source_hint: str = "",
) -> list[dict]:
    """Dosya uzantısına göre uygun okuyucuyu seçip standart [{page, text, ocr}] listesi döndürür."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path, enable_ocr=enable_ocr, use_vision_llm=use_vision_llm)
    if ext in IMAGE_EXTENSIONS:
        return load_image(file_path, source_hint=source_hint)
    if ext == ".docx":
        return load_docx(file_path)
    if ext == ".pptx":
        return load_pptx(file_path)
    if ext in (".xlsx", ".csv"):
        return load_tabular(file_path)
    if ext in (".md", ".txt"):
        return load_text_or_markdown(file_path)
    raise ValueError(f"Desteklenmeyen dosya uzantısı: {ext}")


def _validate_public_url(url: str) -> str:
    """SSRF saldırılarını önlemek için yalnızca genel (public) HTTP/HTTPS adreslerine izin verir."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Yalnızca geçerli 'http://' veya 'https://' web adresleri desteklenir.")

    host = parsed.hostname.lower()
    if host in ("localhost", "0.0.0.0") or host.endswith(".local"):
        raise ValueError("Güvenlik nedeniyle yerel ağ (localhost) adreslerine erişim engellenmiştir.")

    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip_obj = ipaddress.ip_address(info[4][0])
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
            ):
                raise ValueError("Güvenlik nedeniyle özel/iç ağ IP adreslerine erişim engellenmiştir.")
    except socket.gaierror as exc:
        raise ValueError(f"Web adresi çözümlenemedi ({host}): {exc}") from exc

    return url.strip()


def html_to_structured_pages(html_text: str, page_title_fallback: str = "Web Sayfası") -> tuple[str, list[dict]]:
    """HTML içeriğini menü/reklam gürültüsünden arındırıp başlık ve tablolarıyla Markdown sayfalarına böler."""
    soup = BeautifulSoup(html_text, "lxml")

    title = (soup.title.string.strip() if soup.title and soup.title.string else page_title_fallback)
    for noisy in soup(["script", "style", "noscript", "nav", "footer", "aside", "form", "svg", "iframe"]):
        noisy.decompose()

    main_container = soup.find("article") or soup.find("main") or soup.body or soup
    blocks: list[str] = [f"# {title}"]

    for elem in main_container.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "table"]):
        if not isinstance(elem, Tag):
            continue
        # Tablo içindeki p/li etiketlerini ayrıca tekrar ekleme
        if elem.name != "table" and elem.find_parent("table") is not None:
            continue

        if elem.name in ("h1", "h2", "h3", "h4"):
            lvl = int(elem.name[1])
            txt = elem.get_text(" ", strip=True)
            if txt:
                blocks.append(f"{'#' * lvl} {txt}")
        elif elem.name == "table":
            rows = []
            for tr in elem.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if any(cells):
                    rows.append(cells)
            md_tbl = _rows_to_markdown_table(rows)
            if md_tbl:
                blocks.append(md_tbl)
        elif elem.name == "pre":
            code_txt = elem.get_text("\n", strip=True)
            if code_txt:
                blocks.append(f"```\n{code_txt}\n```")
        elif elem.name == "li":
            li_txt = elem.get_text(" ", strip=True)
            if len(li_txt) >= 12:
                blocks.append(f"- {li_txt}")
        else:
            p_txt = elem.get_text(" ", strip=True)
            if len(p_txt) >= 20:
                blocks.append(p_txt)

    # Ardışık birebir tekrar eden blokları temizle
    dedup_blocks: list[str] = []
    for b in blocks:
        if not dedup_blocks or dedup_blocks[-1] != b:
            dedup_blocks.append(b)

    return title, _paginate_markdown_blocks(dedup_blocks, target_chars=2600)


def load_web_url(url: str, timeout: int = 20) -> tuple[str, list[dict]]:
    """Genel bir web sayfasını indirir, güvenli kaynak adı ve yapılandırılmış Markdown sayfaları üretir."""
    clean_url = _validate_public_url(url)
    parsed = urlparse(clean_url)
    resp = requests.get(
        clean_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; LocalHybridRAG/2.0)"},
        timeout=timeout,
    )
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", parsed.path.strip("/"))[:45].strip("_")
    host = (parsed.hostname or "web").replace("www.", "")
    source_label = f"{host}_{slug}.web" if slug else f"{host}.web"

    _, pages = html_to_structured_pages(resp.text, page_title_fallback=source_label)
    return source_label, pages
