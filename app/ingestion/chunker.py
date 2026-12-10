import re
from langchain_text_splitters import RecursiveCharacterTextSplitter


_HEADING_RE = re.compile(r"(?m)^(#{1,4})\s+([^\n]+)")
_TABLE_HEADER_RE = re.compile(r"(?m)^(\|[^\n]+\|\n\|[\s\-:|]+\|)\s*$")
_TABLE_SEP_LINE_RE = re.compile(r"^\|[\s\-:|]+\|$")


def _compute_overlap(prev_raw: str, curr_raw: str, max_check: int) -> str:
    """İki ham parça arasındaki gerçek karakter örtüşmesini bulur."""
    if not prev_raw or not curr_raw:
        return ""
    limit = min(max_check, len(prev_raw), len(curr_raw))
    for length in range(limit, 5, -1):
        if prev_raw.endswith(curr_raw[:length]):
            return curr_raw[:length]
    return ""


def _extract_active_table_header(section_text: str, piece_offset: int, piece: str) -> str:
    """Parça bir Markdown tablosunun ortasından başlıyorsa tablo başlığını döndürür."""
    lines = [ln.strip() for ln in piece.splitlines() if ln.strip()]
    if not lines:
        return ""
    first_line = lines[0]
    if not (first_line.startswith("|") and first_line.endswith("|")):
        return ""
    if len(lines) > 1 and _TABLE_SEP_LINE_RE.match(lines[1]):
        return ""  # Zaten kendi tablo başlığına sahip

    last_header = ""
    for match in _TABLE_HEADER_RE.finditer(section_text[:piece_offset]):
        last_header = match.group(1)
    return last_header


def _match_page_label(abs_start: int, length: int, page_spans: list[tuple[int, int, int]], fallback_pg: int) -> int | str:
    matched_pages = [
        pg for (s, e, pg) in page_spans
        if abs_start < e and (abs_start + length) > s
    ]
    return (
        f"{matched_pages[0]}-{matched_pages[-1]}"
        if len(matched_pages) > 1
        else (matched_pages[0] if matched_pages else fallback_pg)
    )


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 600,
    overlap: int = 110,
    source_name: str = "",
    parent_chunk_size: int = 2000,
) -> list[dict]:
    """
    Parent-Child (Small-to-Big) Parçalama Mimarisi:
    1. Bölümleri önce geniş 'Parent' bloklara (~2000 kar.) ayırır (LLM'e tam bağlam sunmak için).
    2. Her Parent bloğu keskin arama ve fosforlu vurgu için küçük 'Child' parçalara (~600 kar.) böler.
    """
    if not pages:
        return []

    full_text = ""
    page_spans: list[tuple[int, int, int]] = []

    for p in pages:
        start = len(full_text)
        full_text += p["text"] + "\n\n"
        end = len(full_text)
        page_spans.append((start, end, p["page"]))

    heading_matches = list(_HEADING_RE.finditer(full_text))
    sections: list[tuple[int, int, int | None, str | None]] = []

    if not heading_matches:
        sections.append((0, len(full_text), None, None))
    else:
        if heading_matches[0].start() > 0:
            sections.append((0, heading_matches[0].start(), None, None))
        for i, m in enumerate(heading_matches):
            sec_start = m.start()
            sec_end = heading_matches[i + 1].start() if i + 1 < len(heading_matches) else len(full_text)
            level = len(m.group(1))
            title = m.group(2).strip()
            sections.append((sec_start, sec_end, level, title))

    eff_parent_size = max(parent_chunk_size, chunk_size)
    parent_overlap = min(200, eff_parent_size // 6)

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=eff_parent_size,
        chunk_overlap=parent_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n", ". ", " ", ""],
        keep_separator=True,
    )

    chunks: list[dict] = []
    chunk_idx = 0
    parent_idx = 0
    heading_stack: dict[int, str] = {}
    fallback_page = pages[0]["page"]

    for sec_idx, (sec_start, sec_end, level, title) in enumerate(sections):
        if level is not None and title is not None:
            heading_stack[level] = title
            for deeper in [k for k in heading_stack if k > level]:
                del heading_stack[deeper]

        section_raw = full_text[sec_start:sec_end].strip()
        if not section_raw:
            continue

        next_level = sections[sec_idx + 1][2] if sec_idx + 1 < len(sections) else None
        if level is not None and "\n" not in section_raw and next_level is not None and next_level > level:
            continue

        parent_chain = [heading_stack[k] for k in sorted(heading_stack) if level is None or k < level]
        immediate_section = title or (parent_chain[-1] if parent_chain else "")
        breadcrumb = immediate_section

        # 1. Aşama: Geniş Parent bloklarını üret
        parent_blocks = (
            [section_raw]
            if len(section_raw) <= eff_parent_size
            else [pb.strip() for pb in parent_splitter.split_text(section_raw) if pb.strip()]
        )

        # Parent aralıklarını bölüm içinde konumlandır
        parent_spans: list[tuple[int, int, str, str, int | str]] = []
        p_cursor = 0
        for p_i, p_raw in enumerate(parent_blocks):
            p_pos = section_raw.find(p_raw, p_cursor)
            if p_pos == -1:
                p_pos = p_cursor
            p_cursor = p_pos + max(1, len(p_raw) - parent_overlap)

            p_prefix_parts: list[str] = []
            if p_i == 0 and parent_chain:
                p_prefix_parts.append(f"[Bölüm: {parent_chain[-1]}]")
            elif p_i > 0 and breadcrumb:
                p_prefix_parts.append(f"[Bölüm: {breadcrumb} (Devamı)]")
            if p_i > 0:
                p_tbl = _extract_active_table_header(section_raw, p_pos, p_raw)
                if p_tbl:
                    p_prefix_parts.append(p_tbl)

            p_prefix = "\n\n".join(p_prefix_parts)
            p_final_text = f"{p_prefix}\n\n{p_raw}" if p_prefix else p_raw
            p_page = _match_page_label(sec_start + p_pos, len(p_raw), page_spans, fallback_page)
            p_id = f"{source_name}_parent_{parent_idx}"
            parent_idx += 1
            parent_spans.append((p_pos, p_pos + len(p_raw), p_id, p_final_text, p_page))

        # 2. Aşama: Keskin arama için küçük Child parçalarını bölüm üzerinden üret ve Parent ile eşleştir
        sub_pieces = (
            [section_raw]
            if len(section_raw) <= chunk_size
            else [cp.strip() for cp in child_splitter.split_text(section_raw) if cp.strip()]
        )

        local_cursor = 0
        prev_raw_piece = ""

        for idx_p, raw_piece in enumerate(sub_pieces):
            local_pos = section_raw.find(raw_piece, local_cursor)
            if local_pos == -1:
                local_pos = local_cursor
            local_cursor = local_pos + max(1, len(raw_piece) - overlap)

            abs_pos = sec_start + local_pos
            page_label = _match_page_label(abs_pos, len(raw_piece), page_spans, fallback_page)

            overlap_str = (
                _compute_overlap(prev_raw_piece, raw_piece, max_check=overlap + 80)
                if idx_p > 0
                else ""
            )
            prev_raw_piece = raw_piece

            prefix_parts: list[str] = []
            if idx_p == 0 and parent_chain:
                prefix_parts.append(f"[Bölüm: {parent_chain[-1]}]")
            elif idx_p > 0 and breadcrumb:
                prefix_parts.append(f"[Bölüm: {breadcrumb} (Devamı)]")

            if idx_p > 0:
                table_hdr = _extract_active_table_header(section_raw, local_pos, raw_piece)
                if table_hdr:
                    prefix_parts.append(table_hdr)

            injected_prefix = "\n\n".join(prefix_parts)
            final_text = f"{injected_prefix}\n\n{raw_piece}" if injected_prefix else raw_piece

            # Bu Child parçasını en çok kapsayan Parent bloğu bul
            child_mid = local_pos + len(raw_piece) // 2
            matched_parent = parent_spans[0]
            for ps in parent_spans:
                if ps[0] <= child_mid <= ps[1]:
                    matched_parent = ps
                    break

            _, _, parent_id, parent_text, parent_page = matched_parent

            chunks.append({
                "chunk_id": f"{source_name}_chunk_{chunk_idx}",
                "text": final_text,
                "metadata": {
                    "source": source_name,
                    "page": page_label,
                    "parent_page": parent_page,
                    "section": breadcrumb,
                    "chunk_index": chunk_idx,
                    "parent_id": parent_id,
                    "parent_text": parent_text,
                    "overlap_size": len(overlap_str),
                    "overlap_text": overlap_str,
                    "injected_prefix": injected_prefix,
                }
            })
            chunk_idx += 1

    return chunks
