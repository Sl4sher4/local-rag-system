import datetime
import io
import os
import textwrap
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pymupdf

_WIN_FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
_WIN_FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
_WIN_FONT_MONO = r"C:\Windows\Fonts\consola.ttf"


def export_answer_to_markdown(ask_data: dict[str, Any]) -> str:
    """Soru, yanıt, SQL sorgusu/tablosu ve RAG kaynak kanıtlarını düzenli Markdown raporuna dönüştürür."""
    now_str = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    question = str(ask_data.get("question") or "").strip()
    eff_q = str(ask_data.get("effective_question") or question).strip()
    answer = str(ask_data.get("answer") or "").strip()
    router = ask_data.get("router") or {}
    route_badge = router.get("badge") or "📚 Doküman Arama"
    cache_hit = ask_data.get("cache_hit") or {}

    lines = [
        "# 🧠 Lokal Hibrit RAG & Kurumsal Analiz Raporu",
        "",
        f"- **Tarih:** {now_str}",
        f"- **Seçilen Veri Rotası:** {route_badge}",
    ]
    if cache_hit.get("hit"):
        lines.append(
            f"- **Anlamsal Önbellek:** ⚡ Eşleşti (Benzerlik: %{cache_hit.get('similarity', 1.0) * 100:.1f})"
        )
    lines.extend(["", "## ❓ Soru", f"> {question}"])
    if eff_q and eff_q != question:
        lines.extend(["", f"**Çözümlenen Müstakil Soru:** `{eff_q}`"])

    lines.extend(["", "## 🤖 Nihai Yanıt", "", answer or "_Yanıt metni bulunmuyor._"])

    sql_results = ask_data.get("sql_results") or []
    if sql_results:
        lines.extend(["", "## 🗄️ Çalıştırılan PostgreSQL Sorguları ve Sonuçları"])
        for idx, item in enumerate(sql_results, start=1):
            lines.extend(["", f"### SQL Sorgusu #{idx} (`{item.get('row_count', 0)}` satır)"])
            if item.get("sql"):
                lines.extend(["```sql", str(item["sql"]).strip(), "```"])
            rows = item.get("rows") or []
            if item.get("ok") and rows:
                cols = list(rows[0].keys())
                lines.append("| " + " | ".join(cols) + " |")
                lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
                for r in rows[:30]:
                    vals = [str(r.get(c, "")).replace("\n", " ") for c in cols]
                    lines.append("| " + " | ".join(vals) + " |")

    sources = ask_data.get("sources") or []
    if sources:
        lines.extend(["", "## 📚 Kullanılan Doküman Kanıtları (BGE-Reranker)"])
        for i, src in enumerate(sources[:8], start=1):
            meta = src.get("metadata") or {}
            doc_name = meta.get("source") or "Doküman"
            page_no = meta.get("page") or "?"
            score = float(src.get("score") or 0.0)
            snippet = " ".join(str(src.get("text") or "").split())[:260]
            lines.append(f"{i}. **`[{doc_name}, Sayfa {page_no}]`** *(Skor: `{score:.4f}`)* — {snippet}...")

    return "\n".join(lines).strip() + "\n"


def export_sql_results_to_excel_bytes(ask_data: dict[str, Any]) -> bytes:
    """
    PostgreSQL Text-to-SQL sonuçlarını ve soru/yanıt özetini kurumsal biçimlendirilmiş
    çok sayfalı Excel (.xlsx) dosyasına dönüştürür.
    """
    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "Sorgu_Ozeti"

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    bold_font = Font(bold=True, size=10)
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    ws_sum["A1"] = "Alan"
    ws_sum["B1"] = "Değer"
    ws_sum["A1"].fill = header_fill
    ws_sum["B1"].fill = header_fill
    ws_sum["A1"].font = header_font
    ws_sum["B1"].font = header_font

    router = ask_data.get("router") or {}
    summary_rows = [
        ("Rapor Tarihi", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("Kullanıcı Sorusu", str(ask_data.get("question") or "")),
        ("Çözümlenen Soru", str(ask_data.get("effective_question") or ask_data.get("question") or "")),
        ("Veri Rotası", str(router.get("badge") or router.get("route") or "RAG")),
        ("Nihai Yanıt", str(ask_data.get("answer") or "")),
    ]
    for r_idx, (k, v) in enumerate(summary_rows, start=2):
        ws_sum.cell(row=r_idx, column=1, value=k).font = bold_font
        val_cell = ws_sum.cell(row=r_idx, column=2, value=v)
        val_cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws_sum.cell(row=r_idx, column=1).border = thin_border
        val_cell.border = thin_border

    ws_sum.column_dimensions["A"].width = 24
    ws_sum.column_dimensions["B"].width = 95

    sql_results = ask_data.get("sql_results") or []
    for s_idx, item in enumerate(sql_results, start=1):
        rows = item.get("rows") or []
        if not item.get("ok") or not rows:
            continue
        ws = wb.create_sheet(title=f"SQL_Tablo_{s_idx}")
        cols = list(rows[0].keys())

        for c_idx, col_name in enumerate(cols, start=1):
            cell = ws.cell(row=1, column=c_idx, value=col_name)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border

        for r_idx, row_dict in enumerate(rows, start=2):
            for c_idx, col_name in enumerate(cols, start=1):
                val = row_dict.get(col_name)
                c = ws.cell(row=r_idx, column=c_idx, value=val)
                c.border = thin_border
                if isinstance(val, float):
                    c.number_format = "#,##0.00"
                elif isinstance(val, int) and "yil" not in col_name.lower() and "id" not in col_name.lower():
                    c.number_format = "#,##0"

        for c_idx, col_name in enumerate(cols, start=1):
            col_letter = get_column_letter(c_idx)
            sample_lens = [len(str(col_name))] + [len(str(r.get(col_name, ""))) for r in rows[:50]]
            ws.column_dimensions[col_letter].width = min(46, max(13, max(sample_lens) + 4))

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_answer_to_pdf_bytes(ask_data: dict[str, Any]) -> bytes:
    """
    Soru, yanıt, SQL sonuçları ve kaynak doküman kanıtlarını Türkçe UTF-8 karakter destekli,
    otomatik sayfa geçişli kurumsal A4 PDF raporuna dönüştürür.
    """
    doc = pymupdf.open()
    has_win_fonts = os.path.exists(_WIN_FONT_REG) and os.path.exists(_WIN_FONT_BOLD)
    f_reg = "FReg" if has_win_fonts else "helv"
    f_bold = "FBold" if has_win_fonts else "hebo"
    f_mono = "FMono" if (has_win_fonts and os.path.exists(_WIN_FONT_MONO)) else f_reg

    c_navy = (15 / 255.0, 23 / 255.0, 42 / 255.0)
    c_sky = (2 / 255.0, 132 / 255.0, 199 / 255.0)
    c_muted = (71 / 255.0, 85 / 255.0, 105 / 255.0)
    c_box = (248 / 255.0, 250 / 255.0, 252 / 255.0)
    c_border = (203 / 255.0, 213 / 255.0, 225 / 255.0)
    c_white = (1.0, 1.0, 1.0)

    def _new_page() -> tuple[pymupdf.Page, float]:
        pg = doc.new_page(width=595, height=842)
        if has_win_fonts:
            pg.insert_font(fontname="FReg", fontfile=_WIN_FONT_REG)
            pg.insert_font(fontname="FBold", fontfile=_WIN_FONT_BOLD)
            if os.path.exists(_WIN_FONT_MONO):
                pg.insert_font(fontname="FMono", fontfile=_WIN_FONT_MONO)
        return pg, 40.0

    page, y = _new_page()

    # Üst Başlık Bandı
    page.draw_rect(pymupdf.Rect(36, 28, 559, 86), fill=c_navy, color=None)
    page.draw_rect(pymupdf.Rect(36, 28, 559, 32), fill=c_sky, color=None)
    page.insert_text((48, 52), "Lokal Hibrit RAG & Kurumsal Veri Analizi — Yanıt Raporu", fontname=f_bold, fontsize=12.5, color=c_white)
    now_str = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    router = ask_data.get("router") or {}
    route_badge = str(router.get("badge") or "Doküman Arama")
    page.insert_text((48, 72), f"Tarih: {now_str}   |   Veri Rotası: {route_badge}", fontname=f_reg, fontsize=8.5, color=(0.82, 0.88, 0.96))
    y = 102.0

    def _write_wrapped_lines(title: str, raw_text: str, font_name: str = f_reg, font_size: float = 9.3, width_chars: int = 88, box_bg=False):
        nonlocal page, y
        if y > 760:
            page, y = _new_page()
        if title:
            page.insert_text((36, y + 10), title, fontname=f_bold, fontsize=10.5, color=c_navy)
            page.draw_line((36, y + 14), (559, y + 14), color=c_sky, width=1.1)
            y += 24

        wrapped_lines: list[str] = []
        for para in (raw_text or "").splitlines():
            p_clean = para.rstrip()
            if not p_clean:
                wrapped_lines.append("")
            else:
                wrapped_lines.extend(textwrap.wrap(p_clean, width=width_chars, break_long_words=True) or [""])

        line_h = font_size * 1.42
        for ln in wrapped_lines:
            if y + line_h > 792:
                page, y = _new_page()
            if box_bg and ln:
                page.draw_rect(pymupdf.Rect(36, y - 1, 559, y + line_h), fill=c_box, color=None)
            page.insert_text((40, y + font_size), ln, fontname=font_name, fontsize=font_size, color=c_navy)
            y += line_h
        y += 10

    q_txt = str(ask_data.get("question") or "").strip()
    eff_q = str(ask_data.get("effective_question") or "").strip()
    if eff_q and eff_q != q_txt:
        q_block = f"{q_txt}\n(Çözümlenen Müstakil Soru: {eff_q})"
    else:
        q_block = q_txt
    _write_wrapped_lines("1. Kullanıcı Sorusu", q_block, font_name=f_bold, font_size=9.4, width_chars=84, box_bg=True)

    ans_txt = str(ask_data.get("answer") or "").strip()
    _write_wrapped_lines("2. Sistem Nihai Yanıtı", ans_txt, font_name=f_reg, font_size=9.2, width_chars=88)

    sql_results = ask_data.get("sql_results") or []
    for idx, item in enumerate(sql_results, start=1):
        if not item.get("sql") and not item.get("rows"):
            continue
        sql_lines = []
        if item.get("sql"):
            sql_lines.append(f"SQL: {item['sql']}")
        rows = item.get("rows") or []
        if item.get("ok") and rows:
            sql_lines.append(f"Dönen Satır Sayısı: {item.get('row_count', len(rows))}")
            for r_i, row_d in enumerate(rows[:15], start=1):
                kv_str = " | ".join(f"{k}: {v}" for k, v in row_d.items())
                sql_lines.append(f"  [{r_i}] {kv_str}")
        _write_wrapped_lines(
            f"3.{idx} PostgreSQL Veri Kanıtı",
            "\n".join(sql_lines),
            font_name=f_mono,
            font_size=8.0,
            width_chars=96,
            box_bg=True,
        )

    sources = ask_data.get("sources") or []
    if sources:
        src_lines = []
        for i, src in enumerate(sources[:6], start=1):
            meta = src.get("metadata") or {}
            doc_name = meta.get("source") or "Doküman"
            page_no = meta.get("page") or "?"
            sc = float(src.get("score") or 0.0)
            snip = " ".join(str(src.get("text") or "").split())[:220]
            src_lines.append(f"[{i}] {doc_name} (Sayfa {page_no} | Reranker: {sc:.4f}): {snip}...")
        _write_wrapped_lines("4. Doküman Kanıt Parçaları (RAG)", "\n".join(src_lines), font_name=f_reg, font_size=8.3, width_chars=92)

    total_pg = len(doc)
    for idx in range(total_pg):
        pg = doc[idx]
        pg.draw_line((36, 808), (559, 808), color=c_border, width=0.6)
        pg.insert_text((36, 821), "Lokal Hibrit RAG & PostgreSQL Sistemi — Otomatik Üretilen Kanıtlı Rapor", fontname=f_reg, fontsize=7.5, color=c_muted)
        pg.insert_text((495, 821), f"Sayfa {idx + 1} / {total_pg}", fontname=f_bold, fontsize=7.5, color=c_muted)

    return doc.tobytes(garbage=3, deflate=True)
