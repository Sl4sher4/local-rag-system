import json
import re
from typing import Any, Optional

import ollama

from app.core.config import settings
from app.core.error_logger import log_error
from app.db.postgres import CompanyPostgresDB, company_db, validate_readonly_sql


def _resolve_active_model() -> str:
    return (settings.ROUTER_MODEL or settings.OLLAMA_MODEL or "qwen2.5:7b").strip()


_MISSING_VW_NAMES = (
    "satisci_5_yillik_performans",
    "ticari_hareket_detay",
    "muhasebe_detay",
    "aylik_ticari_ozet",
)


def _normalize_view_references(sql: str) -> str:
    """
    Modelin 'vw_' ön ekini unutarak 'satisci_5_yillik_performans' gibi view adını doğrudan
    tablo sanıp yazması durumunda gerçek view adına ('vw_...') otomatik onarır.
    """
    fixed = sql
    for base_name in _MISSING_VW_NAMES:
        vw_full = f"vw_{base_name}"
        if vw_full.lower() not in fixed.lower():
            fixed = re.sub(rf"(?<!vw_)\b{base_name}\b", vw_full, fixed, flags=re.IGNORECASE)
    return fixed


def _extract_sql_from_llm_output(raw_content: str) -> tuple[str, str]:
    """Modelin JSON veya düz SQL kod bloğu çıktısından temiz SQL ve açıklamayı ayıklar."""
    text = (raw_content or "").strip()
    if not text:
        raise ValueError("Model boş SQL yanıtı döndürdü.")

    # 1. JSON formatı denemesi
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and parsed.get("sql"):
            return str(parsed["sql"]).strip(), str(parsed.get("explanation") or "").strip()
    except json.JSONDecodeError:
        # Metin içindeki ilk JSON objesini yakalamayı dene
        m_json = re.search(r"\{[\s\S]*\"sql\"\s*:\s*\"[\s\S]*?\}", text)
        if m_json:
            try:
                parsed = json.loads(m_json.group(0))
                if isinstance(parsed, dict) and parsed.get("sql"):
                    return str(parsed["sql"]).strip(), str(parsed.get("explanation") or "").strip()
            except json.JSONDecodeError:
                pass

    # 2. ```sql ... ``` kod bloğu denemesi
    m_code = re.search(r"```(?:sql|postgresql|postgres)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if m_code:
        return m_code.group(1).strip(), ""

    # 3. Doğrudan SELECT veya WITH ile başlıyorsa
    m_sel = re.search(r"\b((?:WITH|SELECT)\b[\s\S]+)", text, flags=re.IGNORECASE)
    if m_sel:
        return m_sel.group(1).strip(), ""

    raise ValueError(f"Model çıktısından geçerli bir SELECT sorgusu ayrıştırılamadı: {text[:200]}")


def generate_sql_for_question(
    question: str,
    chat_history: Optional[list[dict]] = None,
    previous_failed_sql: Optional[str] = None,
    previous_db_error: Optional[str] = None,
) -> tuple[str, str]:
    """
    Doğal dildeki şirket sorusunu PostgreSQL SELECT sorgusuna dönüştürür.
    Eğer önceki denemede PostgreSQL şema/sözdizimi hatası döndüyse hatayı modele verip düzelttirir.
    """
    schema_text = CompanyPostgresDB.get_schema_prompt()
    views_hint = (
        "Hazır Birleşik PostgreSQL View'ları (Karmaşık JOIN yazmak yerine doğrudan tek tablo gibi sorgulayabilirsin):\n"
        "- vw_ticari_hareket_detay (hareket_id, fatura_no, islem_tarihi, yil, ay, islem_tipi, urun_id, urun_kodu, urun_adi, "
        "urun_kategorisi, cari_id, cari_kodu, cari_unvan, cari_tipi, cari_sehir, calisan_id, personel_sicil, sorumlu_personel, "
        "personel_gorevi, personel_aylik_maas, miktar, birim_alis_maliyeti, birim_islem_fiyati, kar_orani_yuzde, toplam_tutar, net_kar, odeme_yontemi)\n"
        "- vw_satisci_5_yillik_performans (performans_id, calisan_id, sicil_no, satisci_adi, gorev, telefon, eposta, sehir, "
        "ev_adresi, aylik_maas, ise_giris_tarihi, yil, toplam_satis_islemi, satilan_urun_adedi, yillik_hedef_ciro, "
        "gerceklesen_ciro, kazandirilan_net_kar, hedef_basari_orani_yuzde, musteri_memnuniyet_puani, kazanilan_prim, "
        "performans_derecesi) -> Satışçı yıllık performans/kâr/ciro/prim/maaş/adres/telefon sorularında TEK BAŞINA yeterlidir!\n"
        "- vw_muhasebe_detay (kayit_id, fis_no, kayit_tarihi, yil, ay, hesap_kodu, hesap_adi, kategori, "
        "cari_id, cari_kodu, cari_unvan, calisan_id, personel_sicil, ilgili_personel, borc, alacak, tutar, aciklama)\n"
        "- vw_aylik_ticari_ozet (yil, ay, toplam_hareket_sayisi, alis_islem_sayisi, satis_islem_sayisi, "
        "toplam_alis_tutari, toplam_satis_cirosu, toplam_net_kar)\n"
    )

    history_block = ""
    if chat_history:
        recent = chat_history[-4:]
        turns = [
            f"{'Kullanıcı' if t.get('role') == 'user' else 'Asistan'}: {str(t.get('content', ''))[:2400]}"
            for t in recent
        ]
        history_block = "Önceki Sohbet Bağlamı:\n" + "\n".join(turns) + "\n\n"

    retry_block = ""
    if previous_failed_sql and previous_db_error:
        retry_block = (
            "\n⚠️ ÖNCEKİ SQL HATASI DÜZELTME ZORUNLULUĞU:\n"
            f"Az önce ürettiğin şu SQL sorgusu PostgreSQL'de hata verdi:\n{previous_failed_sql}\n"
            f"PostgreSQL Hata Mesajı: {previous_db_error}\n"
            "Lütfen yalnızca şemadaki gerçek tablo ve sütun adlarını kullanarak hatayı düzelt ve çalışan yeni SELECT sorgusunu üret.\n"
        )

    system_prompt = (
        "Sen uzman bir PostgreSQL 16 Text-to-SQL veri mühendisisin. Görevin kullanıcının sorusunu yanıtlayacak "
        "TEK BİR düz, sade ve hatasız salt-okunur PostgreSQL SELECT sorgusu üretmektir.\n\n"
        "KESİN KURALLAR:\n"
        "1. Yalnızca düz `SELECT ... FROM ...` yaz. Gereksiz `WITH` (CTE), iç içe alt sorgu veya `RANK() OVER` KULLANMA; doğrudan `ORDER BY ... DESC LIMIT N` kullan. ASLA INSERT, UPDATE, DELETE, DROP, ALTER kullanma.\n"
        "2. Şemada bulunmayan tablo veya sütun adı ASLA uydurma. Net kâr zaten `kazandirilan_net_kar` (performans görünümünde) ve `net_kar` (ticari_hareketler tablosunda) sütununda hazır hesaplanmıştır; maaştan çıkarma gibi uydurma formüller yazma.\n"
        "3. Metin aramalarında Türkçe büyük/küçük harf duyarlılığına takılmamak için `ILIKE '%...%'` kullan.\n"
        "4. Parasal toplam ve ortalamalarda `ROUND(SUM(...)::numeric, 2)` veya `ROUND(AVG(...)::numeric, 2)` kullan.\n"
        "5. Satışçı yıllık performans, ciro, net kâr, hedef, prim ve maaş sorularında DOĞRUDAN `vw_satisci_5_yillik_performans` görünümünü tek başına sorgula (ek JOIN yapma!).\n"
        "6. 'Kimdir?', 'hangi ürün?', 'hangi cari?' gibi sorularda SELECT listesine hem isim sütununu (`satisci_adi`, `ad_soyad`, `urun_adi`, `unvan`), çalışan sorularında mutlaka `gorev` sütununu ve sorulan sayısal değer sütunlarını ekle.\n"
        '7. Çıktıyı YALNIZCA şu JSON formatında ver: {"sql": "SELECT ...", "explanation": "1 cümlelik Türkçe açıklama"}\n\n'
        "ÖRNEK DOĞRU SORGULAR (Yalnızca kalıp referansıdır):\n"
        "- Soru: 2026 yılında en çok net kâr getiren 3 satışçımız kimdir ve aylık maaşları nedir?\n"
        "  SQL: SELECT sicil_no, satisci_adi, gorev, aylik_maas, gerceklesen_ciro, kazandirilan_net_kar FROM vw_satisci_5_yillik_performans WHERE yil = 2026 ORDER BY kazandirilan_net_kar DESC LIMIT 3\n"
        "- Soru: Satışçıların son 5 yıllık toplam ciro ve prim sıralaması nedir?\n"
        "  SQL: SELECT satisci_adi, ROUND(SUM(gerceklesen_ciro)::numeric, 2) AS bes_yillik_ciro, ROUND(SUM(kazandirilan_net_kar)::numeric, 2) AS bes_yillik_net_kar, ROUND(SUM(kazanilan_prim)::numeric, 2) AS toplam_prim FROM vw_satisci_5_yillik_performans GROUP BY calisan_id, satisci_adi ORDER BY bes_yillik_net_kar DESC\n"
        "- Soru: En çok satılan 5 ürün ve elde edilen toplam kâr nedir?\n"
        "  SQL: SELECT urun_kodu, urun_adi, SUM(miktar) AS toplam_adet, ROUND(SUM(toplam_tutar)::numeric, 2) AS toplam_ciro, ROUND(SUM(net_kar)::numeric, 2) AS toplam_kar FROM vw_ticari_hareket_detay WHERE islem_tipi = 'Satış' GROUP BY urun_id, urun_kodu, urun_adi ORDER BY toplam_kar DESC LIMIT 5\n"
        "- Soru: Zeynep Kaya adlı satışçımızın ev adresi nedir ve son 5 yıldaki yıllık gerçekleşen ciro ile prim tutarları nasıldır?\n"
        "  SQL: SELECT satisci_adi, ev_adresi, yil, gerceklesen_ciro, kazanilan_prim FROM vw_satisci_5_yillik_performans WHERE satisci_adi ILIKE '%Zeynep Kaya%' ORDER BY yil ASC\n"
        "- Soru: Bize en çok borcu olan 5 müşteri cari hesabı hangisidir?\n"
        "  SQL: SELECT cari_kodu, unvan, sehir, yetkili_kisi, telefon, guncel_bakiye FROM cariler WHERE cari_tipi = 'Müşteri' ORDER BY guncel_bakiye DESC LIMIT 5"
    )

    user_prompt = (
        f"{schema_text}\n"
        f"{views_hint}\n"
        f"{history_block}"
        f"{retry_block}\n"
        f"Kullanıcı Sorusu: {question}\n\n"
        'JSON Çıktısı ({"sql": "...", "explanation": "..."}):'
    )

    res = ollama.chat(
        model=_resolve_active_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        options={
            "temperature": 0.0,
            "num_predict": 640,
            "num_ctx": 8192,
        },
    )
    raw_out = res.get("message", {}).get("content", "")
    sql_candidate, explanation = _extract_sql_from_llm_output(raw_out)
    sql_candidate = _normalize_view_references(sql_candidate)
    validated_sql = validate_readonly_sql(sql_candidate)
    return validated_sql, explanation


def run_text_to_sql(
    db_question: str,
    chat_history: Optional[list[dict]] = None,
    db: Optional[CompanyPostgresDB] = None,
    max_rows: int = 50,
) -> dict[str, Any]:
    """
    Doğal dil sorusunu PostgreSQL SELECT sorgusuna çevirir, salt-okunur çalıştırır;
    şema/sözdizimi hatası alırsa 1 kez otomatik kendi kendini düzeltme (self-correction) uygular.
    """
    target_db = db or company_db
    target_db.ensure_initialized_and_seeded()

    attempts: list[dict[str, str]] = []
    last_sql = ""
    last_error = ""

    for attempt_no in (1, 2, 3):
        try:
            sql_query, explanation = generate_sql_for_question(
                question=db_question,
                chat_history=chat_history,
                previous_failed_sql=last_sql if attempt_no > 1 else None,
                previous_db_error=last_error if attempt_no > 1 else None,
            )
            last_sql = sql_query
            exec_res = target_db.execute_readonly_query(sql_query, max_rows=max_rows)
            return {
                "ok": True,
                "db_question": db_question,
                "sql": exec_res["sql"],
                "explanation": explanation,
                "columns": exec_res["columns"],
                "rows": exec_res["rows"],
                "row_count": exec_res["row_count"],
                "truncated": exec_res["truncated"],
                "retried": attempt_no > 1,
                "attempts": attempts,
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            attempts.append({"attempt": str(attempt_no), "sql": last_sql, "error": last_error})
            if attempt_no == 3:
                log_error(
                    source="app.db.text_to_sql.run_text_to_sql",
                    title="Text-to-SQL Sorgu Üretimi / Çalıştırma Başarısız Oldu",
                    error=exc,
                    context={"db_question": db_question, "last_sql": last_sql[:350]},
                    resolution="Şema uyumsuzluğu 3 denemede de giderilemedi.",
                )

    return {
        "ok": False,
        "db_question": db_question,
        "sql": last_sql,
        "explanation": "",
        "columns": [],
        "rows": [],
        "row_count": 0,
        "truncated": False,
        "retried": True,
        "error": last_error,
        "attempts": attempts,
    }
