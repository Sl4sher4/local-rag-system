import datetime
import decimal
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings
from app.core.error_logger import log_error

_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
_COMMENT_LINE_RE = re.compile(r"--[^\r\n]*")
_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")

_FORBIDDEN_SQL_TOKENS = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "truncate",
    "create",
    "grant",
    "revoke",
    "copy",
    "call",
    "do",
    "execute",
    "prepare",
    "deallocate",
    "vacuum",
    "analyze",
    "cluster",
    "reindex",
    "refresh",
    "lock",
    "comment",
    "security",
    "reassign",
    "discard",
    "listen",
    "notify",
    "unlisten",
    "load",
    "checkpoint",
    "pg_sleep",
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "pg_reload_conf",
    "lo_import",
    "lo_export",
    "dblink",
}


COMPANY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS urunler (
    urun_id SERIAL PRIMARY KEY,
    urun_kodu VARCHAR(20) UNIQUE NOT NULL,
    urun_adi VARCHAR(160) NOT NULL,
    kategori VARCHAR(80) NOT NULL,
    birim VARCHAR(20) NOT NULL DEFAULT 'Adet',
    birim_alis_fiyati NUMERIC(12, 2) NOT NULL,
    kar_marji_yuzde NUMERIC(5, 2) NOT NULL,
    birim_satis_fiyati NUMERIC(12, 2) NOT NULL,
    stok_miktari INTEGER NOT NULL DEFAULT 0,
    aktif BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS calisanlar (
    calisan_id SERIAL PRIMARY KEY,
    sicil_no VARCHAR(20) UNIQUE NOT NULL,
    ad VARCHAR(60) NOT NULL,
    soyad VARCHAR(60) NOT NULL,
    ad_soyad VARCHAR(130) NOT NULL,
    tc_kimlik_no VARCHAR(11) UNIQUE NOT NULL,
    dogum_tarihi DATE NOT NULL,
    telefon VARCHAR(25) NOT NULL,
    eposta VARCHAR(120) NOT NULL,
    sehir VARCHAR(50) NOT NULL,
    ev_adresi TEXT NOT NULL,
    departman VARCHAR(60) NOT NULL,
    gorev VARCHAR(90) NOT NULL,
    satisci_mi BOOLEAN NOT NULL DEFAULT FALSE,
    aylik_maas NUMERIC(12, 2) NOT NULL,
    ise_giris_tarihi DATE NOT NULL,
    aktif BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS cariler (
    cari_id SERIAL PRIMARY KEY,
    cari_kodu VARCHAR(20) UNIQUE NOT NULL,
    unvan VARCHAR(180) NOT NULL,
    cari_tipi VARCHAR(20) NOT NULL CHECK (cari_tipi IN ('Müşteri', 'Tedarikçi')),
    yetkili_kisi VARCHAR(100) NOT NULL,
    telefon VARCHAR(25) NOT NULL,
    eposta VARCHAR(130) NOT NULL,
    sehir VARCHAR(50) NOT NULL,
    adres TEXT NOT NULL,
    vergi_no VARCHAR(15) NOT NULL,
    toplam_borc NUMERIC(14, 2) NOT NULL DEFAULT 0,
    toplam_alacak NUMERIC(14, 2) NOT NULL DEFAULT 0,
    guncel_bakiye NUMERIC(14, 2) NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ticari_hareketler (
    hareket_id SERIAL PRIMARY KEY,
    fatura_no VARCHAR(30) UNIQUE NOT NULL,
    islem_tarihi DATE NOT NULL,
    yil INTEGER NOT NULL,
    ay INTEGER NOT NULL,
    islem_tipi VARCHAR(15) NOT NULL CHECK (islem_tipi IN ('Alış', 'Satış')),
    urun_id INTEGER NOT NULL REFERENCES urunler(urun_id),
    cari_id INTEGER NOT NULL REFERENCES cariler(cari_id),
    calisan_id INTEGER NOT NULL REFERENCES calisanlar(calisan_id),
    miktar INTEGER NOT NULL CHECK (miktar > 0),
    birim_alis_maliyeti NUMERIC(12, 2) NOT NULL,
    birim_islem_fiyati NUMERIC(12, 2) NOT NULL,
    kar_orani_yuzde NUMERIC(5, 2) NOT NULL DEFAULT 0,
    toplam_tutar NUMERIC(14, 2) NOT NULL,
    net_kar NUMERIC(14, 2) NOT NULL DEFAULT 0,
    odeme_yontemi VARCHAR(35) NOT NULL
);

CREATE TABLE IF NOT EXISTS muhasebe_kayitlari (
    kayit_id SERIAL PRIMARY KEY,
    fis_no VARCHAR(30) NOT NULL,
    kayit_tarihi DATE NOT NULL,
    yil INTEGER NOT NULL,
    ay INTEGER NOT NULL,
    hesap_kodu VARCHAR(20) NOT NULL,
    hesap_adi VARCHAR(100) NOT NULL,
    kategori VARCHAR(45) NOT NULL,
    cari_id INTEGER REFERENCES cariler(cari_id),
    calisan_id INTEGER REFERENCES calisanlar(calisan_id),
    borc NUMERIC(14, 2) NOT NULL DEFAULT 0,
    alacak NUMERIC(14, 2) NOT NULL DEFAULT 0,
    tutar NUMERIC(14, 2) NOT NULL,
    aciklama TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS satisci_performans (
    performans_id SERIAL PRIMARY KEY,
    calisan_id INTEGER NOT NULL REFERENCES calisanlar(calisan_id),
    yil INTEGER NOT NULL,
    toplam_satis_islemi INTEGER NOT NULL,
    satilan_urun_adedi INTEGER NOT NULL,
    yillik_hedef_ciro NUMERIC(14, 2) NOT NULL,
    gerceklesen_ciro NUMERIC(14, 2) NOT NULL,
    kazandirilan_net_kar NUMERIC(14, 2) NOT NULL,
    hedef_basari_orani_yuzde NUMERIC(6, 2) NOT NULL,
    musteri_memnuniyet_puani NUMERIC(3, 2) NOT NULL,
    kazanilan_prim NUMERIC(12, 2) NOT NULL,
    performans_derecesi VARCHAR(35) NOT NULL,
    UNIQUE (calisan_id, yil)
);

CREATE INDEX IF NOT EXISTS idx_hareket_tarih ON ticari_hareketler(islem_tarihi);
CREATE INDEX IF NOT EXISTS idx_hareket_yil_ay ON ticari_hareketler(yil, ay);
CREATE INDEX IF NOT EXISTS idx_hareket_tipi ON ticari_hareketler(islem_tipi);
CREATE INDEX IF NOT EXISTS idx_hareket_urun ON ticari_hareketler(urun_id);
CREATE INDEX IF NOT EXISTS idx_hareket_cari ON ticari_hareketler(cari_id);
CREATE INDEX IF NOT EXISTS idx_hareket_calisan ON ticari_hareketler(calisan_id);
CREATE INDEX IF NOT EXISTS idx_muhasebe_yil_ay ON muhasebe_kayitlari(yil, ay);
CREATE INDEX IF NOT EXISTS idx_muhasebe_kategori ON muhasebe_kayitlari(kategori);
CREATE INDEX IF NOT EXISTS idx_performans_yil ON satisci_performans(yil);

DROP VIEW IF EXISTS vw_ticari_hareket_detay CASCADE;
CREATE VIEW vw_ticari_hareket_detay AS
SELECT
    th.hareket_id,
    th.fatura_no,
    th.islem_tarihi,
    th.yil,
    th.ay,
    th.islem_tipi,
    th.urun_id,
    u.urun_kodu,
    u.urun_adi,
    u.kategori AS urun_kategorisi,
    th.cari_id,
    cr.cari_kodu,
    cr.unvan AS cari_unvan,
    cr.cari_tipi,
    cr.sehir AS cari_sehir,
    th.calisan_id,
    cl.sicil_no AS personel_sicil,
    cl.ad_soyad AS sorumlu_personel,
    cl.gorev AS personel_gorevi,
    cl.aylik_maas AS personel_aylik_maas,
    th.miktar,
    th.birim_alis_maliyeti,
    th.birim_islem_fiyati,
    th.kar_orani_yuzde,
    th.toplam_tutar,
    th.net_kar,
    th.odeme_yontemi
FROM ticari_hareketler th
JOIN urunler u ON u.urun_id = th.urun_id
JOIN cariler cr ON cr.cari_id = th.cari_id
JOIN calisanlar cl ON cl.calisan_id = th.calisan_id;

DROP VIEW IF EXISTS vw_satisci_5_yillik_performans CASCADE;
CREATE VIEW vw_satisci_5_yillik_performans AS
SELECT
    sp.performans_id,
    cl.calisan_id,
    cl.sicil_no,
    cl.ad_soyad AS satisci_adi,
    cl.gorev,
    cl.telefon,
    cl.eposta,
    cl.sehir,
    cl.ev_adresi,
    cl.aylik_maas,
    cl.ise_giris_tarihi,
    sp.yil,
    sp.toplam_satis_islemi,
    sp.satilan_urun_adedi,
    sp.yillik_hedef_ciro,
    sp.gerceklesen_ciro,
    sp.kazandirilan_net_kar,
    sp.hedef_basari_orani_yuzde,
    sp.musteri_memnuniyet_puani,
    sp.kazanilan_prim,
    sp.performans_derecesi
FROM satisci_performans sp
JOIN calisanlar cl ON cl.calisan_id = sp.calisan_id;

DROP VIEW IF EXISTS vw_muhasebe_detay CASCADE;
CREATE VIEW vw_muhasebe_detay AS
SELECT
    mk.kayit_id,
    mk.fis_no,
    mk.kayit_tarihi,
    mk.yil,
    mk.ay,
    mk.hesap_kodu,
    mk.hesap_adi,
    mk.kategori,
    mk.cari_id,
    cr.cari_kodu,
    cr.unvan AS cari_unvan,
    mk.calisan_id,
    cl.sicil_no AS personel_sicil,
    cl.ad_soyad AS ilgili_personel,
    mk.borc,
    mk.alacak,
    mk.tutar,
    mk.aciklama
FROM muhasebe_kayitlari mk
LEFT JOIN cariler cr ON cr.cari_id = mk.cari_id
LEFT JOIN calisanlar cl ON cl.calisan_id = mk.calisan_id;

DROP VIEW IF EXISTS vw_aylik_ticari_ozet CASCADE;
CREATE VIEW vw_aylik_ticari_ozet AS
SELECT
    yil,
    ay,
    COUNT(*) AS toplam_hareket_sayisi,
    COUNT(*) FILTER (WHERE islem_tipi = 'Alış') AS alis_islem_sayisi,
    COUNT(*) FILTER (WHERE islem_tipi = 'Satış') AS satis_islem_sayisi,
    COALESCE(SUM(toplam_tutar) FILTER (WHERE islem_tipi = 'Alış'), 0) AS toplam_alis_tutari,
    COALESCE(SUM(toplam_tutar) FILTER (WHERE islem_tipi = 'Satış'), 0) AS toplam_satis_cirosu,
    COALESCE(SUM(net_kar) FILTER (WHERE islem_tipi = 'Satış'), 0) AS toplam_net_kar
FROM ticari_hareketler
GROUP BY yil, ay
ORDER BY yil, ay;
"""


def validate_readonly_sql(sql: str) -> str:
    """
    Text-to-SQL tarafından üretilen sorgunun yalnızca tek bir salt-okunur
    SELECT veya WITH ... SELECT sorgusu olduğunu doğrular.
    Güvenli değilse ValueError fırlatır.
    """
    if not sql or not sql.strip():
        raise ValueError("SQL sorgusu boş olamaz.")

    cleaned = sql.strip()
    # Markdown kod bloğu içinde geldiyse soy
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql|postgresql|postgres)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # Yorumları temizle
    no_comments = _COMMENT_BLOCK_RE.sub(" ", cleaned)
    no_comments = _COMMENT_LINE_RE.sub(" ", no_comments).strip()

    # Sondaki tek noktalı virgülü kaldır
    if no_comments.endswith(";"):
        no_comments = no_comments[:-1].strip()

    if not no_comments:
        raise ValueError("Yorumlar temizlendikten sonra geçerli SQL kalmadı.")

    # String sabitlerini maskele ki içindeki noktalı virgül veya kelimeler yanıltmasın
    masked = _STRING_LITERAL_RE.sub("''", no_comments)

    if ";" in masked:
        raise ValueError("Çoklu SQL ifadelerine (birden fazla ';') güvenlik nedeniyle izin verilmez.")

    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", masked.lower())
    if not tokens:
        raise ValueError("Geçerli bir SQL ifadesi algılanamadı.")

    if tokens[0] not in ("select", "with"):
        raise ValueError(f"Yalnızca salt-okunur SELECT sorgularına izin verilir (algılanan başlangıç: '{tokens[0]}').")

    if "select" not in tokens:
        raise ValueError("Sorgu en az bir SELECT ifadesi içermelidir.")

    # SELECT ... INTO tablo oluşturma desenini engelle
    if re.search(r"\bselect\b[\s\S]*?\binto\b\s+[a-zA-Z_]", masked, flags=re.IGNORECASE):
        raise ValueError("SELECT ... INTO ile tablo oluşturulmasına izin verilmez.")

    # FOR UPDATE / FOR SHARE satır kilitlemelerini engelle
    if re.search(r"\bfor\s+(?:update|share|no\s+key\s+update|key\s+share)\b", masked, flags=re.IGNORECASE):
        raise ValueError("Satır kilitleyici FOR UPDATE/SHARE ifadelerine izin verilmez.")

    forbidden_hit = [tok for tok in tokens if tok in _FORBIDDEN_SQL_TOKENS]
    if forbidden_hit:
        raise ValueError(
            f"Güvenlik ihlali: Salt-okunur modda yasaklı SQL anahtar kelimesi yakalandı ({forbidden_hit[0].upper()})."
        )

    return no_comments


def _json_safe_value(val: Any) -> Any:
    if isinstance(val, decimal.Decimal):
        return float(val)
    if isinstance(val, (datetime.date, datetime.datetime)):
        return val.isoformat()
    return val


class CompanyPostgresDB:
    """
    Harici DATABASE_URL veya ./postgres_db dizinindeki gömülü gerçek PostgreSQL (pgserver)
    motorunu yöneten iş parçacığı güvenli veritabanı katmanı.
    """

    def __init__(self, database_url: Optional[str] = None, data_dir: Optional[str] = None):
        self._configured_url = database_url if database_url is not None else settings.DATABASE_URL
        self._data_dir = Path(data_dir or settings.POSTGRES_DATA_DIR).resolve()
        self._embedded_server = None
        self._active_uri: Optional[str] = None
        self._lock = threading.Lock()

    def get_uri(self) -> str:
        """Aktif PostgreSQL bağlantı URI'sini döndürür (gerekirse gömülü PostgreSQL sunucusunu başlatır)."""
        if self._active_uri:
            return self._active_uri

        with self._lock:
            if self._active_uri:
                return self._active_uri

            if self._configured_url and self._configured_url.strip():
                self._active_uri = self._configured_url.strip()
                return self._active_uri

            try:
                try:
                    import pixeltable_pgserver as pgserver
                except ImportError:
                    import pgserver  # type: ignore

                os.environ.setdefault("LC_ALL", "C")
                os.environ.setdefault("LANG", "C")

                # Türkçe Windows 11'de varsayılan yerel ayar adı "Turkish_Türkiye.1254" içinde
                # ASCII dışı 'ü' karakteri bulunduğu için PostgreSQL initdb.exe '--no-locale' olmadan hata verir.
                pg_version_file = self._data_dir / "PG_VERSION"
                if not pg_version_file.exists():
                    if self._data_dir.exists() and any(self._data_dir.iterdir()):
                        shutil.rmtree(self._data_dir, ignore_errors=True)
                    self._data_dir.mkdir(parents=True, exist_ok=True)
                    initdb_exe = Path(pgserver.__file__).resolve().parent / "pginstall" / "bin" / "initdb.exe"
                    if initdb_exe.is_file():
                        env = os.environ.copy()
                        env["LC_ALL"] = "C"
                        env["LANG"] = "C"
                        subprocess.run(
                            [
                                str(initdb_exe),
                                "--no-locale",
                                "--encoding=UTF8",
                                "--auth=trust",
                                "--auth-local=trust",
                                "-U",
                                "postgres",
                                "-D",
                                str(self._data_dir),
                            ],
                            check=True,
                            capture_output=True,
                            env=env,
                        )

                # Zip/bulut senkronizasyonu veya Windows Temp temizleyicisi boş PostgreSQL
                # alt klasörlerini (pg_notify, pg_tblspc vb.) silerse sunucu açılışta FATAL vermesin
                for req_subdir in (
                    "pg_notify",
                    "pg_tblspc",
                    "pg_twophase",
                    "pg_snapshots",
                    "pg_serial",
                    "pg_commit_ts",
                    "pg_replslot",
                    "pg_stat",
                    "pg_stat_tmp",
                    "pg_logical/snapshots",
                    "pg_logical/mappings",
                ):
                    (self._data_dir / req_subdir).mkdir(parents=True, exist_ok=True)

                self._data_dir.mkdir(parents=True, exist_ok=True)
                self._embedded_server = pgserver.get_server(str(self._data_dir))
                self._active_uri = self._embedded_server.get_uri()
                return self._active_uri
            except Exception as exc:
                log_error(
                    source="app.db.postgres.get_uri",
                    title="PostgreSQL Sunucusu Başlatılamadı",
                    error=exc,
                    context={"data_dir": str(self._data_dir)},
                    resolution="pixeltable-pgserver kurulumu veya DATABASE_URL bağlantısı kontrol edilmeli.",
                )
                raise

    def connect(self):
        import psycopg2

        uri = self.get_uri()
        return psycopg2.connect(uri)

    def init_schema(self) -> None:
        conn = self.connect()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(COMPANY_SCHEMA_SQL)
        finally:
            conn.close()

    def ensure_initialized_and_seeded(self, force_reseed: bool = False) -> dict[str, Any]:
        """Şemayı oluşturur; tablolar boşsa veya force_reseed=True ise şirket veri setini yükler."""
        self.init_schema()
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM urunler;")
                product_count = cur.fetchone()[0]
        finally:
            conn.close()

        if force_reseed or (product_count == 0 and settings.AUTO_SEED_COMPANY_DB):
            from app.db.company_seeder import seed_company_database

            seed_company_database(self, reset=True)

        return self.get_dataset_stats()

    def execute_readonly_query(
        self,
        sql: str,
        max_rows: int = 100,
        statement_timeout_ms: int = 8000,
    ) -> dict[str, Any]:
        """
        Doğrulanmış SELECT sorgusunu gerçek PostgreSQL üzerinde READ ONLY transaction ile çalıştırır.
        """
        try:
            clean_sql = validate_readonly_sql(sql)
        except ValueError as val_err:
            log_error(
                source="app.db.postgres.validate_readonly_sql",
                title="Güvensiz veya Geçersiz SQL Sorgusu Engellendi",
                error=val_err,
                context={"raw_sql": (sql or "")[:300]},
                resolution="Yalnızca tekil salt-okunur SELECT sorgularına izin verilir.",
            )
            raise

        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY;")
                cur.execute(f"SET LOCAL statement_timeout = '{int(statement_timeout_ms)}ms';")
                cur.execute(clean_sql)

                if cur.description is None:
                    return {
                        "sql": clean_sql,
                        "columns": [],
                        "rows": [],
                        "row_count": 0,
                        "truncated": False,
                    }

                columns = [desc[0] for desc in cur.description]
                fetched = cur.fetchmany(max_rows + 1)
                truncated = len(fetched) > max_rows
                sliced = fetched[:max_rows]

                rows = [
                    {col: _json_safe_value(val) for col, val in zip(columns, rec)}
                    for rec in sliced
                ]
                return {
                    "sql": clean_sql,
                    "columns": columns,
                    "rows": rows,
                    "row_count": len(rows),
                    "truncated": truncated,
                }
        except Exception:
            # Geçici şema/sütun hatalarını ilk denemede hatalar.md'ye yazma;
            # Text-to-SQL kendi kendini düzeltemezse (3 deneme sonunda) text_to_sql.py kritik hata olarak kaydeder.
            raise
        finally:
            try:
                conn.rollback()
            except Exception:
                pass
            conn.close()

    def get_dataset_stats(self) -> dict[str, Any]:
        """Veritabanındaki canlı satır sayılarını ve aylık minimum hareket istatistiklerini döndürür."""
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT version();")
                pg_version = cur.fetchone()[0].split(",")[0]

                cur.execute("SELECT COUNT(*) FROM urunler;")
                urun_sayisi = cur.fetchone()[0]

                cur.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE cari_tipi = 'Müşteri'), COUNT(*) FILTER (WHERE cari_tipi = 'Tedarikçi') FROM cariler;")
                cari_toplam, musteri_sayisi, tedarikci_sayisi = cur.fetchone()

                cur.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE satisci_mi = TRUE) FROM calisanlar;")
                calisan_sayisi, satisci_sayisi = cur.fetchone()

                cur.execute("SELECT COUNT(*), COALESCE(SUM(toplam_tutar) FILTER (WHERE islem_tipi = 'Satış'), 0), COALESCE(SUM(net_kar) FILTER (WHERE islem_tipi = 'Satış'), 0) FROM ticari_hareketler;")
                hareket_sayisi, toplam_satis_ciro, toplam_net_kar = cur.fetchone()

                cur.execute(
                    """
                    SELECT COALESCE(MIN(aylik_adet), 0), COALESCE(MAX(aylik_adet), 0), COUNT(*)
                    FROM (
                        SELECT yil, ay, COUNT(*) AS aylik_adet
                        FROM ticari_hareketler
                        GROUP BY yil, ay
                    ) t;
                    """
                )
                aylik_min_hareket, aylik_max_hareket, aktif_ay_sayisi = cur.fetchone()

                cur.execute("SELECT COUNT(*) FROM muhasebe_kayitlari;")
                muhasebe_sayisi = cur.fetchone()[0]

                cur.execute("SELECT COUNT(*), COALESCE(MIN(yil), 0), COALESCE(MAX(yil), 0) FROM satisci_performans;")
                perf_sayisi, min_yil, max_yil = cur.fetchone()

                return {
                    "pg_version": pg_version,
                    "uri": self.get_uri(),
                    "urun_sayisi": urun_sayisi,
                    "cari_sayisi": cari_toplam,
                    "musteri_sayisi": musteri_sayisi,
                    "tedarikci_sayisi": tedarikci_sayisi,
                    "calisan_sayisi": calisan_sayisi,
                    "satisci_sayisi": satisci_sayisi,
                    "ticari_hareket_sayisi": hareket_sayisi,
                    "aktif_ay_sayisi": aktif_ay_sayisi,
                    "aylik_min_hareket": aylik_min_hareket,
                    "aylik_max_hareket": aylik_max_hareket,
                    "toplam_satis_ciro": float(toplam_satis_ciro),
                    "toplam_net_kar": float(toplam_net_kar),
                    "muhasebe_kayit_sayisi": muhasebe_sayisi,
                    "performans_kayit_sayisi": perf_sayisi,
                    "performans_yillari": f"{min_yil}-{max_yil}" if min_yil else "-",
                }
        finally:
            conn.close()

    def get_detailed_schema_metadata(self) -> dict[str, Any]:
        """
        PostgreSQL information_schema üzerinden tüm tabloların sütunlarını,
        veri tiplerini, PK (Primary Key), FK (Foreign Key -> hedef_tablo.hedef_sutun),
        UNIQUE kısıtlarını, satır sayılarını ve tanımlı SQL VIEW listesini canlı döndürür.
        """
        self.init_schema()
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                # PK ve UNIQUE kısıtları
                cur.execute(
                    """
                    SELECT tc.table_name, kcu.column_name, tc.constraint_type
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu
                      ON tc.constraint_name = kcu.constraint_name
                     AND tc.table_schema = kcu.table_schema
                    WHERE tc.table_schema = 'public'
                      AND tc.constraint_type IN ('PRIMARY KEY', 'UNIQUE');
                    """
                )
                pk_set: set[tuple[str, str]] = set()
                uq_set: set[tuple[str, str]] = set()
                for t_name, c_name, c_type in cur.fetchall():
                    if c_type == "PRIMARY KEY":
                        pk_set.add((t_name, c_name))
                    elif c_type == "UNIQUE":
                        uq_set.add((t_name, c_name))

                # FK ilişkileri
                cur.execute(
                    """
                    SELECT
                        tc.table_name AS source_table,
                        kcu.column_name AS source_column,
                        ccu.table_name AS target_table,
                        ccu.column_name AS target_column,
                        tc.constraint_name
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu
                      ON tc.constraint_name = kcu.constraint_name
                     AND tc.table_schema = kcu.table_schema
                    JOIN information_schema.constraint_column_usage ccu
                      ON ccu.constraint_name = tc.constraint_name
                     AND ccu.table_schema = tc.table_schema
                    WHERE tc.table_schema = 'public'
                      AND tc.constraint_type = 'FOREIGN KEY'
                    ORDER BY tc.table_name, kcu.ordinal_position;
                    """
                )
                fk_map: dict[tuple[str, str], dict[str, str]] = {}
                relationships: list[dict[str, str]] = []
                for s_tbl, s_col, t_tbl, t_col, con_name in cur.fetchall():
                    fk_info = {
                        "source_table": s_tbl,
                        "source_column": s_col,
                        "target_table": t_tbl,
                        "target_column": t_col,
                        "constraint_name": con_name,
                    }
                    fk_map[(s_tbl, s_col)] = fk_info
                    relationships.append(fk_info)

                # Tablo ve View sütunları
                cur.execute(
                    """
                    SELECT
                        t.table_name,
                        t.table_type,
                        c.ordinal_position,
                        c.column_name,
                        c.data_type,
                        c.character_maximum_length,
                        c.numeric_precision,
                        c.numeric_scale,
                        c.is_nullable,
                        c.column_default
                    FROM information_schema.tables t
                    JOIN information_schema.columns c
                      ON c.table_schema = t.table_schema
                     AND c.table_name = t.table_name
                    WHERE t.table_schema = 'public'
                    ORDER BY t.table_type, t.table_name, c.ordinal_position;
                    """
                )
                raw_cols = cur.fetchall()

                table_order = [
                    "urunler",
                    "calisanlar",
                    "cariler",
                    "ticari_hareketler",
                    "muhasebe_kayitlari",
                    "satisci_performans",
                ]
                tables_dict: dict[str, dict[str, Any]] = {}
                views_dict: dict[str, dict[str, Any]] = {}

                for (
                    t_name,
                    t_type,
                    pos,
                    col_name,
                    d_type,
                    char_len,
                    num_prec,
                    num_scale,
                    is_null,
                    col_def,
                ) in raw_cols:
                    if d_type == "character varying" and char_len:
                        fmt_type = f"VARCHAR({char_len})"
                    elif d_type == "numeric" and num_prec is not None:
                        fmt_type = f"NUMERIC({num_prec},{num_scale or 0})"
                    else:
                        fmt_type = d_type.upper()

                    is_pk = (t_name, col_name) in pk_set
                    fk_ref = fk_map.get((t_name, col_name))
                    is_uq = (t_name, col_name) in uq_set

                    key_badge = []
                    if is_pk:
                        key_badge.append("🔑 PK")
                    if fk_ref:
                        key_badge.append(f"🔗 FK → {fk_ref['target_table']}.{fk_ref['target_column']}")
                    if is_uq and not is_pk:
                        key_badge.append("✨ UNIQUE")

                    col_entry = {
                        "position": pos,
                        "column_name": col_name,
                        "data_type": fmt_type,
                        "nullable": is_null == "YES",
                        "is_pk": is_pk,
                        "is_fk": fk_ref is not None,
                        "fk_target": f"{fk_ref['target_table']}.{fk_ref['target_column']}" if fk_ref else None,
                        "is_unique": is_uq,
                        "key_label": " | ".join(key_badge) if key_badge else "—",
                        "default": col_def,
                    }

                    target_bucket = views_dict if t_type == "VIEW" else tables_dict
                    if t_name not in target_bucket:
                        target_bucket[t_name] = {
                            "name": t_name,
                            "type": t_type,
                            "row_count": 0,
                            "columns": [],
                        }
                    target_bucket[t_name]["columns"].append(col_entry)

                # Tablo satır sayılarını ekle
                for tbl_name, tbl_obj in tables_dict.items():
                    cur.execute(f'SELECT COUNT(*) FROM "{tbl_name}";')
                    tbl_obj["row_count"] = cur.fetchone()[0]

                for vw_name, vw_obj in views_dict.items():
                    cur.execute(f'SELECT COUNT(*) FROM "{vw_name}";')
                    vw_obj["row_count"] = cur.fetchone()[0]

                ordered_tables = [tables_dict[k] for k in table_order if k in tables_dict] + [
                    v for k, v in tables_dict.items() if k not in table_order
                ]
                ordered_views = list(views_dict.values())

                return {
                    "tables": ordered_tables,
                    "views": ordered_views,
                    "relationships": relationships,
                }
        finally:
            conn.close()

    @staticmethod
    def get_schema_prompt() -> str:
        """Text-to-SQL LLM katmanı için net PostgreSQL tablo ve sütun sözlüğü."""
        return (
            "PostgreSQL Veritabanı Şeması (Şirket: Anadolu Kurumsal Teknoloji ve Ticaret A.Ş. — Para Birimi: TL):\n\n"
            "1. urunler (100 ticari ürün):\n"
            "   - urun_id (PK), urun_kodu ('URN-001'..'URN-100'), urun_adi, kategori "
            "('Bilgisayar ve Donanım', 'Ağ ve Sunucu Sistemleri', 'Ofis ve Kırtasiye Ekipmanları', "
            "'Kurumsal Yazılım ve Lisans', 'Depo ve Barkod Sistemleri'), birim,\n"
            "   - birim_alis_fiyati (NUMERIC), kar_marji_yuzde (NUMERIC), birim_satis_fiyati (NUMERIC), stok_miktari (INT), aktif (BOOL)\n\n"
            "2. calisanlar (25 çalışan — 12 tanesi satışçı):\n"
            "   - calisan_id (PK), sicil_no ('PER-001'..'PER-025'), ad, soyad, ad_soyad, tc_kimlik_no, dogum_tarihi (DATE),\n"
            "   - telefon, eposta, sehir, ev_adresi, departman ('Satış', 'Muhasebe ve Finans', 'Satın Alma', 'Depo ve Lojistik', 'İnsan Kaynakları', 'Bilgi İşlem', 'Yönetim'),\n"
            "   - gorev, satisci_mi (BOOL — satışçılar için TRUE), aylik_maas (NUMERIC), ise_giris_tarihi (DATE), aktif (BOOL)\n\n"
            "3. cariler (500 cari hesap — 420 'Müşteri', 80 'Tedarikçi'):\n"
            "   - cari_id (PK), cari_kodu ('CRI-0001'..'CRI-0500'), unvan, cari_tipi ('Müşteri' veya 'Tedarikçi'),\n"
            "   - yetkili_kisi, telefon, eposta, sehir, adres, vergi_no,\n"
            "   - toplam_borc (NUMERIC), toplam_alacak (NUMERIC), guncel_bakiye (NUMERIC — pozitifse şirketin alacağı, negatifse borcu)\n\n"
            "4. ticari_hareketler (2026 yılı 12 ay boyunca her ay >=1.050 alış/satış hareketi, toplam ~13.500+ kayıt):\n"
            "   - hareket_id (PK), fatura_no, islem_tarihi (DATE), yil (INT, 2026), ay (INT, 1..12),\n"
            "   - islem_tipi ('Alış' veya 'Satış'), urun_id (FK -> urunler), cari_id (FK -> cariler), calisan_id (FK -> calisanlar),\n"
            "   - miktar (INT), birim_alis_maliyeti (NUMERIC), birim_islem_fiyati (NUMERIC), kar_orani_yuzde (NUMERIC),\n"
            "   - toplam_tutar (NUMERIC), net_kar (NUMERIC — Satış işlemlerinde elde edilen kâr), odeme_yontemi\n\n"
            "5. muhasebe_kayitlari (Basit muhasebe fişleri: gelir, mal alış maliyeti, tahsilat, tedarikçi ödemesi, maaş ve kira/operasyon giderleri):\n"
            "   - kayit_id (PK), fis_no, kayit_tarihi (DATE), yil (INT), ay (INT), hesap_kodu ('102','120','153','320','600','760','770'),\n"
            "   - hesap_adi, kategori ('Satış Geliri', 'Mal Alış Maliyeti', 'Müşteri Tahsilatı', 'Tedarikçi Ödemesi', 'Maaş Gideri', 'Operasyonel Gider'),\n"
            "   - cari_id (FK NULL), calisan_id (FK NULL), borc (NUMERIC), alacak (NUMERIC), tutar (NUMERIC), aciklama\n\n"
            "6. satisci_performans (12 satışçının son 5 yıllık [2022, 2023, 2024, 2025, 2026] yıllık performans özeti — 60 kayıt):\n"
            "   - performans_id (PK), calisan_id (FK -> calisanlar), yil (INT: 2022..2026),\n"
            "   - toplam_satis_islemi (INT), satilan_urun_adedi (INT), yillik_hedef_ciro (NUMERIC), gerceklesen_ciro (NUMERIC),\n"
            "   - kazandirilan_net_kar (NUMERIC), hedef_basari_orani_yuzde (NUMERIC), musteri_memnuniyet_puani (NUMERIC),\n"
            "   - kazanilan_prim (NUMERIC), performans_derecesi ('Üstün Başarı', 'Hedef Üstü', 'Başarılı', 'Gelişim Bekleniyor')\n"
        )

    def close(self) -> None:
        with self._lock:
            if self._embedded_server is not None:
                try:
                    self._embedded_server.cleanup()
                except Exception:
                    pass
                self._embedded_server = None
            self._active_uri = None


company_db = CompanyPostgresDB()
