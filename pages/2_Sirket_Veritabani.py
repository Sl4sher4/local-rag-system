import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

from app.db.postgres import company_db
from app.ui_notifier import render_cross_page_job_watcher

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Şirket Veritabanı (PostgreSQL) — Tablo & PK/FK Görünümleri", page_icon="🗄️", layout="wide")

nav_c1, nav_c2 = st.columns([1, 1])
with nav_c1:
    st.page_link("ui.py", label="⬅️ RAG Boru Hattı Ana Sayfasına Dön", icon="🔍")
with nav_c2:
    st.page_link("pages/1_Mayin_Tarlasi.py", label="💣 Mayın Tarlası Mola Sayfası", icon="💣")

render_cross_page_job_watcher(API_URL)

st.title("🗄️ PostgreSQL Kurumsal Şirket Veritabanı — Tablo, PK/FK & View Görünümleri")
st.caption(
    "Anadolu Kurumsal Teknoloji ve Ticaret A.Ş. veritabanının canlı tablo şemaları, "
    "Birincil Anahtar (🔑 PK), Yabancı Anahtar (🔗 FK) bağlantıları, hazır SQL View'ları ve canlı kayıtları."
)


def fetch_schema_details() -> dict:
    try:
        res = requests.get(f"{API_URL}/db/schema-details", timeout=15)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    stats = company_db.ensure_initialized_and_seeded()
    details = company_db.get_detailed_schema_metadata()
    return {"status": "ready", "stats": stats, **details}


def run_readonly_sql(sql: str, max_rows: int = 100) -> dict:
    try:
        res = requests.post(
            f"{API_URL}/db/readonly-query",
            json={"sql": sql, "max_rows": max_rows},
            timeout=20,
        )
        if res.status_code == 200:
            return {"ok": True, **res.json()}
        if res.status_code in (400, 422):
            return {"ok": False, "error": res.json().get("detail", res.text)}
    except Exception:
        pass

    try:
        out = company_db.execute_readonly_query(sql, max_rows=max_rows)
        return {"ok": True, **out}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


schema_data = fetch_schema_details()
stats = schema_data["stats"]
tables = schema_data["tables"]
views = schema_data["views"]
relationships = schema_data["relationships"]

# Üst Özet Metrik Kartları
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("📦 Ürünler", f"{stats['urun_sayisi']}")
m2.metric("🏢 Cariler", f"{stats['cari_sayisi']}", f"{stats['musteri_sayisi']} Müşteri / {stats['tedarikci_sayisi']} Ted.")
m3.metric("👥 Çalışanlar", f"{stats['calisan_sayisi']}", f"{stats['satisci_sayisi']} Satışçı")
m4.metric("📈 Ticari Hareket", f"{stats['ticari_hareket_sayisi']:,}", f"Min {stats['aylik_min_hareket']}/ay")
m5.metric("📒 Muhasebe Fişi", f"{stats['muhasebe_kayit_sayisi']:,}")
m6.metric("🏆 Satışçı Performans", f"{stats['performans_kayit_sayisi']}", stats["performans_yillari"])

tab_er, tab_tables, tab_views, tab_sql = st.tabs(
    [
        "🕸️ 1. ER Diyagramı & PK/FK İlişki Haritası",
        "📋 2. Tablo Tablo Şema (PK/FK) & Canlı Veriler (6 Tablo)",
        "👁️ 3. Hazır PostgreSQL View'ları (4 Birleşik Görünüm)",
        "💻 4. Canlı Salt-Okunur SQL Konsolu",
    ]
)

ER_SVG_HTML = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; padding: 10px; background: #0e1117; color: #e6edf3; }
  .er-wrap {
    background: #141923; border: 1px solid #283246; border-radius: 14px;
    padding: 16px; overflow-x: auto;
  }
  svg { display: block; margin: 0 auto; min-width: 980px; }
  .tbl-box { fill: #1b2230; stroke: #3b4963; stroke-width: 1.6; rx: 10; }
  .tbl-hdr-dim { fill: #1e3a5f; }
  .tbl-hdr-fact { fill: #3b224c; }
  .tbl-title { fill: #ffffff; font-weight: 700; font-size: 14px; }
  .col-txt { fill: #cbd5e1; font-size: 12px; font-family: Consolas, monospace; }
  .pk-txt { fill: #fbbf24; font-weight: 700; font-size: 12px; font-family: Consolas, monospace; }
  .fk-txt { fill: #38bdf8; font-weight: 700; font-size: 12px; font-family: Consolas, monospace; }
  .edge { stroke: #38bdf8; stroke-width: 2; fill: none; stroke-dasharray: 5 3; }
  .edge-lbl { fill: #93c5fd; font-size: 11px; font-weight: 600; }
</style>
</head>
<body>
<div class="er-wrap">
<svg width="1020" height="540" viewBox="0 0 1020 540">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
    </marker>
  </defs>

  <!-- FK Bağlantı Çizgileri -->
  <!-- ticari_hareketler.urun_id -> urunler.urun_id -->
  <path class="edge" d="M 380 120 C 310 120, 300 95, 255 95" marker-end="url(#arrow)" />
  <text class="edge-lbl" x="285" y="88">N : 1 (urun_id)</text>

  <!-- ticari_hareketler.cari_id -> cariler.cari_id -->
  <path class="edge" d="M 380 145 C 310 145, 310 275, 255 275" marker-end="url(#arrow)" />
  <text class="edge-lbl" x="275" y="218">N : 1 (cari_id)</text>

  <!-- ticari_hareketler.calisan_id -> calisanlar.calisan_id -->
  <path class="edge" d="M 380 170 C 330 170, 325 435, 255 435" marker-end="url(#arrow)" />

  <!-- muhasebe_kayitlari.cari_id -> cariler.cari_id -->
  <path class="edge" d="M 720 135 C 675 135, 675 265, 255 265" marker-end="url(#arrow)" opacity="0.55" />

  <!-- muhasebe_kayitlari.calisan_id -> calisanlar.calisan_id -->
  <path class="edge" d="M 720 160 C 690 160, 690 420, 255 420" marker-end="url(#arrow)" opacity="0.55" />

  <!-- satisci_performans.calisan_id -> calisanlar.calisan_id -->
  <path class="edge" d="M 520 435 L 255 435" marker-end="url(#arrow)" />
  <text class="edge-lbl" x="355" y="425">N : 1 (calisan_id — 5 Yıl)</text>

  <!-- 1. URUNLER (Sol Üst) -->
  <rect class="tbl-box" x="20" y="20" width="235" height="155" />
  <rect class="tbl-hdr-dim" x="21" y="21" width="233" height="30" rx="9" />
  <text class="tbl-title" x="34" y="41">📦 urunler (100 Kayıt)</text>
  <text class="pk-txt" x="34" y="68">🔑 PK  urun_id (SERIAL)</text>
  <text class="col-txt" x="34" y="88">✨ UQ  urun_kodu (URN-001..)</text>
  <text class="col-txt" x="34" y="108">       urun_adi, kategori</text>
  <text class="col-txt" x="34" y="128">       birim_alis_fiyati</text>
  <text class="col-txt" x="34" y="148">       kar_marji_yuzde, birim_satis_fiyati</text>

  <!-- 2. CARILER (Sol Orta) -->
  <rect class="tbl-box" x="20" y="200" width="235" height="160" />
  <rect class="tbl-hdr-dim" x="21" y="201" width="233" height="30" rx="9" />
  <text class="tbl-title" x="34" y="221">🏢 cariler (500 Kayıt)</text>
  <text class="pk-txt" x="34" y="248">🔑 PK  cari_id (SERIAL)</text>
  <text class="col-txt" x="34" y="268">✨ UQ  cari_kodu (CRI-0001..)</text>
  <text class="col-txt" x="34" y="288">       unvan, cari_tipi (Müşt./Ted.)</text>
  <text class="col-txt" x="34" y="308">       yetkili_kisi, sehir, adres</text>
  <text class="col-txt" x="34" y="328">       toplam_borc, toplam_alacak</text>
  <text class="col-txt" x="34" y="348">       guncel_bakiye</text>

  <!-- 3. CALISANLAR (Sol Alt) -->
  <rect class="tbl-box" x="20" y="380" width="235" height="145" />
  <rect class="tbl-hdr-dim" x="21" y="381" width="233" height="30" rx="9" />
  <text class="tbl-title" x="34" y="401">👥 calisanlar (25 Kayıt)</text>
  <text class="pk-txt" x="34" y="428">🔑 PK  calisan_id (SERIAL)</text>
  <text class="col-txt" x="34" y="448">✨ UQ  sicil_no, tc_kimlik_no</text>
  <text class="col-txt" x="34" y="468">       ad_soyad, departman, gorev</text>
  <text class="col-txt" x="34" y="488">       satisci_mi (12 TRUE), aylik_maas</text>
  <text class="col-txt" x="34" y="508">       telefon, sehir, ev_adresi</text>

  <!-- 4. TICARI_HAREKETLER (Orta Üst — Ana Hareket Tablosu) -->
  <rect class="tbl-box" x="380" y="25" width="300" height="235" />
  <rect class="tbl-hdr-fact" x="381" y="26" width="298" height="32" rx="9" />
  <text class="tbl-title" x="395" y="47">📈 ticari_hareketler (13.656 Kayıt)</text>
  <text class="pk-txt" x="395" y="74">🔑 PK  hareket_id (SERIAL)</text>
  <text class="col-txt" x="395" y="95">✨ UQ  fatura_no, islem_tarihi (yil, ay)</text>
  <text class="fk-txt" x="395" y="118">🔗 FK  urun_id    → urunler.urun_id</text>
  <text class="fk-txt" x="395" y="140">🔗 FK  cari_id    → cariler.cari_id</text>
  <text class="fk-txt" x="395" y="162">🔗 FK  calisan_id → calisanlar.calisan_id</text>
  <text class="col-txt" x="395" y="185">       islem_tipi ('Alış' / 'Satış'), miktar</text>
  <text class="col-txt" x="395" y="206">       birim_alis_maliyeti, birim_islem_fiyati</text>
  <text class="col-txt" x="395" y="227">       kar_orani_yuzde, toplam_tutar, net_kar</text>

  <!-- 5. MUHASEBE_KAYITLARI (Sağ Üst) -->
  <rect class="tbl-box" x="720" y="25" width="280" height="215" />
  <rect class="tbl-hdr-fact" x="721" y="26" width="278" height="32" rx="9" />
  <text class="tbl-title" x="734" y="47">📒 muhasebe_kayitlari (11.276)</text>
  <text class="pk-txt" x="734" y="74">🔑 PK  kayit_id (SERIAL)</text>
  <text class="col-txt" x="734" y="95">       fis_no, kayit_tarihi (yil, ay)</text>
  <text class="col-txt" x="734" y="116">       hesap_kodu ('102','153','600','770'..)</text>
  <text class="fk-txt" x="734" y="138">🔗 FK  cari_id    → cariler.cari_id (NULL)</text>
  <text class="fk-txt" x="734" y="160">🔗 FK  calisan_id → calisanlar.calisan_id</text>
  <text class="col-txt" x="734" y="182">       kategori, borc, alacak, tutar</text>
  <text class="col-txt" x="734" y="203">       aciklama</text>

  <!-- 6. SATISCI_PERFORMANS (Orta-Sağ Alt) -->
  <rect class="tbl-box" x="520" y="340" width="350" height="185" />
  <rect class="tbl-hdr-fact" x="521" y="341" width="348" height="32" rx="9" />
  <text class="tbl-title" x="535" y="362">🏆 satisci_performans (60 Kayıt | 2022–2026)</text>
  <text class="pk-txt" x="535" y="389">🔑 PK  performans_id (SERIAL)</text>
  <text class="fk-txt" x="535" y="411">🔗 FK  calisan_id → calisanlar.calisan_id</text>
  <text class="col-txt" x="535" y="432">✨ UQ  (calisan_id, yil) [2022..2026]</text>
  <text class="col-txt" x="535" y="453">       toplam_satis_islemi, satilan_urun_adedi</text>
  <text class="col-txt" x="535" y="474">       yillik_hedef_ciro, gerceklesen_ciro</text>
  <text class="col-txt" x="535" y="495">       kazandirilan_net_kar, kazanilan_prim, derece</text>
</svg>
</div>
</body>
</html>
"""

with tab_er:
    st.subheader("🕸️ Varlık-İlişki (ER) Şeması — Tüm PK ve FK Bağlantıları")
    components.html(ER_SVG_HTML, height=575, scrolling=True)

    st.markdown("#### 🔗 Tanımlı Yabancı Anahtar (Foreign Key) Kısıtları (`information_schema`)")
    fk_df = pd.DataFrame(
        [
            {
                "Kaynak Tablo": r["source_table"],
                "FK Sütunu": f"🔗 {r['source_column']}",
                "Hedef Ana Tablo": r["target_table"],
                "Hedef PK Sütunu": f"🔑 {r['target_column']}",
                "PostgreSQL Kısıt Adı": r["constraint_name"],
            }
            for r in relationships
        ]
    )
    st.dataframe(fk_df, use_container_width=True, hide_index=True)

with tab_tables:
    st.subheader("📋 6 Ana Tablonun Sütun Yapısı (PK / FK / Veri Tipi) ve Canlı Kayıtları")
    table_names = [t["name"] for t in tables]
    sel_col1, sel_col2 = st.columns([2, 1])
    with sel_col1:
        selected_tbl_name = st.selectbox(
            "İncelenecek Tabloyu Seçin:",
            table_names,
            format_func=lambda n: f"{n} ({next(t['row_count'] for t in tables if t['name'] == n):,} satır)",
        )
    with sel_col2:
        row_limit = st.selectbox("Gösterilecek Örnek Satır Sayısı:", [20, 50, 100, 200], index=1)

    active_tbl = next(t for t in tables if t["name"] == selected_tbl_name)

    st.markdown(f"##### 🧱 `{selected_tbl_name}` Tablo Şeması (`{len(active_tbl['columns'])}` Sütun)")
    cols_df = pd.DataFrame(
        [
            {
                "#": c["position"],
                "Sütun Adı": c["column_name"],
                "Anahtar / Kısıt (PK / FK)": c["key_label"],
                "Veri Tipi": c["data_type"],
                "Boş Geçilebilir (NULL)": "Evet" if c["nullable"] else "Hayır (NOT NULL)",
            }
            for c in active_tbl["columns"]
        ]
    )
    st.dataframe(cols_df, use_container_width=True, hide_index=True)

    st.markdown(f"##### 📊 `{selected_tbl_name}` Canlı Tablo Görünümü (İlk `{row_limit}` Kayıt)")
    sample_res = run_readonly_sql(f'SELECT * FROM "{selected_tbl_name}" LIMIT {int(row_limit)}', max_rows=int(row_limit))
    if sample_res.get("ok"):
        st.dataframe(pd.DataFrame(sample_res["rows"]), use_container_width=True, hide_index=True)
    else:
        st.error(sample_res.get("error"))

with tab_views:
    st.subheader("👁️ Hazır PostgreSQL Birleşik Görünümleri (`SQL VIEW`)")
    st.caption("PK ve FK tablolarını otomatik `JOIN` eden hazır veritabanı görünümleri:")
    if views:
        view_names = [v["name"] for v in views]
        selected_vw = st.selectbox(
            "İncelenecek PostgreSQL View Seçin:",
            view_names,
            format_func=lambda n: f"{n} ({next(v['row_count'] for v in views if v['name'] == n):,} birleşik satır)",
        )
        vw_res = run_readonly_sql(f'SELECT * FROM "{selected_vw}" LIMIT 50', max_rows=50)
        if vw_res.get("ok"):
            st.code(f"SELECT * FROM {selected_vw} LIMIT 50;", language="sql")
            st.dataframe(pd.DataFrame(vw_res["rows"]), use_container_width=True, hide_index=True)
        else:
            st.error(vw_res.get("error"))

with tab_sql:
    st.subheader("💻 Canlı Salt-Okunur PostgreSQL Sorgu Konsolu")
    preset_queries = {
        "1) 2026'da En Çok Net Kâr Kazandıran Satışçılar (JOIN: ticari_hareketler ⋈ calisanlar)": (
            "SELECT cl.sicil_no, cl.ad_soyad, cl.gorev, cl.aylik_maas,\n"
            "       COUNT(th.hareket_id) AS satis_sayisi,\n"
            "       ROUND(SUM(th.toplam_tutar), 2) AS toplam_ciro_tl,\n"
            "       ROUND(SUM(th.net_kar), 2) AS toplam_net_kar_tl\n"
            "FROM ticari_hareketler th\n"
            "JOIN calisanlar cl ON cl.calisan_id = th.calisan_id\n"
            "WHERE th.islem_tipi = 'Satış'\n"
            "GROUP BY cl.calisan_id, cl.sicil_no, cl.ad_soyad, cl.gorev, cl.aylik_maas\n"
            "ORDER BY toplam_net_kar_tl DESC;"
        ),
        "2) Aylık Hareket, Alış Maliyeti, Satış Cirosu ve Net Kâr Özeti (12 Ay >= 1.000 Kontrolü)": (
            "SELECT * FROM vw_aylik_ticari_ozet;"
        ),
        "3) Satışçıların Son 5 Yıllık (2022-2026) Toplam Ciro ve Prim Sıralaması": (
            "SELECT satisci_adi, gorev, sehir,\n"
            "       ROUND(SUM(gerceklesen_ciro), 2) AS bes_yillik_ciro,\n"
            "       ROUND(SUM(kazandirilan_net_kar), 2) AS bes_yillik_kar,\n"
            "       ROUND(AVG(hedef_basari_orani_yuzde), 2) AS ort_hedef_basari_yuzde,\n"
            "       ROUND(SUM(kazanilan_prim), 2) AS toplam_prim_tl\n"
            "FROM vw_satisci_5_yillik_performans\n"
            "GROUP BY calisan_id, satisci_adi, gorev, sehir\n"
            "ORDER BY bes_yillik_kar DESC;"
        ),
        "4) En Yüksek Kâr Marjlı 15 Ürün ve Satış Performansı": (
            "SELECT u.urun_kodu, u.urun_adi, u.kategori,\n"
            "       u.birim_alis_fiyati, u.kar_marji_yuzde, u.birim_satis_fiyati,\n"
            "       COALESCE(SUM(th.miktar) FILTER (WHERE th.islem_tipi = 'Satış'), 0) AS satilan_adet,\n"
            "       COALESCE(ROUND(SUM(th.net_kar) FILTER (WHERE th.islem_tipi = 'Satış'), 2), 0) AS elde_edilen_kar\n"
            "FROM urunler u\n"
            "LEFT JOIN ticari_hareketler th ON th.urun_id = u.urun_id\n"
            "GROUP BY u.urun_id\n"
            "ORDER BY elde_edilen_kar DESC\n"
            "LIMIT 15;"
        ),
        "5) Muhasebe Hesap Kategorilerine Göre 2026 Gelir ve Gider Dağılımı": (
            "SELECT hesap_kodu, kategori, COUNT(*) AS fis_sayisi,\n"
            "       ROUND(SUM(borc), 2) AS toplam_borc,\n"
            "       ROUND(SUM(alacak), 2) AS toplam_alacak,\n"
            "       ROUND(SUM(tutar), 2) AS toplam_hacim\n"
            "FROM muhasebe_kayitlari\n"
            "GROUP BY hesap_kodu, kategori\n"
            "ORDER BY toplam_hacim DESC;"
        ),
    }
    chosen_preset = st.selectbox("Hazır Örnek Sorgu Seç:", list(preset_queries.keys()))
    sql_input = st.text_area("SQL Sorgusu (Yalnızca Salt-Okunur SELECT):", value=preset_queries[chosen_preset], height=160)
    if st.button("▶️ PostgreSQL'de Çalıştır", type="primary"):
        q_res = run_readonly_sql(sql_input, max_rows=100)
        if q_res.get("ok"):
            st.success(f"✅ Sorgu çalıştı — `{q_res['row_count']}` satır döndü.")
            st.dataframe(pd.DataFrame(q_res["rows"]), use_container_width=True, hide_index=True)
        else:
            st.error(f"⛔ {q_res.get('error')}")
