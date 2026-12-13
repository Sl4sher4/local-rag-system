import re
from typing import Any, Optional

import altair as alt
import pandas as pd

_ID_COL_RE = re.compile(r"(?:^id$|_id$|^vergi_no$|^tc_kimlik|^telefon$)", flags=re.IGNORECASE)
_TIME_COL_NAMES = {"yil", "yıl", "year", "ay", "month", "tarih", "islem_tarihi", "kayit_tarihi", "donem", "dönem"}
_PREFERRED_LABEL_COLS = (
    "donem",
    "yil",
    "ay",
    "islem_tarihi",
    "ad_soyad",
    "satisci_adi",
    "ilgili_personel",
    "urun_adi",
    "kategori",
    "unvan",
    "cari_unvan",
    "sehir",
    "departman",
    "hesap_adi",
)

_TURKISH_LABELS = {
    "yil": "Yıl",
    "ay": "Ay",
    "donem": "Dönem",
    "ad_soyad": "Çalışan / Satışçı",
    "satisci_adi": "Satış Temsilcisi",
    "urun_adi": "Ürün Adı",
    "kategori": "Kategori",
    "unvan": "Cari Ünvan",
    "sehir": "Şehir",
    "departman": "Departman",
    "gerceklesen_ciro": "Gerçekleşen Ciro (TL)",
    "yillik_hedef_ciro": "Yıllık Hedef Ciro (TL)",
    "kazanilan_prim": "Kazanılan Prim (TL)",
    "kazandirilan_net_kar": "Kazandırılan Net Kâr (TL)",
    "net_kar": "Net Kâr (TL)",
    "toplam_net_kar": "Toplam Net Kâr (TL)",
    "toplam_tutar": "Toplam Tutar (TL)",
    "toplam_satis_cirosu": "Toplam Satış Cirosu (TL)",
    "toplam_alis_tutari": "Toplam Alış Tutarı (TL)",
    "aylik_maas": "Aylık Maaş (TL)",
    "birim_satis_fiyati": "Birim Satış Fiyatı (TL)",
    "birim_alis_fiyati": "Birim Alış Fiyatı (TL)",
    "kar_marji_yuzde": "Kâr Marjı (%)",
    "hedef_basari_orani_yuzde": "Hedef Başarı Oranı (%)",
    "stok_miktari": "Stok Miktarı",
    "miktar": "Miktar",
}


def humanize_column_name(col: str) -> str:
    key = (col or "").strip().lower()
    if key in _TURKISH_LABELS:
        return _TURKISH_LABELS[key]
    return col.replace("_", " ").title()


def prepare_bi_dataframe_and_spec(rows: list[dict[str, Any]], question: str = "") -> Optional[dict[str, Any]]:
    """
    PostgreSQL Text-to-SQL sonuç satırlarını analiz eder; görselleştirmeye uygunsa
    temizlenmiş DataFrame, X ekseni (boyut), sayısal metrik sütunları, önerilen grafik türü
    ve otomatik KPI özetlerini döndürür.
    """
    if not rows or len(rows) < 2:
        return None

    df = pd.DataFrame(rows).copy()
    if df.empty or len(df.columns) < 2:
        return None

    lower_map = {c.lower(): c for c in df.columns}
    # Hem yıl hem ay sütunu varsa kronolojik 'donem' (2026-01) sütunu sentezle
    if "yil" in lower_map and "ay" in lower_map and "donem" not in lower_map:
        y_col, m_col = lower_map["yil"], lower_map["ay"]
        try:
            df["donem"] = (
                df[y_col].astype(int).astype(str)
                + "-"
                + df[m_col].astype(int).astype(str).str.zfill(2)
            )
            lower_map["donem"] = "donem"
        except Exception:
            pass

    # Sayısal metrik adaylarını bul (ID, yıl, ay hariç)
    metric_cols: list[str] = []
    fallback_numeric: list[str] = []
    for col in df.columns:
        c_low = col.lower()
        if c_low == "donem":
            continue
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().sum() >= max(2, int(len(df) * 0.7)):
            df[col] = coerced
            if c_low in ("yil", "yıl", "year", "ay", "month"):
                continue
            if _ID_COL_RE.search(c_low):
                fallback_numeric.append(col)
            else:
                metric_cols.append(col)

    if not metric_cols:
        metric_cols = fallback_numeric
    if not metric_cols:
        return None

    # X ekseni (Boyut / Etiket) sütununu seç
    x_col: Optional[str] = None
    for pref in _PREFERRED_LABEL_COLS:
        if pref in lower_map and lower_map[pref] not in metric_cols:
            x_col = lower_map[pref]
            break

    if x_col is None:
        non_metrics = [c for c in df.columns if c not in metric_cols]
        if non_metrics:
            x_col = non_metrics[0]
        else:
            return None

    is_time_series = x_col.lower() in _TIME_COL_NAMES
    if is_time_series:
        df = df.sort_values(by=x_col, ascending=True).reset_index(drop=True)

    primary_metric = metric_cols[0]
    q_low = (question or "").lower()
    if any(k in q_low for k in ("pasta", "dağılım", "pay", "oran")) and len(df) <= 10 and (df[primary_metric] >= 0).all():
        recommended_type = "donut"
    elif is_time_series:
        recommended_type = "line"
    else:
        recommended_type = "bar"

    series = df[primary_metric].dropna()
    total_val = float(series.sum()) if not series.empty else 0.0
    avg_val = float(series.mean()) if not series.empty else 0.0
    max_idx = series.idxmax() if not series.empty else 0
    top_label = str(df.loc[max_idx, x_col]) if not df.empty else "-"
    top_val = float(df.loc[max_idx, primary_metric]) if not df.empty else 0.0

    can_donut = bool(len(df) <= 12 and (df[primary_metric].fillna(0) >= 0).all() and total_val > 0)

    return {
        "df": df,
        "x_col": x_col,
        "x_label": humanize_column_name(x_col),
        "metric_cols": metric_cols,
        "primary_metric": primary_metric,
        "is_time_series": is_time_series,
        "recommended_type": recommended_type,
        "can_donut": can_donut,
        "kpis": {
            "metric_label": humanize_column_name(primary_metric),
            "total": round(total_val, 2),
            "average": round(avg_val, 2),
            "top_label": top_label,
            "top_value": round(top_val, 2),
            "row_count": len(df),
        },
    }


def build_altair_bi_chart(
    spec: dict[str, Any],
    chart_type: Optional[str] = None,
    selected_metrics: Optional[list[str]] = None,
) -> alt.Chart:
    """
    Hazırlanan BI spesifikasyonundan etkileşimli (hover tooltip destekli) Altair grafiği üretir.
    chart_type: 'bar' | 'line' | 'donut'
    """
    df: pd.DataFrame = spec["df"].copy()
    x_col: str = spec["x_col"]
    x_label: str = spec["x_label"]
    is_ts: bool = spec["is_time_series"]

    metrics = [m for m in (selected_metrics or [spec["primary_metric"]]) if m in spec["metric_cols"]]
    if not metrics:
        metrics = [spec["primary_metric"]]

    c_type = (chart_type or spec["recommended_type"]).lower()
    df[x_col] = df[x_col].astype(str)
    plot_df = df.head(30).copy()

    # 1) Oransal Dağılım (Donut) Grafiği
    if c_type == "donut":
        m_col = metrics[0]
        m_lbl = humanize_column_name(m_col)
        total = float(plot_df[m_col].sum()) or 1.0
        plot_df["_pay_yuzde"] = (plot_df[m_col] / total * 100.0).round(2)
        return (
            alt.Chart(plot_df)
            .mark_arc(innerRadius=58, cornerRadius=4)
            .encode(
                theta=alt.Theta(field=m_col, type="quantitative"),
                color=alt.Color(field=x_col, type="nominal", title=x_label),
                tooltip=[
                    alt.Tooltip(field=x_col, type="nominal", title=x_label),
                    alt.Tooltip(field=m_col, type="quantitative", title=m_lbl, format=",.2f"),
                    alt.Tooltip(field="_pay_yuzde", type="quantitative", title="Pay (%)", format=".1f"),
                ],
            )
            .properties(height=320)
        )

    # 2) Çoklu Metrik Karşılaştırması (Long-form Grouped Bar veya Multi-Line)
    if len(metrics) > 1:
        melted = plot_df[[x_col, *metrics]].melt(id_vars=[x_col], value_vars=metrics, var_name="Metrik_Kod", value_name="Deger")
        melted["Metrik"] = melted["Metrik_Kod"].map(humanize_column_name)
        x_enc = alt.X(f"{x_col}:N", title=x_label, sort=None if is_ts else "-y")
        tooltips = [
            alt.Tooltip(f"{x_col}:N", title=x_label),
            alt.Tooltip("Metrik:N", title="Gösterge"),
            alt.Tooltip("Deger:Q", title="Değer", format=",.2f"),
        ]
        if c_type == "line":
            return (
                alt.Chart(melted)
                .mark_line(point=alt.OverlayMarkDef(size=65, filled=True), strokeWidth=3)
                .encode(
                    x=x_enc,
                    y=alt.Y("Deger:Q", title="Değer"),
                    color=alt.Color("Metrik:N", title="Gösterge"),
                    tooltip=tooltips,
                )
                .properties(height=330)
            )
        return (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=x_enc,
                xOffset="Metrik:N",
                y=alt.Y("Deger:Q", title="Değer"),
                color=alt.Color("Metrik:N", title="Gösterge"),
                tooltip=tooltips,
            )
            .properties(height=330)
        )

    # 3) Tekli Metrik (Çizgi Trend veya Sıralı Sütun Grafiği)
    m_col = metrics[0]
    m_lbl = humanize_column_name(m_col)
    tooltips = [
        alt.Tooltip(f"{x_col}:N", title=x_label),
        alt.Tooltip(f"{m_col}:Q", title=m_lbl, format=",.2f"),
    ]
    x_sort = None if is_ts else "-y"

    if c_type == "line":
        base = alt.Chart(plot_df).encode(
            x=alt.X(f"{x_col}:N", title=x_label, sort=x_sort),
            y=alt.Y(f"{m_col}:Q", title=m_lbl),
            tooltip=tooltips,
        )
        area = base.mark_area(opacity=0.16, color="#0284c7")
        line = base.mark_line(point=alt.OverlayMarkDef(size=70, filled=True, color="#0284c7"), strokeWidth=3, color="#0284c7")
        return (area + line).properties(height=320)

    # Uzun kategorik etiketlerde (>8 satır) yatay sütun daha okunaklıdır
    if not is_ts and len(plot_df) > 8:
        return (
            alt.Chart(plot_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#0284c7")
            .encode(
                y=alt.Y(f"{x_col}:N", title=x_label, sort="-x"),
                x=alt.X(f"{m_col}:Q", title=m_lbl),
                tooltip=tooltips,
            )
            .properties(height=max(300, len(plot_df) * 24))
        )

    return (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#0284c7")
        .encode(
            x=alt.X(f"{x_col}:N", title=x_label, sort=x_sort),
            y=alt.Y(f"{m_col}:Q", title=m_lbl),
            tooltip=tooltips,
        )
        .properties(height=320)
    )
