"""
PostgreSQL kurumsal ticari şirket veri setini başlatan ve doğrulayan CLI aracı.

Kullanım:
    python seed_company_db.py
    python seed_company_db.py --reset
"""

import sys
from app.db.postgres import company_db


def main() -> int:
    force_reset = "--reset" in sys.argv
    print("=" * 72)
    print("🗄️  POSTGRESQL KURUMSAL ŞİRKET VERİ SETİ KURULUMU")
    print("=" * 72)

    try:
        stats = company_db.ensure_initialized_and_seeded(force_reseed=force_reset)
        print(f"✅ PostgreSQL Motoru : {stats['pg_version']}")
        print(f"🔗 Bağlantı URI      : {stats['uri']}")
        print("-" * 72)
        print(f"📦 Ürün Sayısı       : {stats['urun_sayisi']} farklı ürün (alış + kâr marjı + satış)")
        print(
            f"🏢 Cari Hesap Sayısı : {stats['cari_sayisi']} cari "
            f"({stats['musteri_sayisi']} Müşteri, {stats['tedarikci_sayisi']} Tedarikçi)"
        )
        print(
            f"👥 Çalışan Sayısı    : {stats['calisan_sayisi']} çalışan "
            f"({stats['satisci_sayisi']} Satışçı + {stats['calisan_sayisi'] - stats['satisci_sayisi']} Diğer Görev)"
        )
        print(
            f"📈 Ticari Hareketler : {stats['ticari_hareket_sayisi']:,} adet "
            f"({stats['aktif_ay_sayisi']} ay, aylık min: {stats['aylik_min_hareket']}, max: {stats['aylik_max_hareket']})"
        )
        print(f"💰 Toplam Satış Ciro : {stats['toplam_satis_ciro']:,.2f} TL")
        print(f"💵 Toplam Net Kâr    : {stats['toplam_net_kar']:,.2f} TL")
        print(f"📒 Muhasebe Fişleri  : {stats['muhasebe_kayit_sayisi']:,} kayıt")
        print(
            f"🏆 Satışçı Performans: {stats['performans_kayit_sayisi']} kayıt "
            f"(Yıllar: {stats['performans_yillari']})"
        )
        print("=" * 72)
        return 0
    finally:
        company_db.close()


if __name__ == "__main__":
    raise SystemExit(main())
