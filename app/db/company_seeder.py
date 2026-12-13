import calendar
import datetime
import random
from typing import Any

from app.db.postgres import CompanyPostgresDB

_PRODUCT_CATALOG: list[tuple[str, str, list[tuple[str, float, float]]]] = [
    (
        "Bilgisayar ve Donanım",
        "Adet",
        [
            ("Kurumsal İş İstasyonu Dizüstü 16GB/512GB", 24500.0, 22.0),
            ("Üst Segment Ultrabook i7 32GB/1TB", 38200.0, 24.0),
            ("Masaüstü Ofis Bilgisayarı i5 16GB", 16800.0, 25.0),
            ("Mini PC Kurumsal Terminal 8GB/256GB", 11200.0, 28.0),
            ("27 İnç IPS QHD Kurumsal Monitör", 6400.0, 30.0),
            ("24 İnç FHD Ergonomik Ofis Monitörü", 3950.0, 29.0),
            ("34 İnç UltraWide Tasarım Monitörü", 14200.0, 26.0),
            ("Kablosuz Türkçe Q Klavye Mouse Seti", 820.0, 38.0),
            ("Mekanik Kurumsal Türkçe Klavye", 1650.0, 35.0),
            ("Ergonomik Dikey Kablosuz Mouse", 740.0, 40.0),
            ("USB-C Çoklu Bağlantı İstasyonu (Docking Station)", 3100.0, 32.0),
            ("1TB NVMe PCIe Gen4 Kurumsal SSD", 2450.0, 31.0),
            ("2TB Harici Şifreli Taşınabilir SSD", 4600.0, 29.0),
            ("4TB Kurumsal Yedekleme Sabit Diski", 3750.0, 27.0),
            ("16GB DDR5 Masaüstü Bellek Modülü", 1850.0, 33.0),
            ("32GB DDR5 Sunucu ECC RAM Modülü", 4900.0, 28.0),
            ("4K Otomatik Odaklı Konferans Kamerası", 3400.0, 34.0),
            ("Gürültü Engelleyici Çağrı Merkezi Kulaklığı", 1550.0, 36.0),
            ("Toplantı Odası Hoparlör Mikrofon Sistemi", 4800.0, 30.0),
            ("1500VA Line-Interactive Kesintisiz Güç Kaynağı", 3650.0, 28.0),
        ],
    ),
    (
        "Ağ ve Sunucu Sistemleri",
        "Adet",
        [
            ("24 Port Yönetilebilir Gigabit PoE+ Switch", 8900.0, 26.0),
            ("48 Port Kurumsal L3 Fiber Uplink Switch", 19400.0, 24.0),
            ("8 Port Masaüstü Gigabit PoE Switch", 2350.0, 33.0),
            ("Wi-Fi 6 Kurumsal Tavan Tipi Access Point", 4150.0, 31.0),
            ("Wi-Fi 6E Yüksek Yoğunluklu Erişim Noktası", 6800.0, 29.0),
            ("Donanımsal Güvenlik Duvarı (UTM Firewall) Cihazı", 27500.0, 25.0),
            ("Çift WAN Kurumsal VPN Yönlendirici (Router)", 5600.0, 30.0),
            ("1U Rack Tipi Kurumsal Uygulama Sunucusu", 64000.0, 20.0),
            ("2U Çift İşlemcili Sanallaştırma Sunucusu", 96000.0, 18.0),
            ("4 Yuvalı Kurumsal NAS Depolama Ünitesi", 18500.0, 25.0),
            ("8 Yuvalı Rackmount Yedekleme NAS Sistemi", 39500.0, 22.0),
            ("42U Dikili Tip Cam Kapaklı Sunucu Kabineti", 14800.0, 27.0),
            ("12U Duvar Tipi Ağ Kabineti", 3800.0, 32.0),
            ("3000VA Online Rackmount Akıllı UPS", 16200.0, 24.0),
            ("Cat6 Halojen Free Ağ Kablosu 305m Kutu", 2950.0, 35.0),
            ("24 Port Cat6 Rackmount Patch Panel", 980.0, 40.0),
            ("10G SFP+ Fiber Optik Alıcı Verici Modül", 1450.0, 36.0),
            ("8 Kanal Akıllı Kabinet PDU Güç Dağıtıcı", 2650.0, 33.0),
            ("Endüstriyel 5G Sim Kartlı Saha Modem Router", 7900.0, 28.0),
            ("IP Tabanlı VoIP Yönetici Masaüstü Telefonu", 2850.0, 31.0),
        ],
    ),
    (
        "Ofis ve Kırtasiye Ekipmanları",
        "Adet",
        [
            ("Renkli Lazer Çok Fonksiyonlu Ağ Yazıcısı", 15400.0, 25.0),
            ("Siyah Beyaz Yüksek Hızlı Departman Yazıcısı", 11800.0, 26.0),
            ("Çift Taraflı Otomatik Doküman Tarayıcı", 9200.0, 28.0),
            ("Yüksek Kapasiteli Siyah Kurumsal Lazer Toner", 1420.0, 38.0),
            ("4 Renk Orijinal Lazer Toner Takımı", 4850.0, 34.0),
            ("A4 80gr Birinci Hamur Fotokopi Kağıdı (5'li Koli)", 540.0, 32.0),
            ("Evrak İmha Makinesi Çapraz Kesim 20 Yaprak", 5300.0, 30.0),
            ("A3 Termal Ofis Laminasyon Kaplama Makinesi", 2150.0, 35.0),
            ("Helezon ve Telli Kurumsal Ciltleme Makinesi", 3450.0, 33.0),
            ("4K Ultra Kısa Mesafe Toplantı Projektörü", 22600.0, 24.0),
            ("Motorlu Uzaktan Kumandalı Projeksiyon Perdesi", 4100.0, 31.0),
            ("Manyetik Cam Toplantı Yazı Tahtası 120x200", 3350.0, 34.0),
            ("Ergonomik Fileli Yönetici Çalışma Koltuğu", 6200.0, 32.0),
            ("Operasyonel Personel Çalışma Koltuğu", 3400.0, 35.0),
            ("Elektrikli Yükseklik Ayarlı Çalışma Masası", 10900.0, 28.0),
            ("Çelik Sürgülü Kapaklı Arşiv Dosya Dolabı", 7400.0, 29.0),
            ("Şifreli Çelik Muhasebe Evrak Kasası", 8600.0, 27.0),
            ("Kurumsal Kartlı ve Parmak İzli Personel Geçiş Terminali", 4950.0, 33.0),
            ("Termal POS Rulosu ve Fiş Kağıdı (100'lü Koli)", 780.0, 39.0),
            ("50'li Plastik Arşiv Klasörü Kurumsal Paket", 1280.0, 37.0),
        ],
    ),
    (
        "Kurumsal Yazılım ve Lisans",
        "Lisans",
        [
            ("Kurumsal İşletim Sistemi Pro Yıllık Lisans", 3850.0, 30.0),
            ("Ofis Üretkenlik Paketi Kurumsal Kullanıcı Lisansı", 2950.0, 32.0),
            ("Uç Nokta Antivirüs ve EDR Güvenlik Paketi (10 Kullanıcı)", 6400.0, 38.0),
            ("Sunucu Sanallaştırma Platformu Standart Soket Lisansı", 28500.0, 26.0),
            ("Otomatik Bulut ve Sunucu Yedekleme Yazılımı Yıllık", 12400.0, 34.0),
            ("Kurumsal ERP Muhasebe ve Finans Modülü Lisansı", 34000.0, 35.0),
            ("Bulut Tabanlı CRM Satış Yönetimi Paketi (5 Kullanıcı)", 9800.0, 40.0),
            ("İnsan Kaynakları ve Bordro Yönetim Yazılımı", 18600.0, 36.0),
            ("E-Fatura ve E-Arşiv Kurumsal Kontör Paketi (5000 Adet)", 3200.0, 42.0),
            ("Veritabanı Sunucusu Kurumsal Çekirdek Lisansı", 44500.0, 24.0),
            ("Güvenlik Duvarı Yıllık UTM Tehdit İstihbarat Aboneliği", 11500.0, 33.0),
            ("Uzaktan Teknik Destek ve Masaüstü Yönetim Lisansı", 7600.0, 37.0),
            ("Ağ İzleme ve Log Yönetimi (5651 Uyumlu) Yazılımı", 15900.0, 35.0),
            ("Kurumsal E-Posta Arşivleme ve Anti-Spam Lisansı", 8200.0, 36.0),
            ("2D/3D Mühendislik CAD Tasarım Yıllık Abonelik", 26800.0, 25.0),
            ("İş Zekası ve Finansal Raporlama Dashboard Lisansı", 14500.0, 34.0),
            ("Depo Yönetim Sistemi (WMS) El Terminali Modülü", 19200.0, 33.0),
            ("KVKK Veri Keşif ve Maskeleme Uyumluluk Yazılımı", 22400.0, 31.0),
            ("Video Konferans Kurumsal Toplantı Odası Yıllık Lisans", 6900.0, 35.0),
            ("Dijital İmza ve KEP Kurumsal Başlangıç Paketi", 2400.0, 41.0),
        ],
    ),
    (
        "Depo ve Barkod Sistemleri",
        "Adet",
        [
            ("Endüstriyel Android Karekod El Terminali", 16400.0, 27.0),
            ("Kablosuz 2D Lazer Barkod Okuyucu İstasyonlu", 2850.0, 35.0),
            ("Kablolu Hızlı Kasa ve Depo Barkod Okuyucu", 1380.0, 38.0),
            ("Endüstriyel Termal Transfer Barkod Etiket Yazıcısı", 13900.0, 26.0),
            ("Masaüstü Kargo ve Raf Etiket Yazıcısı", 4250.0, 32.0),
            ("100x150mm Kargo Termal Etiket Rulosu (20'li Koli)", 1620.0, 39.0),
            ("Wax-Resin Barkod Ribon Şeridi (12'li Paket)", 1180.0, 40.0),
            ("Dokunmatik Ekranlı Endüstriyel PC POS Terminali", 14800.0, 27.0),
            ("Termal Hızlı Fiş ve Bilgi Fişi Yazıcısı Ethernetli", 2950.0, 34.0),
            ("Elektronik Kasa Çekmecesi Çelik Bölmeli", 1540.0, 36.0),
            ("150 Kg Dijital Platformlu Depo Baskülü RS232", 5200.0, 30.0),
            ("Barkodlu Terazi Tartım ve Etiketleme Ünitesi", 17600.0, 26.0),
            ("RFID UHF Sabit Depo Kapı Okuyucu Anten Seti", 29400.0, 24.0),
            ("RFID Metal Üstü Demirbaş Etiketi (500'lü Paket)", 3800.0, 35.0),
            ("Taşınabilir Bluetooth Mobil Saha Fiş Yazıcısı", 3650.0, 33.0),
            ("Ağır Hizmet Çelik Depo Raf Ünitesi 4 Katlı", 6800.0, 29.0),
            ("Plastik İstiflenebilir Avadanlık ve Parça Kasası Seti", 1950.0, 37.0),
            ("Hidrolik 2.5 Ton Manuel Depo Transpaleti", 9400.0, 26.0),
            ("Endüstriyel Streç Film ve Koli Bantlama Makinesi Seti", 2450.0, 36.0),
            ("Depo İçi Kablosuz Çağrı ve Uyarı İkaz Sistemi", 4350.0, 32.0),
        ],
    ),
]

_EMPLOYEES_SPEC: list[tuple[str, str, str, str, bool, float, str, str]] = [
    # 12 Satışçı (satisci_mi = True)
    ("Ahmet", "Yılmaz", "Satış", "Kıdemli Kurumsal Satış Temsilcisi", True, 78000.0, "İstanbul", "2020-03-15"),
    ("Zeynep", "Kaya", "Satış", "Kıdemli Kurumsal Satış Temsilcisi", True, 81000.0, "İstanbul", "2019-09-02"),
    ("Mehmet", "Demir", "Satış", "Bölge Satış Temsilcisi (İç Anadolu)", True, 69500.0, "Ankara", "2021-01-11"),
    ("Elif", "Çelik", "Satış", "Bölge Satış Temsilcisi (Ege)", True, 71000.0, "İzmir", "2020-11-16"),
    ("Mustafa", "Şahin", "Satış", "Bölge Satış Temsilcisi (Marmara)", True, 68000.0, "Bursa", "2021-05-03"),
    ("Ayşe", "Yıldız", "Satış", "Kurumsal Hesap Yöneticisi", True, 75500.0, "İstanbul", "2020-07-20"),
    ("Burak", "Öztürk", "Satış", "Saha Satış Uzmanı", True, 61000.0, "Kocaeli", "2021-08-09"),
    ("Selin", "Aydın", "Satış", "Kurumsal Satış Uzmanı", True, 65000.0, "Ankara", "2021-04-12"),
    ("Emre", "Arslan", "Satış", "Bölge Satış Temsilcisi (Akdeniz)", True, 63500.0, "Antalya", "2021-10-04"),
    ("Deniz", "Doğan", "Satış", "Kamu ve Kurumsal Satış Uzmanı", True, 73000.0, "Ankara", "2020-06-01"),
    ("Canan", "Kılıç", "Satış", "Saha Satış Uzmanı", True, 58500.0, "İzmir", "2021-11-15"),
    ("Oğuzhan", "Koç", "Satış", "Bölge Satış Temsilcisi (Anadolu)", True, 62000.0, "Konya", "2021-09-06"),
    # 13 Diğer Departman Çalışanı (satisci_mi = False)
    ("Hakan", "Kurt", "Yönetim", "Genel Müdür", False, 145000.0, "İstanbul", "2018-01-10"),
    ("Gülşen", "Özdemir", "Muhasebe ve Finans", "Finans ve Muhasebe Müdürü", False, 108000.0, "İstanbul", "2018-06-18"),
    ("Serkan", "Polat", "Muhasebe ve Finans", "Kıdemli Muhasebe Uzmanı", False, 69000.0, "İstanbul", "2020-02-17"),
    ("Merve", "Erdoğan", "Muhasebe ve Finans", "Muhasebe ve Cari Hesap Uzmanı", False, 56000.0, "İstanbul", "2022-03-07"),
    ("Kemal", "Yalçın", "Satın Alma", "Satın Alma ve Tedarik Müdürü", False, 96000.0, "İstanbul", "2019-04-15"),
    ("Pınar", "Güneş", "Satın Alma", "Kıdemli Satın Alma Uzmanı", False, 64500.0, "İstanbul", "2021-02-22"),
    ("Tolga", "Aksoy", "Satın Alma", "Tedarik ve İthalat Uzmanı", False, 57500.0, "Kocaeli", "2022-07-11"),
    ("İsmail", "Taş", "Depo ve Lojistik", "Depo ve Sevkiyat Sorumlusu", False, 54000.0, "Kocaeli", "2020-10-05"),
    ("Fatih", "Çetin", "Depo ve Lojistik", "Lojistik Operasyon Uzmanı", False, 48500.0, "İstanbul", "2022-05-16"),
    ("Derya", "Korkmaz", "İnsan Kaynakları", "İnsan Kaynakları ve Bordro Uzmanı", False, 63000.0, "İstanbul", "2021-03-01"),
    ("Onur", "Şimşek", "Bilgi İşlem", "Kıdemli Sistem ve Ağ Yöneticisi", False, 88000.0, "İstanbul", "2019-11-11"),
    ("Ece", "Bulut", "Bilgi İşlem", "ERP ve Veritabanı Uzmanı", False, 82000.0, "Ankara", "2021-06-14"),
    ("Yasemin", "Avcı", "Yönetim", "İdari İşler ve Ofis Sorumlusu", False, 46500.0, "İstanbul", "2022-09-05"),
]

_CITIES_AND_DISTRICTS: list[tuple[str, list[str]]] = [
    ("İstanbul", ["Kadıköy", "Ataşehir", "Ümraniye", "Şişli", "Beşiktaş", "Başakşehir", "Pendik", "Maltepe"]),
    ("Ankara", ["Çankaya", "Yenimahalle", "Etimesgut", "Keçiören", "Sincan"]),
    ("İzmir", ["Konak", "Bornova", "Karşıyaka", "Bayraklı", "Gaziemir"]),
    ("Bursa", ["Nilüfer", "Osmangazi", "İnegöl"]),
    ("Kocaeli", ["Gebze", "İzmit", "Çayırova"]),
    ("Antalya", ["Muratpaşa", "Konyaaltı", "Kepez"]),
    ("Konya", ["Selçuklu", "Meram", "Karatay"]),
    ("Gaziantep", ["Şehitkamil", "Şahinbey"]),
    ("Adana", ["Seyhan", "Çukurova"]),
    ("Kayseri", ["Melikgazi", "Kocasinan"]),
    ("Eskişehir", ["Odunpazarı", "Tepebaşı"]),
    ("Mersin", ["Yenişehir", "Akdeniz", "Tarsus"]),
    ("Samsun", ["Atakum", "İlkadım"]),
    ("Denizli", ["Pamukkale", "Merkezefendi"]),
    ("Sakarya", ["Adapazarı", "Serdivan"]),
    ("Tekirdağ", ["Çorlu", "Çerkezköy", "Süleymanpaşa"]),
    ("Manisa", ["Yunusemre", "Şehzadeler"]),
    ("Trabzon", ["Ortahisar"]),
    ("Diyarbakır", ["Kayapınar", "Yenişehir"]),
    ("Muğla", ["Bodrum", "Fethiye", "Menteşe"]),
]

_COMPANY_PREFIXES = [
    "Anadolu", "Marmara", "Ege", "Boğaziçi", "Başkent", "Toros", " Kuzey", "Güney", "Batı", "Doğu",
    " Yıldız", "Öncü", "Vizyon", "Doruk", "Zirve", "Çağdaş", "Ulusal", "Merkez", "Akdeniz", "Trakya",
    "Karadeniz", "İpek", "Atlas", "Körfez", "Poyraz",
]
_COMPANY_SECTORS = [
    "Teknoloji", "Bilişim", "Lojistik", "Gıda", "Tekstil", "İnşaat", "Otomotiv", "Sağlık", "Enerji", "Makina",
    "Ambalaj", "Kimya", "Mobilya", "Perakende", "Mühendislik", "Elektrik", "Telekom", "Madencilik", "Tarım", "Savunma",
]
_COMPANY_SUFFIXES = [
    "San. ve Tic. A.Ş.",
    "Ticaret Ltd. Şti.",
    "Kurumsal Çözümler A.Ş.",
    "Dış Ticaret A.Ş.",
    "Sanayi Ltd. Şti.",
]
_FIRST_NAMES = [
    "Murat", "Fatma", "Ali", "Hatice", "Hüseyin", "Esra", "İbrahim", "Büşra", "Hasan", "Tuğba",
    "Ömer", "Sibel", "Yusuf", "Gökhan", "Berna", "Cem", "Özlem", "Volkan", "Nihan", "Kaan",
]
_LAST_NAMES = [
    "Yıldırım", "Şen", "Aktaş", "Özkan", "Çakır", "Güler", "Sarı", "Aslan", "Uçar", "Keskin",
    "Bozkurt", "Yavuz", "kaplan", "Tekin", "Ünal", "Karaca", "Eren", "Acar", "Duman", "Tunç",
]
_STREETS = [
    "Atatürk Bulvarı", "Cumhuriyet Caddesi", "İstiklal Caddesi", "Organize Sanayi 4. Cadde",
    "Teknopark Bulvarı", "Fatih Sultan Mehmet Caddesi", "Mevlana Bulvarı", "Barbaros Hayrettin Paşa Caddesi",
    "Ticaret Merkezi Sokak", "İnönü Caddesi", "Sanayi Sitesi 12. Blok", "Liman Yolu Caddesi",
]
_NEIGHBORHOODS = [
    "Merkez Mah.", "Cumhuriyet Mah.", "Yenişehir Mah.", "Atatürk Mah.", "Esentepe Mah.",
    "Sanayi Mah.", "Çamlık Mah.", "Kültür Mah.", "Bahçelievler Mah.", "Güzelyalı Mah.",
]
_PAYMENT_METHODS = ["Havale/EFT", "Kurumsal Kredi Kartı", "Vadeli (30 Gün)", "Vadeli (60 Gün)", "Çek"]


def _ascii_slug(text: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU.")
    return text.translate(tr_map).lower().strip(".")


def _perf_grade(ratio: float) -> str:
    if ratio >= 115.0:
        return "Üstün Başarı"
    if ratio >= 100.0:
        return "Hedef Üstü"
    if ratio >= 88.0:
        return "Başarılı"
    return "Gelişim Bekleniyor"


def seed_company_database(db: CompanyPostgresDB, reset: bool = True) -> dict[str, Any]:
    """
    Kullanıcı isterlerine birebir uyan deterministik kurumsal veri setini PostgreSQL'e yükler:
    - 100 farklı ürün (alış fiyatı + kâr marjı + satış fiyatı)
    - 25 çalışan (12 satışçı + 13 diğer görev; maaş, adres, telefon, TC, görev bilgileri)
    - 500 cari hesap (420 Müşteri + 80 Tedarikçi)
    - 2026 yılı 12 ay boyunca HER AY en az 1.080+ ticari alış/satış hareketi (~13.600+ hareket)
    - Basit muhasebe fiş kayıtları (satış geliri, mal alış maliyeti, tahsilat, ödeme, maaş ve kira/operasyon giderleri)
    - 12 satışçının son 5 yıllık (2022–2026) performans verileri (2026 rakamları ticari_hareketler ile birebir tutarlı)
    """
    import psycopg2.extras

    rng = random.Random(20260412)
    db.init_schema()

    # 1. 100 ÜRÜN
    products_rows: list[tuple] = []
    product_meta: dict[int, tuple[float, float, float]] = {}  # urun_id -> (alis, marj, satis)
    p_idx = 0
    for cat_name, unit_name, items in _PRODUCT_CATALOG:
        for prod_name, buy_price, margin_pct in items:
            p_idx += 1
            code = f"URN-{p_idx:03d}"
            sell_price = round(buy_price * (1.0 + margin_pct / 100.0), 2)
            stock_qty = rng.randint(35, 420)
            products_rows.append(
                (p_idx, code, prod_name, cat_name, unit_name, buy_price, margin_pct, sell_price, stock_qty, True)
            )
            product_meta[p_idx] = (buy_price, margin_pct, sell_price)

    # 2. 25 ÇALIŞAN (12 Satışçı + 13 Diğer)
    employees_rows: list[tuple] = []
    salesperson_ids: list[int] = []
    purchasing_ids: list[int] = []
    city_district_map = dict(_CITIES_AND_DISTRICTS)

    for idx, (ad, soyad, dept, gorev, satisci_mi, maas, sehir, giris_str) in enumerate(_EMPLOYEES_SPEC, start=1):
        sicil = f"PER-{idx:03d}"
        ad_soyad = f"{ad} {soyad}"
        tc_no = f"{10000000000 + idx * 7919347 % 89999999999:011d}"
        birth_year = rng.randint(1981, 1999)
        birth_date = datetime.date(birth_year, rng.randint(1, 12), rng.randint(1, 28))
        phone = f"053{rng.randint(2, 9)} {rng.randint(200, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"
        email = f"{_ascii_slug(ad)}.{_ascii_slug(soyad)}@anadolukurumsal.com.tr"
        districts = city_district_map.get(sehir, ["Merkez"])
        dist = rng.choice(districts)
        mah = rng.choice(_NEIGHBORHOODS)
        cad = rng.choice(_STREETS)
        ev_adresi = f"{mah} {cad} No:{rng.randint(2, 148)} Daire:{rng.randint(1, 24)} {dist}/{sehir}"
        hire_date = datetime.date.fromisoformat(giris_str)

        employees_rows.append(
            (
                idx,
                sicil,
                ad,
                soyad,
                ad_soyad,
                tc_no,
                birth_date,
                phone,
                email,
                sehir,
                ev_adresi,
                dept,
                gorev,
                satisci_mi,
                maas,
                hire_date,
                True,
            )
        )
        if satisci_mi:
            salesperson_ids.append(idx)
        if dept == "Satın Alma":
            purchasing_ids.append(idx)

    # 3. 500 CARİ HESAP (80 Tedarikçi + 420 Müşteri)
    cariler_temp: list[dict[str, Any]] = []
    for c_idx in range(1, 501):
        cari_kodu = f"CRI-{c_idx:04d}"
        cari_tipi = "Tedarikçi" if c_idx <= 80 else "Müşteri"
        sehir, districts = _CITIES_AND_DISTRICTS[(c_idx * 7) % len(_CITIES_AND_DISTRICTS)]
        dist = districts[c_idx % len(districts)]
        prefix = _COMPANY_PREFIXES[(c_idx - 1) % len(_COMPANY_PREFIXES)].strip()
        sector = _COMPANY_SECTORS[((c_idx - 1) // len(_COMPANY_PREFIXES) + c_idx) % len(_COMPANY_SECTORS)]
        suffix = _COMPANY_SUFFIXES[c_idx % len(_COMPANY_SUFFIXES)]
        unvan = f"{prefix} {sector} {c_idx:03d} {suffix}"
        fn = _FIRST_NAMES[c_idx % len(_FIRST_NAMES)]
        ln = _LAST_NAMES[(c_idx * 3) % len(_LAST_NAMES)].capitalize()
        yetkili = f"{fn} {ln}"
        telefon = f"02{rng.randint(12, 88)} {rng.randint(200, 899)} {rng.randint(10, 99)} {rng.randint(10, 99)}"
        eposta = f"muhasebe@{_ascii_slug(prefix)}{_ascii_slug(sector)}{c_idx:03d}.com.tr"
        adres = f"{rng.choice(_NEIGHBORHOODS)} {rng.choice(_STREETS)} No:{rng.randint(1, 220)} {dist}/{sehir}"
        vergi_no = f"{1000000000 + (c_idx * 1845739) % 8999999999:010d}"

        cariler_temp.append(
            {
                "cari_id": c_idx,
                "cari_kodu": cari_kodu,
                "unvan": unvan,
                "cari_tipi": cari_tipi,
                "yetkili_kisi": yetkili,
                "telefon": telefon,
                "eposta": eposta,
                "sehir": sehir,
                "adres": adres,
                "vergi_no": vergi_no,
                "borc": 0.0,
                "alacak": 0.0,
            }
        )

    supplier_ids = list(range(1, 81))
    customer_ids = list(range(81, 501))

    # Satışçılara farklı gerçekçi performans ağırlıkları verelim ki sıralama sorguları anlamlı çıksın
    sales_weights = [1.32, 1.40, 1.12, 1.18, 1.05, 1.25, 0.88, 0.96, 0.91, 1.15, 0.82, 0.94]

    # 4. AYLIK MİNİMUM 1.080+ TİCARİ HAREKET (12 AY x ~1.135 = ~13.600+ hareket) + MUHASEBE KAYITLARI
    hareket_rows: list[tuple] = []
    muhasebe_rows: list[tuple] = []

    # 2026 satışçı performans akümülatörü: calisan_id -> [islem_sayisi, adet, ciro, net_kar]
    sales_2026_acc: dict[int, list[float]] = {sid: [0, 0, 0.0, 0.0] for sid in salesperson_ids}

    hareket_seq = 0
    fis_seq = 0

    for month in range(1, 13):
        days_in_month = calendar.monthrange(2026, month)[1]
        # Her ay kesin olarak 1.085 ile 1.190 arası ticari hareket üret
        monthly_tx_count = rng.randint(1085, 1190)

        monthly_sales_total = 0.0
        monthly_purchases_total = 0.0

        for m_i in range(monthly_tx_count):
            hareket_seq += 1
            day = rng.randint(1, days_in_month)
            tx_date = datetime.date(2026, month, day)
            urun_id = rng.randint(1, 100)
            base_buy, base_margin, base_sell = product_meta[urun_id]

            # Yüksek fiyatlı sunucu ürünlerinde miktar daha düşük, sarf ürünlerinde daha yüksek olsun
            if base_buy >= 25000:
                miktar = rng.randint(1, 3)
            elif base_buy >= 5000:
                miktar = rng.randint(1, 8)
            else:
                miktar = rng.randint(2, 25)

            is_purchase = (m_i % 4 == 0)  # %25 Alış, %75 Kârlı Satış
            odeme = rng.choice(_PAYMENT_METHODS)

            if is_purchase:
                islem_tipi = "Alış"
                fatura_no = f"ALS-2026{month:02d}-{hareket_seq:05d}"
                cari_id = rng.choice(supplier_ids)
                calisan_id = rng.choice(purchasing_ids)
                birim_alis = base_buy
                birim_islem = base_buy
                kar_yuzde = 0.0
                toplam_tutar = round(birim_islem * miktar, 2)
                net_kar = 0.0
                monthly_purchases_total += toplam_tutar

                # Tedarikçiden mal aldığımızda tedarikçi alacaklanır, %82'si aynı ay ödenir
                cariler_temp[cari_id - 1]["alacak"] += toplam_tutar
                paid_ratio = 1.0 if odeme in ("Havale/EFT", "Kurumsal Kredi Kartı") else 0.72
                paid_amt = round(toplam_tutar * paid_ratio, 2)
                cariler_temp[cari_id - 1]["borc"] += paid_amt

                if m_i % 4 == 0:
                    fis_seq += 1
                    muhasebe_rows.append(
                        (
                            f"FIS-2026{month:02d}-{fis_seq:05d}",
                            tx_date,
                            2026,
                            month,
                            "153",
                            "Ticari Mallar Hesabı",
                            "Mal Alış Maliyeti",
                            cari_id,
                            calisan_id,
                            toplam_tutar,
                            0.0,
                            toplam_tutar,
                            f"{fatura_no} nolu tedarikçi mal alış faturası",
                        )
                    )
                    if paid_amt > 0:
                        fis_seq += 1
                        muhasebe_rows.append(
                            (
                                f"FIS-2026{month:02d}-{fis_seq:05d}",
                                tx_date,
                                2026,
                                month,
                                "320",
                                "Satıcılar Tedarikçi Ödemesi",
                                "Tedarikçi Ödemesi",
                                cari_id,
                                calisan_id,
                                paid_amt,
                                0.0,
                                paid_amt,
                                f"{fatura_no} tedarikçi banka ödemesi",
                            )
                        )
            else:
                islem_tipi = "Satış"
                fatura_no = f"STS-2026{month:02d}-{hareket_seq:05d}"
                cari_id = rng.choice(customer_ids)
                calisan_id = rng.choices(salesperson_ids, weights=sales_weights, k=1)[0]

                # Küçük gerçekçi kampanya/iskonto varyasyonu ama her zaman kârlı satış
                eff_margin = round(max(12.0, base_margin + rng.uniform(-3.0, 4.0)), 2)
                birim_alis = base_buy
                birim_islem = round(birim_alis * (1.0 + eff_margin / 100.0), 2)
                toplam_tutar = round(birim_islem * miktar, 2)
                toplam_maliyet = round(birim_alis * miktar, 2)
                net_kar = round(toplam_tutar - toplam_maliyet, 2)
                kar_yuzde = eff_margin
                monthly_sales_total += toplam_tutar

                # Satışçı 2026 performansına ekle
                acc = sales_2026_acc[calisan_id]
                acc[0] += 1
                acc[1] += miktar
                acc[2] += toplam_tutar
                acc[3] += net_kar

                # Müşteriye satış yaptığımızda müşteri borçlanır, bir kısmı tahsil edilir
                cariler_temp[cari_id - 1]["borc"] += toplam_tutar
                coll_ratio = 1.0 if odeme in ("Havale/EFT", "Kurumsal Kredi Kartı") else 0.78
                coll_amt = round(toplam_tutar * coll_ratio, 2)
                cariler_temp[cari_id - 1]["alacak"] += coll_amt

                if m_i % 5 == 1:
                    fis_seq += 1
                    muhasebe_rows.append(
                        (
                            f"FIS-2026{month:02d}-{fis_seq:05d}",
                            tx_date,
                            2026,
                            month,
                            "600",
                            "Yurtiçi Satışlar Hesabı",
                            "Satış Geliri",
                            cari_id,
                            calisan_id,
                            0.0,
                            toplam_tutar,
                            toplam_tutar,
                            f"{fatura_no} nolu kurumsal satış faturası (Net Kâr: {net_kar:.2f} TL)",
                        )
                    )
                    if coll_amt > 0:
                        fis_seq += 1
                        muhasebe_rows.append(
                            (
                                f"FIS-2026{month:02d}-{fis_seq:05d}",
                                tx_date,
                                2026,
                                month,
                                "102",
                                "Bankalar Müşteri Tahsilatı",
                                "Müşteri Tahsilatı",
                                cari_id,
                                calisan_id,
                                coll_amt,
                                0.0,
                                coll_amt,
                                f"{fatura_no} müşteri tahsilat kaydı",
                            )
                        )

            hareket_rows.append(
                (
                    fatura_no,
                    tx_date,
                    2026,
                    month,
                    islem_tipi,
                    urun_id,
                    cari_id,
                    calisan_id,
                    miktar,
                    birim_alis,
                    birim_islem,
                    kar_yuzde,
                    toplam_tutar,
                    net_kar,
                    odeme,
                )
            )

        # Her ay sonu 25 çalışanın maaş tahakkuk/ödeme muhasebe fişleri
        pay_date = datetime.date(2026, month, days_in_month)
        for emp in employees_rows:
            emp_id, emp_sicil, _, _, emp_full, _, _, _, _, _, _, emp_dept, _, _, emp_salary, _, _ = emp
            fis_seq += 1
            muhasebe_rows.append(
                (
                    f"FIS-2026{month:02d}-{fis_seq:05d}",
                    pay_date,
                    2026,
                    month,
                    "770",
                    "Personel Maaş ve Ücret Giderleri",
                    "Maaş Gideri",
                    None,
                    emp_id,
                    emp_salary,
                    0.0,
                    emp_salary,
                    f"2026/{month:02d} dönemi {emp_full} ({emp_sicil} - {emp_dept}) maaş ödemesi",
                )
            )

        # Her ay sabit/değişken operasyonel muhasebe giderleri (kira, elektrik/internet, kargo/lojistik)
        op_expenses = [
            ("770", "Merkez Ofis ve Depo Kira Gideri", 185000.0),
            ("770", "Elektrik, Su, Doğalgaz ve Fiber İnternet Gideri", round(rng.uniform(34000.0, 48000.0), 2)),
            ("760", "Kargo, Sevkiyat ve Saha Pazarlama Giderleri", round(rng.uniform(62000.0, 94000.0), 2)),
        ]
        for h_kodu, h_adi, tutar in op_expenses:
            fis_seq += 1
            muhasebe_rows.append(
                (
                    f"FIS-2026{month:02d}-{fis_seq:05d}",
                    pay_date,
                    2026,
                    month,
                    h_kodu,
                    h_adi,
                    "Operasyonel Gider",
                    None,
                    None,
                    tutar,
                    0.0,
                    tutar,
                    f"2026/{month:02d} dönemi {h_adi.lower()} muhasebe kaydı",
                )
            )

    # Cari bakiyeleri son haline getir
    cariler_rows: list[tuple] = []
    for c in cariler_temp:
        b = round(c["borc"], 2)
        a = round(c["alacak"], 2)
        guncel = round(b - a, 2)
        cariler_rows.append(
            (
                c["cari_id"],
                c["cari_kodu"],
                c["unvan"],
                c["cari_tipi"],
                c["yetkili_kisi"],
                c["telefon"],
                c["eposta"],
                c["sehir"],
                c["adres"],
                c["vergi_no"],
                b,
                a,
                guncel,
            )
        )

    # 5. SON 5 YILLIK (2022–2026) SATIŞÇI PERFORMANSI (12 Satışçı x 5 Yıl = 60 Kayıt)
    performans_rows: list[tuple] = []
    year_scale = {
        2022: 0.52,
        2023: 0.64,
        2024: 0.77,
        2025: 0.90,
        2026: 1.00,
    }

    for sid in salesperson_ids:
        tx_2026, qty_2026, rev_2026, prof_2026 = sales_2026_acc[sid]
        rev_2026 = round(rev_2026, 2)
        prof_2026 = round(prof_2026, 2)

        for yr in (2022, 2023, 2024, 2025, 2026):
            if yr == 2026:
                s_tx = int(tx_2026)
                s_qty = int(qty_2026)
                s_rev = rev_2026
                s_prof = prof_2026
            else:
                factor = year_scale[yr] * rng.uniform(0.92, 1.08)
                s_tx = max(120, int(round(tx_2026 * factor)))
                s_qty = max(350, int(round(qty_2026 * factor)))
                s_rev = round(rev_2026 * factor, 2)
                s_prof = round(prof_2026 * factor * rng.uniform(0.96, 1.04), 2)

            # Hedef ciro, gerçekleşen cironun %84 ile %112'si arasında olsun ki hedef üstü ve altı satışçılar görülsün
            target_factor = rng.uniform(0.84, 1.12)
            hedef_ciro = round(s_rev * target_factor, 2)
            basari_orani = round((s_rev / hedef_ciro) * 100.0, 2) if hedef_ciro > 0 else 100.0
            memnuniyet = round(min(4.98, max(3.95, 3.85 + (basari_orani / 100.0) * 0.85 + rng.uniform(-0.12, 0.12))), 2)
            prim_orani = 0.035 if basari_orani >= 100.0 else 0.018
            prim_tutari = round(s_prof * prim_orani, 2)
            derece = _perf_grade(basari_orani)

            performans_rows.append(
                (
                    sid,
                    yr,
                    s_tx,
                    s_qty,
                    hedef_ciro,
                    s_rev,
                    s_prof,
                    basari_orani,
                    memnuniyet,
                    prim_tutari,
                    derece,
                )
            )

    conn = db.connect()
    try:
        with conn:
            with conn.cursor() as cur:
                if reset:
                    cur.execute(
                        """
                        TRUNCATE TABLE
                            satisci_performans,
                            muhasebe_kayitlari,
                            ticari_hareketler,
                            cariler,
                            calisanlar,
                            urunler
                        RESTART IDENTITY CASCADE;
                        """
                    )

                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO urunler (
                        urun_id, urun_kodu, urun_adi, kategori, birim,
                        birim_alis_fiyati, kar_marji_yuzde, birim_satis_fiyati, stok_miktari, aktif
                    ) VALUES %s;
                    """,
                    products_rows,
                )
                cur.execute("SELECT setval('urunler_urun_id_seq', (SELECT MAX(urun_id) FROM urunler));")

                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO calisanlar (
                        calisan_id, sicil_no, ad, soyad, ad_soyad, tc_kimlik_no, dogum_tarihi,
                        telefon, eposta, sehir, ev_adresi, departman, gorev,
                        satisci_mi, aylik_maas, ise_giris_tarihi, aktif
                    ) VALUES %s;
                    """,
                    employees_rows,
                )
                cur.execute("SELECT setval('calisanlar_calisan_id_seq', (SELECT MAX(calisan_id) FROM calisanlar));")

                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO cariler (
                        cari_id, cari_kodu, unvan, cari_tipi, yetkili_kisi, telefon, eposta,
                        sehir, adres, vergi_no, toplam_borc, toplam_alacak, guncel_bakiye
                    ) VALUES %s;
                    """,
                    cariler_rows,
                )
                cur.execute("SELECT setval('cariler_cari_id_seq', (SELECT MAX(cari_id) FROM cariler));")

                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO ticari_hareketler (
                        fatura_no, islem_tarihi, yil, ay, islem_tipi,
                        urun_id, cari_id, calisan_id, miktar,
                        birim_alis_maliyeti, birim_islem_fiyati, kar_orani_yuzde,
                        toplam_tutar, net_kar, odeme_yontemi
                    ) VALUES %s;
                    """,
                    hareket_rows,
                    page_size=1000,
                )

                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO muhasebe_kayitlari (
                        fis_no, kayit_tarihi, yil, ay, hesap_kodu, hesap_adi, kategori,
                        cari_id, calisan_id, borc, alacak, tutar, aciklama
                    ) VALUES %s;
                    """,
                    muhasebe_rows,
                    page_size=1000,
                )

                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO satisci_performans (
                        calisan_id, yil, toplam_satis_islemi, satilan_urun_adedi,
                        yillik_hedef_ciro, gerceklesen_ciro, kazandirilan_net_kar,
                        hedef_basari_orani_yuzde, musteri_memnuniyet_puani, kazanilan_prim, performans_derecesi
                    ) VALUES %s;
                    """,
                    performans_rows,
                )
    finally:
        conn.close()

    return db.get_dataset_stats()
