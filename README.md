# 🧠 Local Hybrid RAG & Self-Reflective Citation System

## 🌐 Overview (English)

A **100% offline, privacy-first enterprise Hybrid AI & RAG** platform built with **FastAPI**, **PostgreSQL 16 (Embedded + Text-to-SQL)**, **Qdrant**, **BAAI/bge-m3**, **BAAI/bge-reranker-v2-m3**, **Ollama (`Qwen2.5:7b` + `Qwen3-VL:4b-instruct` Vision LLM)**, and **Streamlit**. All document ingestion, handwritten/image vision reading, vector indexing, reranking, function-calling routing, SQL analytics, and LLM inference run locally on-device (optimized for 8 GB VRAM GPUs such as NVIDIA RTX 4060) with zero external cloud calls.

Designed to eliminate hallucinations on large, multi-format corpora (PDF, scanned images, DOCX, PPTX, XLSX, CSV, Markdown, and live Web URLs), the pipeline combines **Parent-Child hierarchical chunking** (`600 → 2000` chars), **Dense + Sparse hybrid retrieval** fused via **Qdrant Reciprocal Rank Fusion (RRF)**, **Cross-Encoder precision reranking**, an autonomous **Corrective Agentic RAG** rescue loop that reformulates queries when evidence confidence is low, **two-layer Sandwich Prompt Injection defense**, and **PyMuPDF visual citation highlighting** that renders the original PDF page with yellow bounding-box highlights over the exact source sentences.

**Key Highlights:**
- **Function Calling Router & Self-Correcting PostgreSQL Text-to-SQL:** Dynamically decides via native tool calling whether to query **RAG documents (`search_rag_documents`)**, the **PostgreSQL 16 enterprise company database (`query_company_postgres`)**, or **both simultaneously**, enforcing read-only `SELECT` guards (`SET TRANSACTION READ ONLY`) with automatic SQL error self-correction.
- **Vision LLM Handwriting & Image Gate (`qwen3-vl:4b-instruct`):** Direct `.jpg/.png/.webp` ingestion and inline query attachments governed by `vision_instruction.txt` (verifies `has_readable_text` before transcribing bilingual Turkish/English handwriting, tables, and diagrams).
- **Follow-up Question Relation Analyzer (`relation_instruction.txt`):** Classifies multi-turn queries as related follow-ups (resolving pronouns into standalone questions) or independent topic switches (isolating prior chat history to prevent context contamination).
- **Hybrid Dense + Sparse Search, Corrective Agentic RAG & Visual Grounding:** `BAAI/bge-m3` + Qdrant RRF + `bge-reranker-v2-m3`, autonomous 2nd-pass query reformulation, and one-click original PDF/image rendering with yellow evidence highlights.
- **Enterprise BI Visualization, Persistent PostgreSQL Sessions & Semantic Cache:**
  - **Automatic Text-to-Chart BI (`app/bi/chart_builder.py`):** Detects time-series and categorical SQL outputs to render interactive **Altair** Line, Bar, and Donut charts with KPI summary cards and one-click **PDF / Excel (`.xlsx`) / Markdown** report downloads.
  - **Persistent Multi-Session Chat (`app/db/chat_store.py`):** Stores multi-turn conversation history and evidence metadata inside PostgreSQL (`app_meta` schema) so sessions survive browser refreshes and restarts without polluting the commercial `public` schema.
  - **Semantic Cache & Dynamic RTX 4060 VRAM Swap (`app/retrieval/semantic_cache.py`, `app/core/vram_manager.py`):** Cosine similarity (`>= 0.96`) BGE-M3 semantic cache with automatic invalidation on document/DB updates, plus automatic `keep_alive=0` VRAM handoff between `qwen3-vl:4b-instruct` and `qwen2.5:7b`.
- **Security, Zero-Hallucination SQL Circuit Breaker & 32-Scenario Golden Benchmark:** Read-only SQL AST/token firewall + `_check_pure_sql_guard`, background async search worker (`/ask/async`) with live Minesweeper notifications, two-layer Prompt Injection defense, SSRF / Path Traversal guards, 25 unit/integration tests, an 8-scenario prompt benchmark (`eval_prompt.py`), and a **32-scenario RAGAS & PostgreSQL Golden Dataset suite (`eval_golden.py`)**.

---

## 🇹🇷 Türkçe Genel Bakış

**%100 yerel (offline & gizlilik odaklı)** çalışan; **Dense + Sparse hibrit vektör arama**, **Qdrant RRF**, **Cross-Encoder yeniden sıralama (reranking)**, **Parent-Child hiyerarşik parçalama**, **otonom 2. tur kurtarma araması (Corrective Agentic RAG)** ve **orijinal PDF sayfası üzerinde kaynak cümle fosforlama** yeteneklerine sahip kurumsal doküman soru-cevap platformu.

> 📖 Sistemin teknik olmayan anlatımı, fazları ve geliştirme sürecinde çözülen 23 mühendislik problemi için [**PROJE_HIKAYESI_VE_REHBER.md**](PROJE_HIKAYESI_VE_REHBER.md) belgesine göz atabilirsiniz.

---

## ✨ Öne Çıkan Mühendislik Özellikleri

- **🔒 %100 Yerel & Veri Gizliliği:** Hiçbir belge veya sorgu harici bulut API'lerine çıkmaz; gömme (`BAAI/bge-m3`), yeniden sıralama (`BAAI/bge-reranker-v2-m3`), OCR (`RapidOCR`) ve yanıt üretimi (`Ollama / Qwen2.5:7b`) tamamen yerel GPU/CPU üzerinde çalışır.
- **🔎 Hibrit Arama (Dense + Sparse) & Qdrant RRF:** `BAAI/bge-m3` ile hem anlamsal (Dense) hem de tam terim/kod eşleşmeli (Sparse lexical) vektörler üretilir ve **Qdrant Reciprocal Rank Fusion (RRF)** ile birleştirilir.
- **🎯 Cross-Encoder Reranking & Parent-Child Bağlamı:**
  - Belgeler başlık ve Markdown tablolarını koruyarak **600 karakterlik alt (child)** ve **2.000 karakterlik üst (parent)** parçalara ayrılır + komşu pencere genişletmesi uygulanır.
  - İlk 16 aday parça `BAAI/bge-reranker-v2-m3` Cross-Encoder modeliyle derinlemesine puanlanarak en yüksek kanıt değerine sahip parçalar seçilir.
- **🤖 Öz-Denetimli Kurtarma Ajanı (Agentic Corrective RAG):** İlk aramadaki kanıt skoru eşik değerin altında kaldığında ajan eksikliği tespit eder, sorguyu farklı anahtar terimlerle yeniden formüle ederek otonom **2. tur kurtarma araması** başlatır.
- **🧭 Function Calling Yönlendirici & Kendi Kendini Düzelten PostgreSQL Text-to-SQL:**
  - Soruya ezbere cevap vermeden önce Ollama `tools` (Function Calling) ile **Sadece RAG Dokümanları**, **Sadece PostgreSQL Şirket Veritabanı** veya **Hibrit (RAG + PostgreSQL Birlikte)** kararı verir.
  - Yerleşik **PostgreSQL 16.15** kurumsal veri seti (`100` ürün, `500` cari hesap, `25` çalışan / `12` satışçı, aylık `1.096+` alış-satış hareketi, `11.276` muhasebe fişi ve `2022–2026` 5 yıllık satışçı performansı) ile sıfır kurulumla çalışır; canlı **ER Diyagramı & PK/FK Tablo İnceleyici** sayfası sunar.
- **👁️ Vision LLM Görsel & El Yazısı Okuma (`qwen3-vl:4b-instruct` — RTX 4060 %100 GPU):**
  - `.jpg`, `.jpeg`, `.png`, `.webp` görsellerde ve taranmış sayfalarda `vision_instruction.txt` ile önce **okunabilir yazı kontrolü (`has_readable_text`)** yapar; çift dilli el yazısı defter notlarını ve tabloları cevaba işler, yazısız görsellerde uydurma yapmaz.
- **🔗 Bağlı Soru İlişki Analizcisi (`relation_instruction.txt`):**
  - Çok turlu sohbette yeni sorunun önceki turlarla bağlantılı olup olmadığını analiz eder; ilişkiliyse zamirleri çözer, bağımsız yeni konuysa eski sohbet bağlamını izole eder.
- **⚡ Arka Plan Asenkron Sorgu İşçisi & Mayın Tarlası Canlı Bildirimi (`/ask/async`, `app/ui_notifier.py`):**
  - Uzun hibrit aramalar çalışırken sekme değiştirilse bile sorgu arka planda kesintisiz devam eder; Mayın Tarlası sayfasında oyunu sıfırlamadan canlı ilerleme çubuğu ve sesli/görsel bildirim sunar.
- **📊 Otomatik İş Zekası Grafikleri (Text-to-Chart) & Tek Tıkla Rapor İndirme (`app/bi/`, `app/export/`):**
  - PostgreSQL sorgularından dönen yıllık/aylık ve kategorik tabloları algılayarak otomatik interaktif **Altair** çizgi, sütun ve pasta (donut) grafikleri ile KPI özetleri üretir; yanıtları kanıtlarıyla **PDF**, **Excel (`.xlsx`)** ve **Markdown** olarak dışa aktarır.
- **💬 PostgreSQL Kalıcı Çoklu Sohbet Oturumları (`app/db/chat_store.py`):**
  - Konuşma geçmişini ayrı `app_meta` şemasında kalıcı olarak saklar; tarayıcı kapatılıp açılsa bile sol menüden eski oturumlara ve grafik/kaynak kanıtlarına geri dönülebilir.
- **🎓 Kaynak Doğrulamalı Ders Notu & Konu Özeti Hazırlayıcı (`app/generation/study_notes.py`, `study_notes_instruction.txt`):**
  - Yüklü ders kitaplarından, slaytlardan veya el yazısı notlardan **Konu Başlığına**, **Sayfa/Slayt Aralığına** veya **Genel Belge Kapsamına** göre kronolojik, `%100` belgeye sadık ve `[Doküman, Sayfa X]` referanslı üniversite ders notu üretir; sarı fosforlu sayfa doğrulama ve tek tıkla **A4 PDF / Markdown** indirme sunar.
- **🚀 Anlamsal Önbellek (`>=0.96`) & RTX 4060 Dinamik VRAM Yönetimi (`semantic_cache.py`, `vram_manager.py`):**
  - BGE-M3 kosinüs benzerliği `>=0.96` olan tekrarlı soruları milisaniyede önbellekten döndürür; `qwen3-vl:4b-instruct` ile `qwen2.5:7b` arasında 8 GB VRAM geçişini otomatik yönetir.
- **🛡️ Güvenlik & Otomatik Değerlendirme (Benchmark):**
  - **Çift Katmanlı Prompt Injection Kalkanı:** Girdi dezenfeksiyonu + `<zorunlu_denetim>` *Sandwich Defense* mimarisi ve yüklemelerde *Path Traversal* koruması.
  - **Çok Formatlı Yükleme:** PDF, DOCX, PPTX, XLSX, CSV, Markdown, TXT ve canlı Web URL ayrıştırma.
  - **`eval_prompt.py`:** Sistem talimatlarını halüsinasyon, dil kuralı ve prompt injection tuzaklarından oluşan 8 senaryoda otomatik test eden değerlendirme aracı.

---

## 🏗️ Sistem Mimarisi

```text
[Kullanıcı Sorusu + (Opsiyonel) El Yazısı / Görsel Eki]
                    │
                    ▼
   1. Bağlı Soru İlişki Analizcisi (relation_checker.py)
      └──► İlişkiliyse zamiri çözer | Yeni konuysa eski geçmişi izole eder
                    │
                    ▼
   2. Vision LLM Görsel Okuma Kapısı (qwen3-vl:4b-instruct — %100 GPU)
      └──► OKUNABILIR_YAZI kontrolü + Çift dilli (TR/EN) el yazısı & tablo okuma
                    │
                    ▼
   3. Function Calling Yönlendirici (Ollama Tools: RAG / PostgreSQL / Hibrit)
      ├──► [RAG Rotası] BAAI/bge-m3 (Dense+Sparse) ──► Qdrant RRF ──► BGE-Reranker
      │                 └──► [Düşük Kanıt?] ──► Agentic 2. Tur Kurtarma Araması
      └──► [SQL Rotası] PostgreSQL 16.15 (READ ONLY + 3 Tur Self-Correcting SQL)
                    │
                    ▼
   4. Güvenlik Kalkanı (Sandwich Defense + SQL Devre Kesicisi) + Qwen2.5:7b (16K ctx)
                    │
                    ▼
   5. Kaynak Atıflı Yanıt + Sarı Fosforlu PDF/Görsel Kanıtı + Arka Plan Bildirimi
```

---

## ⚙️ Kurulum

### 1. Ön Gereksinimler
- **Python 3.11 / 3.12**
- **[Ollama](https://ollama.com/)** kurulu olmalı ve metin + görsel modelleri indirilmiş olmalıdır (8 GB VRAM RTX 4060 uyumlu):
  ```bash
  ollama pull qwen2.5:7b
  ollama pull qwen3-vl:4b-instruct
  ```
- *(Önerilen)* CUDA destekli NVIDIA GPU (`FP16` hızlandırması için; CPU üzerinde de otomatik çalışır).

### 2. Depoyu Klonlayın ve Bağımlılıkları Yükleyin
```bash
git clone https://github.com/Sl4sher4/local-rag-system.git
cd local-rag-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Ortam Değişkenlerini Oluşturun
```bash
copy .env.example .env
```

---

## 🚀 Çalıştırma

Tek komutla hem **FastAPI (`http://127.0.0.1:8000`)** arka uç sunucusunu hem de modeller hazır olduğunda **Streamlit (`http://localhost:8501`)** arayüzünü başlatmak için:

```bash
python -u run.py
```
*(Windows üzerinde doğrudan **`baslat.bat`** dosyasına çift tıklayarak da başlatabilirsiniz. Tek bir `Ctrl + C` ile her iki servis ve Qdrant veritabanı kilidi güvenli şekilde kapatılır.)*

### Test ve Prompt Benchmark Araçları
```bash
# 5 fazı, PostgreSQL, Vision, BI, Önbellek ve güvenlik filtrelerini doğrulayan 25 testi çalıştırır
python -m unittest discover -s tests -v

# 32 senaryoluk RAGAS & PostgreSQL Altın Veri Seti Benchmark paketini çalıştırır (--fast: hızlı regresyon)
python eval_golden.py --fast
python eval_golden.py

# Sistem talimatını 8 zorlu halüsinasyon ve saldırı senaryosunda test eder
python eval_prompt.py
```

---

## 📁 Proje Yapısı

```text
local-rag-system/
├── app/
│   ├── main.py                  # FastAPI uç noktaları, /ask/async işçisi ve RAG+SQL+Vision orkestrasyonu
│   ├── ui_notifier.py           # Sekmeler arası arka plan arama takibi ve sesli/görsel bildirim bileşeni
│   ├── bi/
│   │   └── chart_builder.py     # SQL sonuçlarından otomatik Altair İş Zekası (Line/Bar/Donut) grafik üretici
│   ├── core/
│   │   ├── config.py            # Pydantic tabanlı model, PostgreSQL, Vision, Önbellek ve 16K bağlam ayarları
│   │   ├── error_logger.py      # hatalar.md canlı otomatik hata yakalama ve günlükleme katmanı
│   │   └── vram_manager.py      # RTX 4060 (8 GB VRAM) dinamik Ollama model geçiş yöneticisi
│   ├── db/
│   │   ├── postgres.py          # Gömülü/Harici PostgreSQL 16 motoru, PK/FK şema ve READ ONLY SQL kalkanı
│   │   ├── company_seeder.py    # 100 ürün, 500 cari, 25 çalışan, 13.6K hareket, 5 yıllık performans üretici
│   │   ├── text_to_sql.py       # Kendi kendini düzelten (self-correcting) PostgreSQL Text-to-SQL motoru
│   │   └── chat_store.py        # PostgreSQL 'app_meta' şemasında kalıcı çoklu sohbet oturumu yöneticisi
│   ├── export/
│   │   └── report_exporter.py   # Tek tıkla A4 PDF, çok sayfalı Excel (.xlsx) ve Markdown rapor üretici
│   ├── ingestion/
│   │   ├── loader.py            # Sıfır sayfa kayıplı PDF okuyucu + Vision LLM / RapidOCR desteği
│   │   ├── vision_llm.py        # qwen3-vl:4b-instruct okunabilir yazı kontrolü ve el yazısı okuyucu
│   │   ├── multi_loader.py      # DOCX, PPTX, XLSX, CSV, MD, TXT, JPG/PNG/WEBP ve Web URL ayrıştırıcı
│   │   └── chunker.py           # Tablo/başlık koruyucu Parent-Child metin bölücü
│   ├── retrieval/
│   │   ├── tool_router.py       # Ollama Function Calling yönlendirici (RAG vs PostgreSQL vs Hibrit)
│   │   ├── semantic_cache.py    # BGE-M3 kosinüs benzerliği (>=0.96) tabanlı anlamsal önbellek
│   │   ├── embedder.py          # BAAI/bge-m3 Dense + Sparse hibrit vektör üretici
│   │   ├── vector_store.py      # Qdrant RRF birleştirme ve komşu pencere genişletici
│   │   ├── reranker.py          # BAAI/bge-reranker-v2-m3 Cross-Encoder puanlayıcı
│   │   ├── agentic.py           # Eksik kanıtta 2. tur kurtarma araması yapan ajan
│   │   └── page_renderer.py     # PDF ve görseller üzerinde kaynak cümle fosforlama motoru
│   └── generation/
│       ├── relation_checker.py  # Bağlı soru ilişki analizcisi ve konu izolasyon katmanı
│       ├── study_notes.py       # Konu / sayfa aralığı bazlı akademik ders notu ve özet üretici
│       └── llm.py               # Çok kaynaklı (RAG + SQL + Vision) sentez, güvenlik kalkanı ve akış
├── pages/
│   ├── 1_Mayin_Tarlasi.py       # Bekleme molaları için sıfır gecikmeli HTML5/JS mini oyun
│   └── 2_Sirket_Veritabani.py   # Canlı PostgreSQL ER diyagramı, PK/FK tablo şeması ve SQL konsolu
├── tests/
│   └── test_pipeline.py         # 26 kapsamlı birim ve entegrasyon testi
├── ui.py                        # Streamlit kullanıcı arayüzü (BI grafik, Ders Notu, kalıcı oturum, SQL, Vision)
├── run.py                       # FastAPI + PostgreSQL + Qdrant + Streamlit birleşik başlatıcı
├── seed_company_db.py           # Kurumsal PostgreSQL veri setini başlatan/sıfırlayan CLI aracı
├── eval_golden.py               # 32 senaryoluk RAGAS & PostgreSQL Altın Veri Seti benchmark aracı
├── eval_prompt.py               # Otomatik prompt değerlendirme ve kıyaslama aracı
├── instruction.txt              # Canlı düzenlenebilir ana sistem talimatı
├── relation_instruction.txt     # Bağlı soru ve zamir çözümleme talimatı
├── vision_instruction.txt       # Vision LLM okunabilir yazı ve el yazısı çıkarma talimatı
├── PROJE_HIKAYESI_VE_REHBER.md  # Detaylı mimari hikaye ve 23 hata çözüm rehberi
├── requirements.txt             # Python bağımlılıkları
├── .env.example                 # Ortam değişkenleri şablonu
└── LICENSE                      # MIT Lisansı
```

---

## 📄 Lisans
Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.
