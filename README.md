# 🧠 Lokal Hibrit RAG & Öz-Denetimli Kanıt Sistemi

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
- **🖍️ Görsel Kanıt & Çevrimdışı OCR:**
  - Taranmış (resim tabanlı) PDF sayfalarını `RapidOCR (ONNX Runtime)` ile otomatik algılayıp metne dönüştürür.
  - Üretilen her cevabın kaynağına (`[belge.pdf, Sayfa X]`) tıklandığında `PyMuPDF` tabanlı görüntüleyici gerçek PDF sayfasını yüksek çözünürlüklü render eder ve **bilginin alındığı satırları sarı fosforlu kalemle vurgular**.
- **🛡️ Güvenlik & Otomatik Değerlendirme (Benchmark):**
  - **Çift Katmanlı Prompt Injection Kalkanı:** Girdi dezenfeksiyonu + `<zorunlu_denetim>` *Sandwich Defense* mimarisi ve yüklemelerde *Path Traversal* koruması.
  - **Çok Formatlı Yükleme:** PDF, DOCX, PPTX, XLSX, CSV, Markdown, TXT ve canlı Web URL ayrıştırma.
  - **`eval_prompt.py`:** Sistem talimatlarını halüsinasyon, dil kuralı ve prompt injection tuzaklarından oluşan 8 senaryoda otomatik test eden değerlendirme aracı.

---

## 🏗️ Sistem Mimarisi

```text
[PDF / DOCX / PPTX / XLSX / CSV / Web URL]
                    │
                    ▼
   1. Yükleme & Otomatik Lokal OCR (PyMuPDF4LLM + RapidOCR ONNX)
                    │
                    ▼
   2. Başlık/Tablo Koruyucu Parent-Child Chunker (600 -> 2000 kr)
                    │
                    ▼
   3. Hibrit Vektörleme (BAAI/bge-m3: Dense + Sparse) ──► Qdrant RRF
                    │
                    ▼
   4. Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)
      └──► [Düşük Kanıt Skoru?] ──► Agentic 2. Tur Kurtarma Araması
                    │
                    ▼
   5. Güvenlik Kalkanı (Sandwich Defense) + Ollama (Qwen2.5:7b, 16K ctx)
                    │
                    ▼
   6. Kaynak Atıflı Yanıt + Sarı Fosforlu Orijinal PDF Sayfa Kanıtı (Streamlit UI)
```

---

## ⚙️ Kurulum

### 1. Ön Gereksinimler
- **Python 3.11 / 3.12**
- **[Ollama](https://ollama.com/)** kurulu olmalı ve varsayılan LLM indirilmiş olmalıdır:
  ```bash
  ollama pull qwen2.5:7b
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
# 5 fazı ve güvenlik filtrelerini doğrulayan test paketini çalıştırır
python -m unittest discover -s tests

# Sistem talimatını 8 zorlu halüsinasyon ve saldırı senaryosunda test eder
python eval_prompt.py
```

---

## 📁 Proje Yapısı

```text
local-rag-system/
├── app/
│   ├── main.py                  # FastAPI uç noktaları ve arama/yükleme orkestrasyonu
│   ├── core/
│   │   ├── config.py            # Pydantic tabanlı model, bağlam (16K) ve OCR ayarları
│   │   └── error_logger.py      # Yapılandırılmış hata yakalama ve günlükleme katmanı
│   ├── ingestion/
│   │   ├── loader.py            # Sıfır sayfa kayıplı PDF okuyucu + otomatik RapidOCR
│   │   ├── multi_loader.py      # DOCX, PPTX, XLSX, CSV, MD, TXT ve Web URL ayrıştırıcı
│   │   └── chunker.py           # Tablo/başlık koruyucu Parent-Child metin bölücü
│   ├── retrieval/
│   │   ├── embedder.py          # BAAI/bge-m3 Dense + Sparse hibrit vektör üretici
│   │   ├── vector_store.py      # Qdrant RRF birleştirme ve komşu pencere genişletici
│   │   ├── reranker.py          # BAAI/bge-reranker-v2-m3 Cross-Encoder puanlayıcı
│   │   ├── agentic.py           # Eksik kanıtta 2. tur kurtarma araması yapan ajan
│   │   └── page_renderer.py     # PDF sayfası üzerinde kaynak cümle fosforlama motoru
│   └── generation/
│       └── llm.py               # Çift dilli sorgu genişletme, güvenlik kalkanı ve Ollama akışı
├── pages/
│   └── 1_Mayin_Tarlasi.py       # Bekleme molaları için sıfır gecikmeli HTML5/JS mini oyun
├── tests/
│   └── test_pipeline.py         # Uçtan uca birim ve entegrasyon testleri
├── ui.py                        # Streamlit kullanıcı arayüzü (canlı akış ve görsel kanıt)
├── run.py                       # FastAPI + Streamlit birleşik süreç yöneticisi
├── eval_prompt.py               # Otomatik prompt değerlendirme ve kıyaslama aracı
├── instruction.txt              # Canlı düzenlenebilir sistem talimatı
├── PROJE_HIKAYESI_VE_REHBER.md  # Detaylı mimari hikaye ve 23 hata çözüm rehberi
├── requirements.txt             # Python bağımlılıkları
├── .env.example                 # Ortam değişkenleri şablonu
└── LICENSE                      # MIT Lisansı
```

---

## 📄 Lisans
Bu proje [MIT Lisansı](LICENSE) kapsamında lisanslanmıştır.
