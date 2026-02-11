# TwinQuestion

Grafikli ikiz soru üretimi için FastAPI tabanlı web arayüzü.

## Özellikler
- Konu girerek soru üretimi
- Çözüm adımları ve şıklar
- Matplotlib ile otomatik grafik üretimi
- Yerel LLM adaptörü (stub) ile hızlı başlangıç
- PDF tabanlı RAG (çıktı sorular üzerinden cevap/ikiz soru üretimi)

## Kurulum

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
uvicorn app.main:app --reload
```

Tarayıcıda: http://127.0.0.1:8000

## API Kullanımı

- `POST /api/generate`
	- Body: `{ "topic": "Parabol", "subject": "MATEMATİK" }`

- `POST /api/answer`
	- Body: `{ "question": "...", "subject": "TARİH" }`

- `POST /api/index`
	- Body: boş

## Yerel LLM Adaptörü

`app/llm_local.py` içinde yerel model entegrasyonunu yapabilirsiniz.
Varsayılan olarak `LOCAL_LLM_MODE=stub` ile örnek JSON döner.

`.env.example` içeriğini `.env` olarak kopyalayıp düzenleyin.

## RAG için PDF Indexleme

1) PDF dosyalarını şu klasöre kopyalayın:
	- data/pdfs

2) Sayfa ve konu kuralları için yapılandırma:
	- data/pdf_config.json (başlangıç sayfaları + cevap anahtarı başlangıcı)

3) Index oluşturma (CLI):

```bash
python -m app.build_index
```

4) Web arayüzünden: "PDF Index Oluştur" butonuna basın.

## Sınav + Ders Bazlı Kullanım

Arayüzde sınav seçerek sadece o sınavın indexleri üzerinde arama yapabilirsiniz.
Konu alanı (ders) ile birlikte her sınav+ders için ayrı `.npz` dosyası oluşturulur.
API tarafında `exam` ve `subject` alanlarını birlikte gönderebilirsiniz.

Not: Index çıktıları `data/index.npz` ve `data/docs.json` olarak kaydedilir.
