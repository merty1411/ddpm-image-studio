# DDPM Image Studio

Denoising Diffusion Probabilistic Models (DDPM) çalışma mantığını görselleştiren, önceden eğitilmiş `google/ddpm-cifar10-32` modelini kullanan interaktif Streamlit uygulaması.

## Özellikler

- **Genel Bakış:** İleri ve geri difüzyon süreçlerinin özeti.
- **Görüntü Üretimi:** Rastgele Gauss gürültüsünden `32 × 32` CIFAR-10 tarzı görüntü üretimi ve PNG indirme.
- **İleri Süreç (Forward Diffusion):** Hazır görseller veya yüklenen görüntüler üzerinde seçilen zaman adımında (`t`) kademeli Gauss gürültüsü ekleme.
- **Geri Süreç (Reverse Diffusion):** Örnekleme sürecindeki ara adımların ve nihai çıktının görselleştirilmesi.
- **Teorik Bilgiler:** Gauss gürültüsü, ileri/geri süreç denklemleri, gürültü tahmini kayıp fonksiyonu ve U-Net mimarisi açıklamaları.

## Kurulum ve Çalıştırma

Proje sanal ortamı (`.venv`) hazır değilse:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Uygulamayı başlatmak için:

```bash
.venv/bin/streamlit run app.py
```

Alternatif olarak sanal ortamı aktifleştirip çalıştırabilirsiniz:

```bash
source .venv/bin/activate
streamlit run app.py
```

> **Not:** İlk çalıştırmada `google/ddpm-cifar10-32` modeli Hugging Face üzerinden indirilecektir.

