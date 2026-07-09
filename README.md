# TC Kimlik Kartı Güvenlik Öğesi Doğrulama

Bir TC kimlik kartının dört güvenlik öğesini doğrulayıp gerçek/sahte kararı üreten pipeline:

| Öğe | Yüz | Girdi | Yöntem |
|---|---|---|---|
| **Giyoş** (Guilloche) | Ön | Foto | Siamese ağ ile gerçek referansa benzerlik |
| **Mikro Yazı** (Microprint) | Arka | Foto | Referans-tabanlı VLM karşılaştırması (Qwen2.5-VL) |
| **Hologram** (DOVID) | Ön | Video | Video boyunca kroma-tutarsızlık (kinegram hilal ROI) |
| **OVI** (Optik Değişken Mürekkep) | Arka | Video | Merkez bandın ortalama renk doygunluğu (renk-kayması) |

Hologram ve OVI fizik gereği **video** ister (kartı eğince renk oynar); giyoş ve mikro yazı tek fotoğrafla çalışır.

## Kurulum

```bash
cd tra_tech
pip install -r requirements.txt
pip install docaligner-docsaid          # kart köşesi tespiti

export HF_TOKEN=...                      # mikro yazı VLM için gerekli
```

## Proje Yapısı

```
tra_tech/
├── verify_card.py              # ANA giriş: 4 öğeyi birden doğrula
├── configs/
│   ├── layouts/
│   │   ├── tur.yaml            # TC kart boyutu, ROI koordinatları, kalite eşikleri
│   │   └── <ulke>.yaml         # giyoş eğitim verisi için diğer ülke layout'ları
│   └── references/
│       ├── guilloche_tur.png   # giyoş gerçek referans crop
│       └── microprint_tur.png  # mikro yazı gerçek referans crop
├── data/
│   ├── raw/                    # ham fotoğraflar
│   ├── video/                  # ham videolar
│   ├── interim/                # debug ara görüntüler / kesilen crop'lar
│   └── crops/                  # giyoş eğitim crop'ları
├── models/
│   └── guilloche_siamese.pt    # eğitilmiş giyoş modeli
├── scripts/                    # tek tek denemek için CLI'lar (bkz. aşağı)
│   ├── verify_guilloche.py
│   ├── verify_microprint.py
│   ├── score_hologram.py
│   ├── score_ovi.py
│   ├── run_pipeline.py         # tek foto → giyoş crop preprocessing
│   ├── measure_roi.py          # rectify kart üstünde ROI koordinatı ölç
│   └── inspect_docaligner.py
└── src/
    ├── preprocessing/          # localize, rectify, crop, normalize, quality, video, card_pipeline, layout
    ├── scoring/                # hologram_score, ovi_score, microprint_vlm
    ├── ml/                     # giyoş Siamese: model, dataset, train, build_dataset
    └── pipeline/
        └── verify.py           # 4 öğeyi orkestre eden çekirdek mantık
```

**Ayrım:** `scripts/` = tek adımı denemek için ince CLI'lar; `src/` = pipeline'a giren çekirdek mantık; `verify_card.py` = tümünü birleştiren kök giriş.

## Kullanım — Birleşik Doğrulama

`verify_card.py`'ye hangi dosyaları verirsen o öğeler çalışır (dördü de opsiyonel):

```bash
python verify_card.py \
  --front-image data/raw/on_yuz.jpeg \
  --back-image  data/raw/arka.jpeg \
  --front-video data/video/video3/og.mp4 \
  --back-video  data/video/video3/ag.mp4 \
  --name video3
```

Çıktı: her öğe için sonuç tablosu + güvenlik-öncelikli genel karar
(herhangi biri SAHTE → SAHTE; hepsi GERÇEK → GERÇEK). Kesilen crop'lar
`data/interim/<name>/` altına kaydedilir.

Eşikleri geçersiz kılmak için: `--guilloche-th 0.55 --hologram-th 0.15 --ovi-th 20.0`.
Mikro yazı VLM'ini atlamak için: `--skip-microprint`.

## Kullanım — Tek Öğe (scripts/)

```bash
# Giyoş: gerçek referansa benzerlik
python scripts/verify_guilloche.py --reference data/raw/on_yuz6.jpeg --image-dir data/raw

# Mikro yazı: referans-tabanlı VLM (HF_TOKEN gerekli)
python scripts/verify_microprint.py --image data/raw/arka.jpeg

# Hologram: ön yüz videosundan
python scripts/score_hologram.py --video data/video/video3/og.mp4 --region hologram

# OVI: arka yüz videosundan
python scripts/score_ovi.py --video data/video/video3/ag.mp4 --region ovi
```

## Giyoş Modelini Eğitme

Giyoş için hazır model yok — çok ülkeli crop verisiyle Siamese (contrastive) eğitilir:

```bash
# 1. crop dataset üret (kişi bazlı en keskin crop'lar)
python src/ml/build_dataset.py --raw-dir data/raw --crops-dir data/crops

# 2. eğit (bir ülke holdout ile genelleme ölçülür)
python src/ml/train.py --root data/crops --holdout svk --out models/guilloche_siamese.pt
```

## ROI Layout ve Eşikler

ROI koordinatları ve kalite eşikleri `configs/layouts/tur.yaml` içinde. Yeni bir
bölge ölçmek için pipeline'ı `--debug` ile çalıştırıp rectify görüntüsü üzerinde:

```bash
python scripts/run_pipeline.py data/raw/my_card.jpg --debug
python scripts/measure_roi.py data/interim/my_card_2_rectified.jpg
```

Basılan x/y/w/h değerlerini `tur.yaml`'daki ilgili `regions` bölümüne gir.

Kalite kapısı (`quality`): Laplacian varyansı `< 80` veya kart genişliği `< 250px`
ise görüntü **yetersiz** sayılır — bu "sahte" demek değildir, tekrar çekim gerekir.
Hologram/mikro yazı/OVI ROI'larında kalite kapısı ve normalize kapalıdır (minik
metni/renk sinyalini bozmamak için).

## Notlar ve Sınırlamalar

- **Mikro yazı** yerel gürültü skorlaması yerine VLM kullanır; daha güçlü bir VLM ile
  daha iyi sonuç alınabilir.
- **OVI/Hologram** için kart yeterince eğilmeli (renk-kayması gözlemi fizik gereği).
  Yetersiz hareket gerçek kartı da "sahte" gösterebilir.
- Elde sınırlı sayıda gerçek/sahte TC örneği olduğundan eşikler kalibrasyon
  amaçlıdır; daha fazla veriyle sıkılaştırılabilir.
