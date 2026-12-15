# Sözleşmelerde Adil Olmayan Maddelerin Tespiti (UNFAIR-ToS)

Kullanım koşullarındaki (Terms of Service) her cümleyi okuyup kullanıcı aleyhine olabilecek maddeleri bulan ve türünü söyleyen derin öğrenme projesi. Derin Öğrenme dersi dönem projesi, Aralık 2026.

| Ekip | Öğrenci no | Görev |
|---|---|---|
| Furkan Başarır | 23120205018 | Veri analizi, Transformer modelleri, hata analizi, canlı demo |
| Salih Karabulak | 23120205050 | Proje konusu, BiLSTM + Attention modeli, gerçek dünya verisinin toplanması |

## Problem

Bir cümle 8 risk kategorisinden hiçbirine, birine ya da birkaçına ait olabilir (çok etiketli sınıflandırma). Kategoriler: sorumluluğun sınırlandırılması, tek taraflı fesih, tek taraflı değişiklik, içerik kaldırma, kullanımla sözleşme kabulü, uygulanacak hukuk, yetkili mahkeme, tahkim.

**Araştırma sorusu:** Hukuk metinleriyle önceden eğitilmiş bir model (Legal-BERT), genel bir modele (RoBERTa) ve sıfırdan eğitilen bir modele (BiLSTM + Attention) göre bu görevde gerçekten fark yaratıyor mu?

## Veri seti

- `load_dataset("coastalcph/lex_glue", "unfair_tos")`: 50 kullanım koşulundan 9.414 İngilizce cümle.
- Resmi kronolojik ayrım: train 5.532 · validation 2.275 · test 1.607.
- Cümlelerin yaklaşık %89'u adil (etiketsiz); en nadir kategori tahkim (testte 7 örnek).
- Token uzunluğu: ortanca 33; 256 tokenı aşan test cümlesi %0,12.

## Yöntem

| Ayar | Legal-BERT ve RoBERTa | BiLSTM + Attention |
|---|---|---|
| Önceden eğitilmiş model | `nlpaueb/legal-bert-base-uncased`, `roberta-base` | Yok, sıfırdan |
| Çıkış | 8 nöron + sigmoid | Aynı |
| Kayıp | `BCEWithLogitsLoss` + `pos_weight = √(negatif/pozitif)` | Aynı |
| Optimizasyon | AdamW, lr 3e-5, ısınma %10, fp16 | Adam, lr 1e-3 |
| Batch / epoch | 16 / en fazla 10 | 32 / en fazla 20 |
| Girdi | 256 token, dinamik dolgu | 256 kelime, dinamik dolgu |
| Model seçimi | Validation Macro-F1; 3 epoch gelişme yoksa erken durdurma | Aynı |

Tüm modellerde `seed = 42`; eğitim Google Colab T4 GPU üzerinde. Üç model de aynı ölçüm dosyasıyla (`src/metrics.py`) değerlendirildi.

**Ana metrik Macro-F1:** her kategoriye eşit ağırlık veren F1 ortalaması. LexGLUE ile karşılaştırılabilir olsun diye LexGLUE'nun yöntemiyle hesaplanır (8 kategoriye ek olarak "adil" sütunu). İkincil metrik Micro-F1.

## Sonuçlar (test seti, karar eşiği 0,5)

| Model | Macro-F1 | Micro-F1 | Kaçırılan riskli etiket (186'dan) | LexGLUE Macro-F1 |
|---|---|---|---|---|
| Legal-BERT | **81,4** | **95,6** | 34 | 83,0 |
| RoBERTa | 79,9 | 95,3 | 46 | 79,2 |
| BiLSTM + Attention | 73,2 | 94,0 | 65 | – |

- **Bootstrap (1000 eşleştirilmiş örnekleme, %95 güven aralığı):** Legal-BERT − BiLSTM +8,2 [3,0; 13,2] ve RoBERTa − BiLSTM +6,7 [1,3; 12,1], yani bu farklar anlamlı. Legal-BERT − RoBERTa +1,5 [−1,7; 4,9], yani bu fark kesin değil.
- Modeller arasındaki fark yanlış alarmdan değil, kaçırılan riskli maddelerden geliyor.
- BiLSTM 4. epoch'tan sonra ezberlemeye başlıyor (validation kaybı artıyor).
- **Eşik ayarı:** validation'da seçilen tek ortak eşik (0,75) Legal-BERT'i 82,8'e çıkarıyor. Karşılaştırma adil kalsın diye ana sonuçlar 0,5'te raporlandı.

LexGLUE değerleri: Chalkidis vd. (2022), Tablo 3, UNFAIR-ToS. Makale her model için 5 seed dener ve validation'da en iyisini raporlar; biz tek seed kullandık.

### Gerçek dünya testi

Discord, Spotify ve Reddit'in güncel kullanım koşullarından 45 cümle (29 riskli, 16 adil; erişim 8 Aralık 2026). Sözleşme metinlerinin tamamı depoya konmadı; `data/real_world/` altında yalnızca cümleler, kaynak bağlantıları ve etiketler var.

| Model | Macro-F1 | Micro-F1 | Adil/riskli doğruluk |
|---|---|---|---|
| Legal-BERT | 72,0 | 72,9 | 77,8 |
| RoBERTa | 73,5 | 75,0 | 82,2 |
| BiLSTM + Attention | 67,4 | 68,1 | 68,9 |

Başarı orijinal teste göre yaklaşık %10 düşüyor. Model en çok dolaylı sorumluluk reddi ifadelerini ("we cannot guarantee…"), bağlama bağlı cümleleri ve 2017 verisinde olmayan yeni madde türlerini kaçırıyor. Etiketlemeyi tek kişi, yapay zekâ desteğiyle yaptı; bu yüzden etiketleyiciler arası uyum (Cohen's kappa) hesaplanamadı.

## Canlı demo

`notebooks/04_demo.ipynb` Gradio arayüzü açar (Legal-BERT, eşik 0,75). Kullanıcının yapıştırdığı paragrafı cümlelere böler, riskli cümleleri türü ve güven skoruyla işaretler, altta özet verir. İngilizce olmayan metinde (ör. Türkçe) tahmin yerine uyarı gösterir (`langdetect`, `DetectorFactory.seed = 0`). Bağlantı (`gradio.live`) yalnızca Colab oturumu açıkken çalışır.

## Çalıştırma sırası (Google Colab, T4 GPU)

| Defter | Ne yapar |
|---|---|
| `01_veri_analizi.ipynb` | Kurulum, sınıf dağılımı, token uzunlukları, `src/metrics.py` doğrulaması |
| `02_transformer_egitimi.ipynb` | Legal-BERT ve RoBERTa eğitimi ve test sonuçları |
| `03_hata_analizi.ipynb` | Kayıp grafikleri, kategori bazında F1, hata örnekleri, bootstrap, eşik ayarı |
| `04_demo.ipynb` | Gradio canlı demo |
| `05_bilstm_attention.ipynb` | BiLSTM + Attention eğitimi ve dikkat görselleştirmesi |
| `06_gercek_dunya_testi.ipynb` | Üç modelin güncel kullanım koşullarındaki sonuçları |

03, 04 ve 06 numaralı defterler eğitilmiş modelleri Google Drive'dan okur (`MyDrive/unfair-tos-classification/checkpoints/`). Model ağırlıkları boyutları yüzünden depoda yok; bu defterleri çalıştırmadan önce 02 ve 05 çalıştırılmalı.

## Klasör yapısı

```
unfair-tos-classification/
├── notebooks/          # 01-06 Colab defterleri
├── src/metrics.py      # Tüm modellerin ortak ölçüm fonksiyonu
├── data/real_world/    # Gerçek dünya test cümleleri, kaynaklar, etiketler
├── results/
│   ├── figures/        # Grafikler (PNG)
│   └── metrics/        # Sonuçlar (JSON/CSV)
├── report/             # Teknik rapor ve sunum (PDF)
├── requirements.txt
└── README.md
```

## Sınırlılıklar

- Her model tek seed ile eğitildi.
- Veri ve modeller yalnızca İngilizce.
- Nadir kategorilerde test örneği az (tahkim: 7); bu kategorilerin skorları oynak.
- 33 test cümlesi train setinde de geçiyor (%2, 32'si sıradan adil cümle); resmi ayrım değiştirilmedi.
- Gerçek dünya testi küçük (45 cümle) ve tek etiketleyicili.

## Kaynaklar

- Lippi, M., Pałka, P., Contissa, G., Lagioia, F., Micklitz, H.-W., Sartor, G., Torroni, P. (2019). CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service. *Artificial Intelligence and Law*, 27(2), 117–139. https://doi.org/10.1007/s10506-019-09243-2
- Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., Androutsopoulos, I. (2020). LEGAL-BERT: The Muppets straight out of Law School. *Findings of EMNLP 2020*, 2898–2904. https://doi.org/10.18653/v1/2020.findings-emnlp.261
- Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., Aletras, N. (2022). LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. *ACL 2022*, 4310–4330. https://doi.org/10.18653/v1/2022.acl-long.297
- Veri seti: https://huggingface.co/datasets/coastalcph/lex_glue
