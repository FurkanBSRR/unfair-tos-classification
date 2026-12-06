# Sözleşmelerde Adil Olmayan Maddelerin Tespiti (UNFAIR-ToS)

Hizmet sözleşmelerindeki (Terms of Service) cümleleri 8 risk kategorisine göre
çok etiketli olarak sınıflandıran derin öğrenme projesi.

- Veri seti: `coastalcph/lex_glue`, `unfair_tos` alt kümesi (kronolojik train/val/test)
- Modeller: Legal-BERT, RoBERTa, BiLSTM + Attention
- Ortak ölçüm: `src/metrics.py` (Macro-F1 ana, Micro-F1 ikincil)
- Ortam: Google Colab (T4 GPU), `seed = 42`

## Klasör yapısı

```
unfair-tos-classification/
├── notebooks/            # Colab defterleri (01_veri_analizi, 02_transformer_egitimi, ...)
├── src/
│   ├── __init__.py
│   └── metrics.py        # Tüm modellerin ortak ölçüm fonksiyonu
├── demo/                 # Gradio canlı demo (Aşama 4)
├── data/real_world/      # Gerçek dünya test cümleleri (Aşama 6)
├── results/
│   ├── figures/          # Slaytlara girecek PNG grafikler
│   └── metrics/          # Model sonuçları (JSON)
├── report/               # Kısa teknik rapor
├── requirements.txt
└── README.md
```

Model ağırlıkları (checkpoint) depoya konmaz; Google Drive'da
`MyDrive/unfair-tos-classification/checkpoints/` altında tutulur.
