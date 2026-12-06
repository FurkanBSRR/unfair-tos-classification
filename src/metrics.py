"""
Ortak ölçüm dosyası: projedeki TÜM modeller (Legal-BERT, RoBERTa, BiLSTM+Attention)
bu dosyadaki compute_metrics() ile ölçülür. Böylece skorlar birebir karşılaştırılabilir.

Girdi biçimi: "multi-hot" matris.
    Her cümle 8 uzunlukta 0/1 vektördür; i. sütun 1 ise cümle i. kategoriye aittir.
    Hepsi 0 ise cümle "adil" (etiketsiz) demektir.

İki tür skor üretir:
    1) LexGLUE usulü (ana skor, makalelerle karşılaştırma için):
       8 kategoriye 9. bir "Adil (etiketsiz)" sütunu eklenir, öyle ölçülür.
       Kaynak: github.com/coastalcph/lex-glue -> experiments/unfair_tos.py, compute_metrics
    2) Sadece 8 risk kategorisi (ek skor):
       "Adil" sütunu olmadan, yalnızca riskli maddeleri ne kadar iyi bulduğumuzu gösterir.
"""

import json

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

# Veri setindeki sıra (dataset.features["labels"].feature.names ile aynı olmalı)
LABEL_NAMES = [
    "Limitation of liability",
    "Unilateral termination",
    "Unilateral change",
    "Content removal",
    "Contract by using",
    "Choice of law",
    "Jurisdiction",
    "Arbitration",
]

LABEL_NAMES_TR = [
    "Sorumluluğun sınırlandırılması",
    "Tek taraflı fesih",
    "Tek taraflı değişiklik",
    "İçerik kaldırma",
    "Kullanımla sözleşme kabulü",
    "Uygulanacak hukuk",
    "Yetkili mahkeme",
    "Tahkim",
]

FAIR_NAME = "Adil (etiketsiz)"


def to_multi_hot(label_lists, num_labels=len(LABEL_NAMES)):
    """[[0, 3], [], [7]] gibi etiket listelerini 0/1 matrisine çevirir."""
    y = np.zeros((len(label_lists), num_labels), dtype=np.int32)
    for i, labels in enumerate(label_lists):
        for j in labels:
            y[i, j] = 1
    return y


def probs_to_preds(probs, threshold=0.5):
    """Modelin 0-1 arası olasılıklarını 0/1 tahmine çevirir (LexGLUE gibi: > 0.5)."""
    return (np.asarray(probs) > threshold).astype(np.int32)


def add_fair_column(y):
    """Sona 9. sütun ekler: hiçbir kategori yoksa 1 (adil), varsa 0."""
    y = np.asarray(y, dtype=np.int32)
    fair = (y.sum(axis=1) == 0).astype(np.int32)[:, None]
    return np.hstack([y, fair])


def compute_metrics(y_true, y_pred, label_names=None):
    """
    y_true, y_pred: (cümle sayısı, 8) boyutunda 0/1 matrisler.
    Döndürür: skorları içeren sözlük (JSON'a kaydedilebilir).
    """
    if label_names is None:
        label_names = LABEL_NAMES_TR
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)
    assert y_true.shape == y_pred.shape, "y_true ve y_pred aynı boyutta olmalı"
    assert y_true.shape[1] == len(label_names), "Sütun sayısı kategori sayısıyla eşleşmeli"

    # 1) LexGLUE usulü: 9 sütun (8 kategori + adil)
    yt9, yp9 = add_fair_column(y_true), add_fair_column(y_pred)
    macro_f1 = f1_score(yt9, yp9, average="macro", zero_division=0)
    micro_f1 = f1_score(yt9, yp9, average="micro", zero_division=0)

    # 2) Sadece 8 risk kategorisi
    macro_f1_8 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro_f1_8 = f1_score(y_true, y_pred, average="micro", zero_division=0)

    # 3) Kategori bazında Precision / Recall / F1 (9 satır: 8 kategori + adil)
    p, r, f, support = precision_recall_fscore_support(
        yt9, yp9, average=None, zero_division=0
    )
    names = list(label_names) + [FAIR_NAME]
    per_class = [
        {
            "kategori": names[i],
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "destek": int(support[i]),  # test setinde o kategoriden kaç cümle var
        }
        for i in range(len(names))
    ]

    return {
        "macro_f1": float(macro_f1),      # ANA METRİK (LexGLUE usulü)
        "micro_f1": float(micro_f1),      # İKİNCİL METRİK (LexGLUE usulü)
        "macro_f1_8": float(macro_f1_8),  # Sadece 8 risk kategorisi
        "micro_f1_8": float(micro_f1_8),
        "per_class": per_class,
        "n_samples": int(y_true.shape[0]),
    }


def format_report(results):
    """Sonuçları ekrana okunaklı bir tablo olarak yazdırmak için metin üretir."""
    lines = [
        f"Macro-F1 (ana, LexGLUE) : {results['macro_f1']:.4f}",
        f"Micro-F1 (LexGLUE)      : {results['micro_f1']:.4f}",
        f"Macro-F1 (8 kategori)   : {results['macro_f1_8']:.4f}",
        f"Micro-F1 (8 kategori)   : {results['micro_f1_8']:.4f}",
        "",
        f"{'Kategori':<32}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Destek':>8}",
        "-" * 70,
    ]
    for row in results["per_class"]:
        lines.append(
            f"{row['kategori']:<32}{row['precision']:>10.3f}{row['recall']:>10.3f}"
            f"{row['f1']:>10.3f}{row['destek']:>8d}"
        )
    return "\n".join(lines)


def save_results(results, path):
    """Sonuçları JSON olarak kaydeder (ör. results/metrics/roberta_test.json)."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
