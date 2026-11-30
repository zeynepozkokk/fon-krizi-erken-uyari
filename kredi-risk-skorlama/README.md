# Kredi Risk Skorlama

Bireysel kredi başvurularında temerrüt olasılığını tahmin eden, **açıklanabilir** bir skor kartı yaklaşımı (Python, scikit-learn).

- **Veri:** Sentetik (gelir, borç/gelir oranı, gecikme sayısı, kredi geçmişi, açık kredi sayısı).
- **Model:** Lojistik Regresyon; katsayılar denetime/iş birimine açıklanabilir.
- **Metrikler:** AUC, Gini, KS; olasılık 300-850 skora çevrilir.
- **Çıktılar:** `metrics.txt`, `katsayilar.png`, `score_dagilimi.png`.

```bash
pip install pandas numpy scikit-learn matplotlib
python kredi_risk.py
```
> Not: Sentetik veri; gerçek kredi kararları için kullanılamaz.
