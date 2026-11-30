# Banka Müşteri Kaybı (Churn) Tahmini

Bankacılıkta müşteri kaybını önceden tahmin eden uçtan uca makine öğrenmesi projesi (Python, scikit-learn).

- **Veri:** Gerçek müşteri verisi kullanılmaz; yaş, kıdem, bakiye, ürün sayısı, mobil kullanım, işlem ve şikayet sayısı içeren **sentetik** veri üretilir.
- **Modeller:** Lojistik Regresyon (yorumlanabilir temel model) ve Gradient Boosting karşılaştırılır.
- **Çıktılar:** `metrics.txt` (AUC, precision/recall), `feature_importance.png`.
- **İş değeri:** Riskli müşteriler listelenip elde tutma kampanyası önceliklendirilebilir.

```bash
pip install pandas numpy scikit-learn matplotlib
python churn.py
```
> Not: Sonuçlar sentetik veriye aittir, gerçek banka performansını temsil etmez.
