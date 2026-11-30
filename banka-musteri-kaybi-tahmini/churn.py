"""Banka müşteri kaybı (churn) tahmini - sentetik veri ile uçtan uca örnek.
Çalıştır: python churn.py  -> metrics.txt, feature_importance.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
rng = np.random.default_rng(42); n = 6000
df = pd.DataFrame({
 "yas": rng.integers(18, 75, n), "tenure_ay": rng.integers(1, 180, n),
 "bakiye": rng.gamma(2, 15000, n).round(0), "urun_sayisi": rng.integers(1, 6, n),
 "mobil_aktif": rng.integers(0, 2, n), "aylik_islem": rng.poisson(14, n),
 "sikayet_sayisi": rng.poisson(0.4, n)})
z = (0.4 + 0.9*df.sikayet_sayisi - 0.05*df.aylik_islem - 0.6*df.mobil_aktif
     - 0.015*df.tenure_ay - 0.3*df.urun_sayisi + 0.000008*df.bakiye + rng.normal(0, .6, n))
df["churn"] = (1/(1+np.exp(-z)) > rng.random(n)).astype(int)
X, y = df.drop(columns="churn"), df.churn
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=1)
gb = GradientBoostingClassifier(random_state=1).fit(Xtr, ytr)
lr = LogisticRegression(max_iter=2000).fit((Xtr-Xtr.mean())/Xtr.std(), ytr)
auc_gb = roc_auc_score(yte, gb.predict_proba(Xte)[:,1])
auc_lr = roc_auc_score(yte, lr.predict_proba((Xte-Xtr.mean())/Xtr.std())[:,1])
out = f"Churn orani: {y.mean():.1%}\nAUC GradientBoosting: {auc_gb:.3f}\nAUC LogisticRegression: {auc_lr:.3f}\n\n"
out += classification_report(yte, gb.predict(Xte))
open("metrics.txt","w").write(out); print(out)
imp = pd.Series(gb.feature_importances_, X.columns).sort_values()
imp.plot.barh(title="Özellik önemi (churn)"); plt.tight_layout(); plt.savefig("feature_importance.png", dpi=120)
