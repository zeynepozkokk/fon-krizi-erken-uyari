"""Kredi temerrüt (default) risk skorlama - sentetik veri, açıklanabilir model.
Çalıştır: python kredi_risk.py -> metrics.txt, katsayilar.png, score_dagilimi.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
rng = np.random.default_rng(7); n = 8000
df = pd.DataFrame({
 "yas": rng.integers(21, 70, n), "aylik_gelir": rng.lognormal(10.6, .4, n).round(0),
 "borc_gelir_orani": rng.beta(2, 5, n), "gecikme_sayisi": rng.poisson(.6, n),
 "kredi_gecmisi_yil": rng.integers(0, 25, n), "acik_kredi_sayisi": rng.integers(0, 8, n)})
z = (-2.4 + 3.2*df.borc_gelir_orani + 0.55*df.gecikme_sayisi - 0.06*df.kredi_gecmisi_yil
     - 0.00002*df.aylik_gelir + 0.12*df.acik_kredi_sayisi + rng.normal(0, .5, n))
df["temerrut"] = (1/(1+np.exp(-z)) > rng.random(n)).astype(int)
X, y = df.drop(columns="temerrut"), df.temerrut
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=1)
sc = StandardScaler().fit(Xtr); m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
p = m.predict_proba(sc.transform(Xte))[:,1]
auc = roc_auc_score(yte, p); gini = 2*auc-1
ks = max(abs(a-b) for a,b in zip(*[np.cumsum(np.histogram(p[yte==k], bins=100, range=(0,1))[0])/ (yte==k).sum() for k in (0,1)]))
# 300-850 arası skor
score = (850 - 550*p).round().astype(int)
out = f"Temerrut orani: {y.mean():.1%}\nAUC: {auc:.3f}\nGini: {gini:.3f}\nKS: {ks:.3f}\nOrtalama skor: {score.mean():.0f}\n"
open("metrics.txt","w").write(out); print(out)
pd.Series(m.coef_[0], X.columns).sort_values().plot.barh(title="Standart katsayılar (açıklanabilirlik)")
plt.tight_layout(); plt.savefig("katsayilar.png", dpi=120); plt.clf()
plt.hist(score[yte==0], 40, alpha=.6, label="Temerrüt yok"); plt.hist(score[yte==1], 40, alpha=.6, label="Temerrüt")
plt.legend(); plt.title("Kredi skoru dağılımı"); plt.savefig("score_dagilimi.png", dpi=120)
