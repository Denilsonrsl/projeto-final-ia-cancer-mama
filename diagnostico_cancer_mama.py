"""
Diagnóstico de câncer de mama com Aprendizagem de Máquina
Disciplina: Inteligência Artificial (ADS) - Projeto Final
Dataset: Breast Cancer Wisconsin (Diagnostic) - já incluído no scikit-learn
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

SEED = 42

# 1. Dados --------------------------------------------------------------
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target  # 0 = maligno, 1 = benigno
print("Instâncias:", X.shape[0], "| Atributos:", X.shape[1])
print("Distribuição:", y.value_counts().rename({0: "maligno", 1: "benigno"}).to_dict())
print("Valores ausentes:", int(X.isna().sum().sum()))

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

# 2. Modelos ------------------------------------------------------------
modelos = {
    "Regressão Logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "Rede Neural (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=SEED)),
}

# 3. Validação cruzada (10 folds) no conjunto de treino -----------------
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
linhas = []
for nome, m in modelos.items():
    r = cross_validate(m, X_tr, y_tr, cv=cv, scoring=["accuracy", "f1"])
    linhas.append({"Modelo": nome,
                   "Acurácia CV": r["test_accuracy"].mean(),
                   "Desvio": r["test_accuracy"].std(),
                   "F1 CV": r["test_f1"].mean()})
cv_df = pd.DataFrame(linhas)
print("\n=== Validação cruzada (10 folds) ===")
print(cv_df.round(4).to_string(index=False))

# 4. Avaliação final no conjunto de teste -------------------------------
linhas = []
cms = {}
for nome, m in modelos.items():
    m.fit(X_tr, y_tr)
    p = m.predict(X_te)
    cms[nome] = confusion_matrix(y_te, p)
    linhas.append({"Modelo": nome,
                   "Acurácia": accuracy_score(y_te, p),
                   "Precisão": precision_score(y_te, p),
                   "Revocação": recall_score(y_te, p),
                   "F1": f1_score(y_te, p)})
te_df = pd.DataFrame(linhas)
print("\n=== Conjunto de teste (20%) ===")
print(te_df.round(4).to_string(index=False))

# 5. Figuras ------------------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.size": 9})

# 5.1 Comparação de acurácia
fig, ax = plt.subplots(figsize=(4.6, 2.5))
ordem = te_df.sort_values("Acurácia")
ax.barh(ordem["Modelo"], ordem["Acurácia"] * 100, color="#4a7fb5")
for i, v in enumerate(ordem["Acurácia"] * 100):
    ax.text(v + 0.2, i, f"{v:.2f}%", va="center", fontsize=8)
ax.set_xlim(90, 100.5)
ax.set_xlabel("Acurácia no conjunto de teste (%)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig("fig_acuracia.png", dpi=300)
plt.close()

# 5.2 Matriz de confusão do melhor modelo
melhor = te_df.sort_values(["F1", "Acurácia"], ascending=False).iloc[0]["Modelo"]
fig, ax = plt.subplots(figsize=(2.8, 2.5))
ConfusionMatrixDisplay(cms[melhor], display_labels=["Maligno", "Benigno"]).plot(
    ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("Classe prevista")
ax.set_ylabel("Classe real")
plt.tight_layout()
plt.savefig("fig_confusao.png", dpi=300)
plt.close()

# 5.3 Importância dos atributos (Random Forest)
rf = modelos["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(7)
fig, ax = plt.subplots(figsize=(4.6, 2.5))
imp[::-1].plot.barh(ax=ax, color="#5b9a68")
ax.set_xlabel("Importância (Random Forest)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig("fig_importancia.png", dpi=300)
plt.close()

print("\nMelhor modelo (teste):", melhor)
print("Top atributos:\n", imp.round(4).to_string())

# 6. Salvar resultados --------------------------------------------------
cv_df.to_csv("resultados_cv.csv", index=False)
te_df.to_csv("resultados_teste.csv", index=False)
json.dump({"melhor": melhor, "top_atributos": imp.round(4).to_dict(),
           "cm": {k: v.tolist() for k, v in cms.items()}},
          open("resumo.json", "w"), ensure_ascii=False, indent=2)
