"""Fase 1b + Fase 2: preprocesamiento diferencial, entrenamiento y cuadro comparativo.

Modelos: Arbol de Decision (caja blanca), Random Forest y SVM (cajas negras).
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import cross_validate, GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figuras"; FIG.mkdir(exist_ok=True)
MOD = ROOT / "modelos"; MOD.mkdir(exist_ok=True)
(ROOT / "resultados").mkdir(exist_ok=True)
SEED = 42

df = pd.read_csv(ROOT / "data" / "dataset_modelo.csv")
print("Dimensiones:", df.shape)

# ---------------- Matriz de correlacion (sobre variables numericas) ----------
num_all = df.drop(columns=["RUC", "FORMA_SOCIETARIA"])
plt.figure(figsize=(11, 9))
sns.heatmap(num_all.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            annot_kws={"size": 7}, cbar_kws={"shrink": .8})
plt.title("Matriz de correlación de Pearson")
plt.tight_layout(); plt.savefig(FIG / "matriz_correlacion.png", dpi=150); plt.close()

# ---------------- Limpieza / seleccion de variables -------------------------
# ANIOS_DESDE_ULT_CAMBIO es redundante con ANTIGUEDAD_ANIOS (r ~ 1) -> se elimina.
# RUC es un identificador -> se elimina (correlaciona con la antiguedad por su numeracion).
# Las formas societarias poco frecuentes (<1%) se agrupan en "OTRAS".
freq = df.FORMA_SOCIETARIA.value_counts(normalize=True)
raras = freq[freq < 0.01].index
df["FORMA_SOCIETARIA"] = df.FORMA_SOCIETARIA.where(~df.FORMA_SOCIETARIA.isin(raras), "OTRAS")
joblib.dump(sorted(df.FORMA_SOCIETARIA.unique()), MOD / "formas_societarias.pkl")

NUM = ["N_PERSONAS", "N_SOCIOS", "N_REPRESENTANTES", "N_ORGANOS", "PCT_EXTRANJEROS",
       "ANTIGUEDAD_ANIOS", "MAX_EMPRESAS_POR_PERSONA", "N_VINCULOS_SANCIONADOS",
       "N_PENALIDADES", "MONTO_PENALIDADES", "N_CONTRATOS_PENALIZADOS"]
CAT = ["FORMA_SOCIETARIA"]
X, y = df[NUM + CAT], df["SANCIONADO"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
X_tr.assign(SANCIONADO=y_tr).to_csv(ROOT / "data" / "train.csv", index=False)
X_te.assign(SANCIONADO=y_te).to_csv(ROOT / "data" / "test.csv", index=False)

# Datos dispersos: One-Hot produce matriz dispersa; los conteos de penalidades/vinculos
# son ~97% ceros (dispersion estructural, no faltantes) -> se conservan como 0.
sparsity = (X_tr[NUM] == 0).mean().round(3)
print("Proporcion de ceros por variable:\n", sparsity)

# ---------------- Escalado diferencial ---------------------------------------
# Arboles/RF: invariantes a transformaciones monotonas -> sin escalado.
# SVM: depende de distancias -> log1p (reduce asimetria) + estandarizacion z.
prep_arbol = ColumnTransformer([
    ("num", "passthrough", NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CAT)])
prep_svm = ColumnTransformer([
    ("num", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                      ("z", StandardScaler())]), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CAT)])

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

# Arbol: se elige max_depth por CV (auditoria de sobreajuste)
prof = []
for d in range(2, 16):
    m = Pipeline([("prep", prep_arbol), ("clf", DecisionTreeClassifier(
        max_depth=d, class_weight="balanced", min_samples_leaf=20, random_state=SEED))])
    r = cross_validate(m, X_tr, y_tr, cv=cv, scoring="f1", return_train_score=True)
    prof.append((d, r["train_score"].mean(), r["test_score"].mean()))
prof = pd.DataFrame(prof, columns=["max_depth", "f1_train", "f1_val"])
best_depth = int(prof.loc[prof.f1_val.idxmax(), "max_depth"])
# por explicabilidad se limita a <= 6 niveles si la perdida es < 1 punto de F1
cand = prof[(prof.max_depth <= 6) & (prof.f1_val >= prof.f1_val.max() - 0.01)]
if len(cand):
    best_depth = int(cand.max_depth.min())
plt.figure(figsize=(7, 4))
plt.plot(prof.max_depth, prof.f1_train, "o-", label="Entrenamiento")
plt.plot(prof.max_depth, prof.f1_val, "s-", label="Validación (CV 5)")
plt.axvline(best_depth, ls="--", c="gray"); plt.xlabel("max_depth"); plt.ylabel("F1")
plt.title("Árbol de decisión: curva de complejidad"); plt.legend(); plt.tight_layout()
plt.savefig(FIG / "arbol_max_depth.png", dpi=150); plt.close()
print(prof.round(3)); print("max_depth elegido:", best_depth)

# SVM: ajuste de C y gamma en submuestra (costo O(n^2))
sub = X_tr.sample(6000, random_state=SEED)
gs = GridSearchCV(Pipeline([("prep", prep_svm), ("clf", SVC(kernel="rbf", class_weight="balanced"))]),
                  {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.1]},
                  scoring="f1", cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=-1)
gs.fit(sub, y_tr.loc[sub.index])
print("SVM mejores parametros:", gs.best_params_, round(gs.best_score_, 3))
svm_C, svm_g = gs.best_params_["clf__C"], gs.best_params_["clf__gamma"]

modelos = {
    "Árbol de Decisión": Pipeline([("prep", prep_arbol), ("clf", DecisionTreeClassifier(
        max_depth=best_depth, class_weight="balanced", min_samples_leaf=20, random_state=SEED))]),
    "Random Forest": Pipeline([("prep", prep_arbol), ("clf", RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED))]),
    "SVM (RBF)": Pipeline([("prep", prep_svm), ("clf", SVC(
        kernel="rbf", C=svm_C, gamma=svm_g, class_weight="balanced", probability=True, random_state=SEED))]),
}
explic = {"Árbol de Decisión": "Alto", "Random Forest": "Medio", "SVM (RBF)": "Bajo"}

filas, fig_cm = [], plt.figure(figsize=(13, 4))
for i, (nom, m) in enumerate(modelos.items()):
    t0 = time.perf_counter(); m.fit(X_tr, y_tr); t_fit = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = m.predict(X_te); t_inf = time.perf_counter() - t0
    proba = m.predict_proba(X_te)[:, 1]
    filas.append({"Modelo": nom,
                  "Accuracy": accuracy_score(y_te, pred),
                  "Precisión": precision_score(y_te, pred),
                  "Recall": recall_score(y_te, pred),
                  "F1-Score": f1_score(y_te, pred),
                  "ROC-AUC": roc_auc_score(y_te, proba),
                  "T. entrenamiento (s)": t_fit,
                  "T. inferencia (s)": t_inf,
                  "Explicabilidad": explic[nom]})
    ax = fig_cm.add_subplot(1, 3, i + 1)
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=["No sanc.", "Sanc."]).plot(
        ax=ax, colorbar=False, cmap="Blues"); ax.set_title(nom)
    joblib.dump(m, MOD / f"{['arbol','rf','svm'][i]}.joblib", compress=3)
fig_cm.tight_layout(); fig_cm.savefig(FIG / "matrices_confusion.png", dpi=150); plt.close(fig_cm)

res = pd.DataFrame(filas)
res.to_csv(ROOT / "resultados" / "fase2_comparativo.csv", index=False)
print(res.round(4).to_string())

# ROC conjunta
fig, ax = plt.subplots(figsize=(6, 5))
for nom, m in modelos.items():
    RocCurveDisplay.from_estimator(m, X_te, y_te, name=nom, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_title("Curvas ROC (conjunto de prueba)")
fig.tight_layout(); fig.savefig(FIG / "roc.png", dpi=150); plt.close(fig)

# Importancias / explicabilidad
feat = modelos["Random Forest"].named_steps["prep"].get_feature_names_out()
feat = [f.split("__", 1)[1] for f in feat]
imp = pd.DataFrame({
    "variable": feat,
    "Árbol": modelos["Árbol de Decisión"].named_steps["clf"].feature_importances_,
    "Random Forest": modelos["Random Forest"].named_steps["clf"].feature_importances_,
}).sort_values("Random Forest", ascending=False)
imp.to_csv(ROOT / "resultados" / "importancias.csv", index=False)
imp.head(12).set_index("variable")[["Árbol", "Random Forest"]].iloc[::-1].plot.barh(figsize=(8, 5))
plt.title("Importancia de variables (Gini)"); plt.tight_layout()
plt.savefig(FIG / "importancias.png", dpi=150); plt.close()

arbol = modelos["Árbol de Decisión"].named_steps["clf"]
plt.figure(figsize=(22, 10))
plot_tree(arbol, feature_names=feat, class_names=["No sanc.", "Sanc."], filled=True,
          max_depth=3, fontsize=8, impurity=False, proportion=True)
plt.title(f"Árbol de decisión (primeros 3 de {best_depth} niveles)")
plt.tight_layout(); plt.savefig(FIG / "arbol.png", dpi=130); plt.close()
(ROOT / "resultados" / "reglas_arbol.txt").write_text(export_text(arbol, feature_names=feat), encoding="utf-8")

json.dump({"max_depth": best_depth, "svm_C": svm_C, "svm_gamma": svm_g,
           "num": NUM, "cat": CAT, "sparsity": sparsity.to_dict(),
           "n_train": len(X_tr), "n_test": len(X_te),
           "curva_profundidad": prof.round(4).to_dict("records"),
           "svm_grid": pd.DataFrame(gs.cv_results_)[["params", "mean_test_score"]].astype(str).to_dict("records")},
          open(ROOT / "resultados" / "config.json", "w"), ensure_ascii=False, indent=1)
