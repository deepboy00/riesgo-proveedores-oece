"""Fase 3: analisis de perturbacion y robustez (simulacion de fallos en produccion)."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score, precision_score

ROOT = Path(__file__).resolve().parents[1]
tr = pd.read_csv(ROOT / "data" / "train.csv")
te = pd.read_csv(ROOT / "data" / "test.csv")
y = te.pop("SANCIONADO"); tr.pop("SANCIONADO")
modelos = {"Árbol de Decisión": joblib.load(ROOT / "modelos" / "arbol.joblib"),
           "Random Forest": joblib.load(ROOT / "modelos" / "rf.joblib"),
           "SVM (RBF)": joblib.load(ROOT / "modelos" / "svm.joblib")}
PRINCIPAL = pd.read_csv(ROOT / "resultados" / "importancias.csv").iloc[0, 0]  # ANTIGUEDAD_ANIOS
print("Variable principal:", PRINCIPAL)
med = tr[PRINCIPAL].median(); sd = tr[PRINCIPAL].std()


def escenarios(seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(te), int(0.30 * len(te)), replace=False)
    out = {"0. Línea base": te.copy()}
    d = te.copy(); d.iloc[idx, d.columns.get_loc(PRINCIPAL)] = med
    out["1. 30% faltante → imputado con mediana"] = d
    d = te.copy(); d.iloc[idx, d.columns.get_loc(PRINCIPAL)] = 0
    out["2. 30% cargado como 0 (fallo de ETL)"] = d
    d = te.copy(); d.iloc[idx, d.columns.get_loc(PRINCIPAL)] += rng.normal(0, sd, len(idx))
    d[PRINCIPAL] = d[PRINCIPAL].clip(lower=0)
    out["3. 30% con ruido gaussiano (σ=1 DE)"] = d
    d = te.copy(); d.iloc[idx, d.columns.get_loc(PRINCIPAL)] = rng.uniform(15, 40, len(idx))
    out["4. 30% fuera de rango (15–40 años)"] = d
    d = te.copy(); d["MONTO_PENALIDADES"] = d["MONTO_PENALIDADES"] / 1000
    out["5. Cambio de unidad: monto en miles"] = d
    d = te.copy(); d.iloc[idx, d.columns.get_loc("FORMA_SOCIETARIA")] = "SOCIEDAD POR ACCIONES SIMPLIFICADA"
    out["6. 30% con categoría nueva (SAS)"] = d
    return out


filas = []
for seed in range(5):
    for esc, Xp in escenarios(seed).items():
        for nom, m in modelos.items():
            p = m.predict(Xp); pr = m.predict_proba(Xp)[:, 1]
            filas.append({"seed": seed, "Escenario": esc, "Modelo": nom,
                          "F1": f1_score(y, p), "Recall": recall_score(y, p),
                          "Precisión": precision_score(y, p, zero_division=0),
                          "AUC": roc_auc_score(y, pr)})
r = pd.DataFrame(filas).groupby(["Escenario", "Modelo"]).mean(numeric_only=True).drop(columns="seed").reset_index()
base = r[r.Escenario.str.startswith("0")].set_index("Modelo")
r["ΔF1 vs base"] = r.apply(lambda x: x.F1 - base.loc[x.Modelo, "F1"], axis=1)
r["ΔAUC vs base"] = r.apply(lambda x: x.AUC - base.loc[x.Modelo, "AUC"], axis=1)
r.to_csv(ROOT / "resultados" / "fase3_perturbacion.csv", index=False)
print(r.round(4).to_string())

piv = r.pivot(index="Escenario", columns="Modelo", values="AUC")
piv.plot.bar(figsize=(11, 5), rot=20); plt.ylabel("ROC-AUC"); plt.ylim(0.4, 0.8)
plt.title(f"Robustez ante perturbaciones de '{PRINCIPAL}' (promedio de 5 semillas)")
plt.xticks(ha="right", fontsize=8); plt.tight_layout()
plt.savefig(ROOT / "figuras" / "perturbacion_auc.png", dpi=150); plt.close()

# Curva de degradacion progresiva: % de la variable principal perdido (imputado)
curva = []
for frac in [0, .1, .2, .3, .5, .7, 1.0]:
    for seed in range(3):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(te), int(frac * len(te)), replace=False)
        d = te.copy(); d.iloc[idx, d.columns.get_loc(PRINCIPAL)] = med
        for nom, m in modelos.items():
            curva.append({"frac": frac, "Modelo": nom, "AUC": roc_auc_score(y, m.predict_proba(d)[:, 1]),
                          "F1": f1_score(y, m.predict(d))})
c = pd.DataFrame(curva).groupby(["frac", "Modelo"]).mean().reset_index()
c.to_csv(ROOT / "resultados" / "fase3_curva_degradacion.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for nom, g in c.groupby("Modelo"):
    ax[0].plot(g.frac * 100, g.AUC, "o-", label=nom); ax[1].plot(g.frac * 100, g.F1, "o-", label=nom)
for a, t in zip(ax, ["ROC-AUC", "F1"]):
    a.axvline(30, ls="--", c="gray"); a.set_xlabel(f"% de '{PRINCIPAL}' degradado"); a.set_ylabel(t)
ax[0].legend(); fig.suptitle("Degradación progresiva de la variable principal"); fig.tight_layout()
fig.savefig(ROOT / "figuras" / "curva_degradacion.png", dpi=150); plt.close(fig)

# Casos sinteticos fuera de distribucion (ataque / datos absurdos)
ood = pd.DataFrame([
    dict(N_PERSONAS=1, N_SOCIOS=1, N_REPRESENTANTES=1, N_ORGANOS=1, PCT_EXTRANJEROS=0, ANTIGUEDAD_ANIOS=0.1,
         MAX_EMPRESAS_POR_PERSONA=0, N_VINCULOS_SANCIONADOS=0, N_PENALIDADES=0, MONTO_PENALIDADES=0,
         N_CONTRATOS_PENALIZADOS=0, FORMA_SOCIETARIA="SOCIEDAD ANONIMA CERRADA"),
    dict(N_PERSONAS=300, N_SOCIOS=300, N_REPRESENTANTES=50, N_ORGANOS=200, PCT_EXTRANJEROS=1, ANTIGUEDAD_ANIOS=60,
         MAX_EMPRESAS_POR_PERSONA=80, N_VINCULOS_SANCIONADOS=40, N_PENALIDADES=0, MONTO_PENALIDADES=0,
         N_CONTRATOS_PENALIZADOS=0, FORMA_SOCIETARIA="EMPRESA EXTRANJERA"),
    dict(N_PERSONAS=2, N_SOCIOS=2, N_REPRESENTANTES=1, N_ORGANOS=1, PCT_EXTRANJEROS=0, ANTIGUEDAD_ANIOS=3,
         MAX_EMPRESAS_POR_PERSONA=0, N_VINCULOS_SANCIONADOS=0, N_PENALIDADES=1000, MONTO_PENALIDADES=1e10,
         N_CONTRATOS_PENALIZADOS=500, FORMA_SOCIETARIA="DESCONOCIDA"),
    dict(N_PERSONAS=-5, N_SOCIOS=-1, N_REPRESENTANTES=0, N_ORGANOS=0, PCT_EXTRANJEROS=0, ANTIGUEDAD_ANIOS=-10,
         MAX_EMPRESAS_POR_PERSONA=0, N_VINCULOS_SANCIONADOS=0, N_PENALIDADES=0, MONTO_PENALIDADES=0,
         N_CONTRATOS_PENALIZADOS=0, FORMA_SOCIETARIA="SOCIEDAD ANONIMA CERRADA"),
])
desc = ["Empresa recién creada, sin historial (fachada potencial)",
        "Valores extremos fuera del rango de entrenamiento",
        "Penalidades absurdas (1000 penalidades, S/ 10 mil millones)",
        "Valores negativos imposibles (error de captura)"]
o = []
for i, row in ood.iterrows():
    fila = {"Caso": desc[i]}
    for nom, m in modelos.items():
        with np.errstate(all="ignore"):
            try:
                fila[nom] = round(float(m.predict_proba(row.to_frame().T.astype(ood.dtypes))[:, 1][0]), 3)
            except Exception as e:
                fila[nom] = f"ERROR: {type(e).__name__}"
    o.append(fila)
o = pd.DataFrame(o); o.to_csv(ROOT / "resultados" / "fase3_ood.csv", index=False)
print(o.to_string())
