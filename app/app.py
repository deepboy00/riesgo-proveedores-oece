"""Aplicacion web - Clasificacion de riesgo de proveedores del Estado (Caso 3, OECE)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Riesgo de Proveedores del Estado", page_icon="⚖️", layout="wide")


@st.cache_resource
def cargar():
    m = {"Árbol de Decisión": joblib.load(BASE / "modelos" / "arbol.joblib"),
         "Random Forest": joblib.load(BASE / "modelos" / "rf.joblib"),
         "SVM (RBF)": joblib.load(BASE / "modelos" / "svm.joblib")}
    formas = joblib.load(BASE / "modelos" / "formas_societarias.pkl")
    return m, formas


modelos, FORMAS = cargar()
arbol = modelos["Árbol de Decisión"]
NOMBRES = {
    "ANTIGUEDAD_ANIOS": "Antigüedad en el RNP (años)",
    "MAX_EMPRESAS_POR_PERSONA": "Máx. otras empresas de un mismo socio/representante",
    "N_VINCULOS_SANCIONADOS": "Vínculos con empresas sancionadas",
    "N_PENALIDADES": "N.º de penalidades",
    "MONTO_PENALIDADES": "Monto de penalidades (S/)",
    "N_CONTRATOS_PENALIZADOS": "Contratos penalizados",
    "N_PERSONAS": "N.º de personas en la conformación",
    "N_SOCIOS": "N.º de socios", "N_REPRESENTANTES": "N.º de representantes",
    "N_ORGANOS": "N.º de miembros de órganos", "PCT_EXTRANJEROS": "% de extranjeros",
}
# Rango observado en entrenamiento (guardarrail de entrada, ver Fase 3)
RANGOS = {"ANTIGUEDAD_ANIOS": (0, 11), "N_PERSONAS": (1, 105), "N_SOCIOS": (0, 105),
          "N_REPRESENTANTES": (0, 15), "N_ORGANOS": (0, 95), "MAX_EMPRESAS_POR_PERSONA": (0, 17),
          "N_VINCULOS_SANCIONADOS": (0, 7), "N_PENALIDADES": (0, 218),
          "MONTO_PENALIDADES": (0, 2.5e8), "N_CONTRATOS_PENALIZADOS": (0, 26)}

st.title("⚖️ Clasificación de idoneidad y riesgo de proveedores del Estado")
st.caption("Caso 3 · Datos abiertos del OECE (ex OSCE): sancionados con inhabilitación, multas, penalidades "
           "y conformación jurídica del RNP. Proyecto académico: **no reemplaza** la evaluación legal del Tribunal "
           "de Contrataciones del Estado.")

tab1, tab2, tab3 = st.tabs(["🔎 Evaluar un postor", "📊 Comparativo de modelos", "ℹ️ Acerca del modelo"])

with tab1:
    st.subheader("Datos del postor")
    with st.form("postor"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Perfil societario**")
            forma = st.selectbox("Forma societaria", FORMAS,
                                 index=FORMAS.index("SOCIEDAD ANONIMA CERRADA") if "SOCIEDAD ANONIMA CERRADA" in FORMAS else 0)
            antig = st.number_input(NOMBRES["ANTIGUEDAD_ANIOS"], 0.0, 100.0, 3.0, 0.5,
                                    help="Años desde el inicio de vigencia de su conformación en el RNP")
            n_soc = st.number_input(NOMBRES["N_SOCIOS"], 0, 1000, 2)
            n_rep = st.number_input(NOMBRES["N_REPRESENTANTES"], 0, 100, 1)
        with c2:
            st.markdown("**Estructura y red**")
            n_org = st.number_input(NOMBRES["N_ORGANOS"], 0, 1000, 1)
            n_per = st.number_input(NOMBRES["N_PERSONAS"], 1, 1000, 2,
                                    help="Personas distintas (socios, representantes y órganos)")
            pct_ext = st.slider(NOMBRES["PCT_EXTRANJEROS"], 0, 100, 0) / 100
            max_emp = st.number_input(NOMBRES["MAX_EMPRESAS_POR_PERSONA"], 0, 500, 0,
                                      help="El mayor número de OTRAS empresas del RNP en las que participa alguno de sus integrantes")
            n_vinc = st.number_input(NOMBRES["N_VINCULOS_SANCIONADOS"], 0, 500, 0,
                                     help="Empresas sancionadas que comparten socios/representantes con este postor")
        with c3:
            st.markdown("**Historial de ejecución contractual**")
            n_pen = st.number_input(NOMBRES["N_PENALIDADES"], 0, 10000, 0)
            m_pen = st.number_input(NOMBRES["MONTO_PENALIDADES"], 0.0, 1e11, 0.0, 1000.0)
            n_cpen = st.number_input(NOMBRES["N_CONTRATOS_PENALIZADOS"], 0, 1000, 0)
        enviado = st.form_submit_button("Evaluar riesgo", type="primary", width="stretch")

    if enviado:
        x = pd.DataFrame([dict(N_PERSONAS=n_per, N_SOCIOS=n_soc, N_REPRESENTANTES=n_rep, N_ORGANOS=n_org,
                               PCT_EXTRANJEROS=pct_ext, ANTIGUEDAD_ANIOS=antig, MAX_EMPRESAS_POR_PERSONA=max_emp,
                               N_VINCULOS_SANCIONADOS=n_vinc, N_PENALIDADES=n_pen, MONTO_PENALIDADES=m_pen,
                               N_CONTRATOS_PENALIZADOS=n_cpen, FORMA_SOCIETARIA=forma)])
        fuera = [NOMBRES[k] for k, (lo, hi) in RANGOS.items() if not lo <= float(x[k].iat[0]) <= hi]
        if fuera:
            st.warning("⚠️ **Datos fuera del rango de entrenamiento:** " + ", ".join(fuera) +
                       ". El modelo está extrapolando; la SVM es especialmente poco confiable en este caso "
                       "(ver Fase 3 del informe). Se recomienda revisión humana.")

        p = {n: float(m.predict_proba(x)[:, 1][0]) for n, m in modelos.items()}
        cls = {n: int(m.predict(x)[0]) for n, m in modelos.items()}
        p_arbol = p["Árbol de Decisión"]
        nivel = "ALTO" if p_arbol >= 0.66 else "MEDIO" if p_arbol >= 0.5 else "BAJO"
        color = {"ALTO": "🔴", "MEDIO": "🟠", "BAJO": "🟢"}[nivel]

        st.divider()
        a, b = st.columns([1, 2])
        with a:
            st.markdown("### Resultado (modelo oficial: Árbol de Decisión)")
            st.metric("Nivel de riesgo", f"{color} {nivel}", f"puntaje {p_arbol:.0%}", delta_color="off")
            st.caption("Umbral: ≥50 % riesgo medio, ≥66 % riesgo alto. Puntaje = proporción ponderada de "
                       "sancionados en la hoja del árbol.")
        with b:
            st.markdown("### ¿Por qué? Ruta de decisión")
            prep, clf = arbol.named_steps["prep"], arbol.named_steps["clf"]
            feats = [f.split("__", 1)[1] for f in prep.get_feature_names_out()]
            xt = prep.transform(x)
            xt = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)
            nodos = clf.decision_path(xt).indices
            t = clf.tree_
            pasos = []
            for nd in nodos:
                if t.children_left[nd] == -1:
                    continue
                f, thr = feats[t.feature[nd]], t.threshold[nd]
                val = xt[0, t.feature[nd]]
                nombre = NOMBRES.get(f, f.replace("FORMA_SOCIETARIA_", "Forma societaria = "))
                if f.startswith("FORMA_SOCIETARIA_"):
                    pasos.append(f"**{nombre}**: {'sí' if val > 0.5 else 'no'}")
                else:
                    pasos.append(f"**{nombre}** = {val:,.2f} {'≤' if val <= thr else '>'} {thr:,.2f}")
            for i, s in enumerate(pasos, 1):
                st.markdown(f"{i}. {s}")

        st.markdown("#### Contraste con los modelos de caja negra")
        cmp = pd.DataFrame({"Modelo": list(p), "Probabilidad de riesgo": [f"{v:.1%}" for v in p.values()],
                            "Clasificación": ["Riesgo" if cls[n] else "Sin riesgo" for n in p],
                            "Explicabilidad": ["Alto", "Medio", "Bajo"]})
        st.dataframe(cmp, hide_index=True, width="stretch")
        st.caption("En la SVM la probabilidad proviene de una calibración de Platt posterior al entrenamiento y puede "
                   "no coincidir con su clasificación (que usa la distancia al hiperplano).")
        if len(set(cls.values())) > 1:
            st.info("Los modelos **no coinciden**: este caso está cerca de la frontera de decisión y debería "
                    "pasar a revisión manual por un especialista.")

with tab2:
    st.subheader("Fase 2 · Cuadro comparativo de rendimiento sistémico (conjunto de prueba, n = 5 494)")
    res = pd.read_csv(BASE / "resultados" / "fase2_comparativo.csv")
    st.dataframe(res.style.format({c: "{:.4f}" for c in res.select_dtypes("number").columns}),
                 hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.image(str(BASE / "figuras" / "roc.png"), caption="Curvas ROC")
    c2.image(str(BASE / "figuras" / "importancias.png"), caption="Importancia de variables")
    st.subheader("Fase 3 · Robustez ante perturbaciones")
    c1, c2 = st.columns(2)
    c1.image(str(BASE / "figuras" / "perturbacion_auc.png"))
    c2.image(str(BASE / "figuras" / "curva_degradacion.png"))
    st.image(str(BASE / "figuras" / "arbol.png"), caption="Primeros niveles del árbol de decisión")

with tab3:
    st.markdown("""
**Problema.** Estimar el riesgo de que un nuevo postor sea (o haya sido) sancionado por el Tribunal de
Contrataciones del Estado antes de adjudicarle una obra.

**Datos.** Universo de 369 647 personas jurídicas inscritas en el RNP (conformación jurídica, OECE). Etiqueta
positiva: RUC presente en *Proveedores sancionados con inhabilitación* o *con multa* (5 494). Grupo de control:
muestra aleatoria de 21 976 proveedores no sancionados (4 por cada sancionado).

**Modelos.** Árbol de Decisión (max_depth = 4), Random Forest (300 árboles) y SVM con kernel RBF, todos con
pesos de clase balanceados. La SVM usa log1p + estandarización; los árboles usan las variables sin escalar.

**Decisión de arquitectura.** Con un F1 prácticamente igual (≈0.47 en los tres), se despliega el **Árbol de
Decisión**: cada resultado se puede justificar con reglas legibles (deber de motivación del acto administrativo),
corre en cualquier servidor sin GPU y es el que menos tarda en entrenar e inferir.

**Limitaciones.** El modelo detecta *correlaciones* con sanciones pasadas, no fraude. Las empresas recién creadas
sin historial aparecen como de bajo riesgo (punto ciego). Solo cubre personas jurídicas (RUC 20).
""")
