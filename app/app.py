"""Aplicacion web - Clasificacion de riesgo de proveedores del Estado (Caso 3, OECE)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Riesgo de Proveedores del Estado", page_icon="⚖️", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- estilos
st.markdown("""
<style>
:root { --azul:#1F3A5F; --azul2:#2E5A8F; --gris:#64748B; --borde:#E2E8F0; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }
.hero { background: linear-gradient(120deg, #1F3A5F 0%, #2E5A8F 60%, #3B82F6 100%);
        color: #fff; padding: 26px 32px; border-radius: 16px; margin-bottom: 18px; }
.hero h1 { color:#fff; font-size: 1.9rem; margin: 0 0 6px 0; line-height:1.2; }
.hero p { color:#DBEAFE; margin: 0; font-size: .98rem; }
.hero .chips { margin-top: 14px; }
.chip { display:inline-block; background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
        padding: 3px 11px; border-radius: 999px; font-size: .78rem; margin: 0 6px 6px 0; color:#fff; }
.sec { font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase;
       color: var(--azul2); margin: 2px 0 8px 0; }
.risk { border-radius: 16px; padding: 22px 24px; color:#fff; }
.risk .lbl { font-size:.8rem; text-transform:uppercase; letter-spacing:.08em; opacity:.9; }
.risk .val { font-size: 2.6rem; font-weight: 800; line-height:1.1; margin: 4px 0 2px 0; }
.risk .sub { font-size: .95rem; opacity: .95; }
.risk.alto { background: linear-gradient(135deg,#B91C1C,#EF4444); }
.risk.medio { background: linear-gradient(135deg,#B45309,#F59E0B); }
.risk.bajo { background: linear-gradient(135deg,#047857,#10B981); }
.bar { background: rgba(255,255,255,.3); height: 10px; border-radius: 99px; margin-top: 14px; overflow:hidden; }
.bar > div { background:#fff; height:100%; border-radius:99px; }
.step { display:flex; gap:12px; align-items:flex-start; padding:10px 12px; border:1px solid var(--borde);
        border-radius: 10px; margin-bottom: 8px; background: rgba(148,163,184,.06); }
.step .n { flex: 0 0 26px; height:26px; border-radius:50%; background: var(--azul); color:#fff;
           font-weight:700; font-size:.8rem; display:flex; align-items:center; justify-content:center; }
.step .t { font-size:.92rem; }
.step .t code { background: rgba(46,90,143,.12); color: inherit; padding: 1px 6px; border-radius: 5px; }
.mrow { display:flex; align-items:center; gap:12px; padding: 9px 0; border-bottom: 1px solid var(--borde); }
.mrow:last-child { border-bottom: none; }
.mrow .name { flex: 0 0 150px; font-weight:600; font-size:.92rem; }
.mrow .track { flex: 1; background: rgba(148,163,184,.2); height: 12px; border-radius: 99px; overflow:hidden; }
.mrow .fill { height:100%; border-radius:99px; }
.mrow .pct { flex: 0 0 52px; text-align:right; font-weight:700; font-variant-numeric: tabular-nums; }
.tag { flex: 0 0 92px; text-align:center; font-size:.75rem; font-weight:700; padding:3px 8px; border-radius:99px; }
.tag.si { background:#FEE2E2; color:#B91C1C; } .tag.no { background:#D1FAE5; color:#047857; }
.foot { color: var(--gris); font-size:.8rem; text-align:center; margin-top: 28px; }
div[data-testid="stForm"] { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)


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
    "MAX_EMPRESAS_POR_PERSONA": "Máx. otras empresas de un mismo integrante",
    "N_VINCULOS_SANCIONADOS": "Vínculos con empresas sancionadas",
    "N_PENALIDADES": "N.º de penalidades",
    "MONTO_PENALIDADES": "Monto de penalidades (S/)",
    "N_CONTRATOS_PENALIZADOS": "Contratos penalizados",
    "N_PERSONAS": "N.º de personas en la conformación",
    "N_SOCIOS": "N.º de socios", "N_REPRESENTANTES": "N.º de representantes",
    "N_ORGANOS": "N.º de miembros de órganos", "PCT_EXTRANJEROS": "% de extranjeros",
}
RANGOS = {"ANTIGUEDAD_ANIOS": (0, 11), "N_PERSONAS": (1, 105), "N_SOCIOS": (0, 105),
          "N_REPRESENTANTES": (0, 15), "N_ORGANOS": (0, 95), "MAX_EMPRESAS_POR_PERSONA": (0, 17),
          "N_VINCULOS_SANCIONADOS": (0, 7), "N_PENALIDADES": (0, 218),
          "MONTO_PENALIDADES": (0, 2.5e8), "N_CONTRATOS_PENALIZADOS": (0, 26)}

SAC = "SOCIEDAD ANONIMA CERRADA"
EIRL = "EMPRESA INDIVIDUAL DE RESPONSABILIDAD LIMITADA"
DEF = dict(forma=SAC, antig=3.0, n_soc=2, n_rep=1, n_org=1, n_per=2, pct_ext=0, max_emp=0, n_vinc=0,
           n_pen=0, m_pen=0.0, n_cpen=0)
EJEMPLOS = {
    "🟢 Empresa limpia": {},
    "🔴 Socios en empresas sancionadas": dict(max_emp=3, n_vinc=2),
    "🔴 Historial de penalidades": dict(forma=EIRL, n_per=1, n_soc=1, n_pen=3, m_pen=15000.0, n_cpen=2),
    "🧭 Caso dudoso (modelos discrepan)": dict(antig=9.0, max_emp=2),
    "⚠️ Dato fuera de rango": dict(antig=30.0),
}
for k, v in DEF.items():
    st.session_state.setdefault(k, v)


def cargar_ejemplo(nombre):
    for k, v in {**DEF, **EJEMPLOS[nombre]}.items():
        st.session_state[k] = v
    st.session_state["auto_eval"] = True


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚖️ Riesgo de Proveedores")
    st.caption("Caso 3 · Desarrollo de Aplicación ML")
    st.markdown("**Casos de ejemplo**")
    st.caption("Cargan datos de prueba y evalúan al instante.")
    for nombre in EJEMPLOS:
        st.button(nombre, on_click=cargar_ejemplo, args=(nombre,), width="stretch")
    st.divider()
    st.markdown("**¿Cómo se lee el resultado?**")
    st.markdown("🟢 **Bajo** < 50 %  \n🟠 **Medio** 50–66 %  \n🔴 **Alto** ≥ 66 %")
    st.caption("El puntaje es la proporción ponderada de sancionados en la hoja del árbol donde cae el postor.")
    st.divider()
    st.caption("Datos: OECE (ex OSCE) · Plataforma Nacional de Datos Abiertos. "
               "[Código en GitHub](https://github.com/deepboy00/riesgo-proveedores-oece)")

# ----------------------------------------------------------------------------- hero
st.markdown("""
<div class="hero">
  <h1>Clasificación de idoneidad y riesgo de proveedores del Estado</h1>
  <p>Estima, antes de adjudicar, qué tanto se parece un postor a los proveedores sancionados por el
     Tribunal de Contrataciones del Estado, y explica por qué.</p>
  <div class="chips">
    <span class="chip">🌳 Árbol de Decisión · modelo oficial</span>
    <span class="chip">🌲 Random Forest</span><span class="chip">📐 SVM (RBF)</span>
    <span class="chip">📊 369 647 proveedores del RNP</span><span class="chip">🎓 Proyecto académico</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔎 Evaluar un postor", "📊 Comparativo de modelos", "ℹ️ Acerca del modelo"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    with st.form("postor", border=True):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="sec">🏢 Perfil societario</div>', unsafe_allow_html=True)
            st.selectbox("Forma societaria", FORMAS, key="forma")
            st.number_input(NOMBRES["ANTIGUEDAD_ANIOS"], 0.0, 100.0, step=0.5, key="antig",
                            help="Años desde el inicio de vigencia de su conformación en el RNP")
            st.number_input(NOMBRES["N_SOCIOS"], 0, 1000, key="n_soc")
            st.number_input(NOMBRES["N_REPRESENTANTES"], 0, 100, key="n_rep")
        with c2:
            st.markdown('<div class="sec">🕸️ Estructura y red</div>', unsafe_allow_html=True)
            st.number_input(NOMBRES["N_ORGANOS"], 0, 1000, key="n_org")
            st.number_input(NOMBRES["N_PERSONAS"], 1, 1000, key="n_per",
                            help="Personas distintas (socios, representantes y órganos)")
            st.number_input(NOMBRES["MAX_EMPRESAS_POR_PERSONA"], 0, 500, key="max_emp",
                            help="El mayor número de OTRAS empresas del RNP en las que participa alguno de sus integrantes")
            st.number_input(NOMBRES["N_VINCULOS_SANCIONADOS"], 0, 500, key="n_vinc",
                            help="Empresas sancionadas que comparten socios o representantes con este postor")
        with c3:
            st.markdown('<div class="sec">📄 Historial contractual</div>', unsafe_allow_html=True)
            st.number_input(NOMBRES["N_PENALIDADES"], 0, 10000, key="n_pen")
            st.number_input(NOMBRES["MONTO_PENALIDADES"], 0.0, 1e11, step=1000.0, key="m_pen")
            st.number_input(NOMBRES["N_CONTRATOS_PENALIZADOS"], 0, 1000, key="n_cpen")
            st.slider(NOMBRES["PCT_EXTRANJEROS"], 0, 100, key="pct_ext")
        enviado = st.form_submit_button("Evaluar riesgo", type="primary", width="stretch")

    if enviado or st.session_state.pop("auto_eval", False):
        s = st.session_state
        x = pd.DataFrame([dict(N_PERSONAS=s.n_per, N_SOCIOS=s.n_soc, N_REPRESENTANTES=s.n_rep, N_ORGANOS=s.n_org,
                               PCT_EXTRANJEROS=s.pct_ext / 100, ANTIGUEDAD_ANIOS=s.antig,
                               MAX_EMPRESAS_POR_PERSONA=s.max_emp, N_VINCULOS_SANCIONADOS=s.n_vinc,
                               N_PENALIDADES=s.n_pen, MONTO_PENALIDADES=s.m_pen,
                               N_CONTRATOS_PENALIZADOS=s.n_cpen, FORMA_SOCIETARIA=s.forma)])
        fuera = [NOMBRES[k] for k, (lo, hi) in RANGOS.items() if not lo <= float(x[k].iat[0]) <= hi]

        p = {n: float(m.predict_proba(x)[:, 1][0]) for n, m in modelos.items()}
        cls = {n: int(m.predict(x)[0]) for n, m in modelos.items()}
        pa = p["Árbol de Decisión"]
        nivel, css = ("ALTO", "alto") if pa >= 0.66 else ("MEDIO", "medio") if pa >= 0.5 else ("BAJO", "bajo")
        accion = {"alto": "Revisión documental exhaustiva antes de adjudicar.",
                  "medio": "Verificar antecedentes y vínculos societarios.",
                  "bajo": "Sin alertas: continuar el procedimiento regular."}[css]

        st.write("")
        if fuera:
            st.warning("**Datos fuera del rango de entrenamiento:** " + ", ".join(fuera) +
                       ". El modelo está extrapolando (la SVM es especialmente poco confiable aquí). "
                       "Se recomienda revisión humana.", icon="⚠️")
        if len(set(cls.values())) > 1:
            st.info("**Los modelos no coinciden.** El caso está cerca de la frontera de decisión: "
                    "derivar a revisión manual por un especialista.", icon="🧭")

        a, b = st.columns([1, 1.35], gap="large")
        with a:
            st.markdown(f"""
            <div class="risk {css}">
              <div class="lbl">Nivel de riesgo · Árbol de Decisión</div>
              <div class="val">{nivel}</div>
              <div class="sub">Puntaje {pa:.0%} · {accion}</div>
              <div class="bar"><div style="width:{pa*100:.0f}%"></div></div>
            </div>""", unsafe_allow_html=True)
        with b:
            st.markdown('<div class="sec">🌳 ¿Por qué? Ruta de decisión del árbol</div>', unsafe_allow_html=True)
            prep, clf = arbol.named_steps["prep"], arbol.named_steps["clf"]
            feats = [f.split("__", 1)[1] for f in prep.get_feature_names_out()]
            xt = prep.transform(x)
            xt = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)
            t = clf.tree_
            html, i = "", 0
            for nd in clf.decision_path(xt).indices:
                if t.children_left[nd] == -1:
                    continue
                i += 1
                f, thr, val = feats[t.feature[nd]], t.threshold[nd], xt[0, t.feature[nd]]
                if f.startswith("FORMA_SOCIETARIA_"):
                    txt = f"<b>Forma societaria = {f[17:].title()}</b>: {'sí' if val > 0.5 else 'no'}"
                else:
                    txt = (f"<b>{NOMBRES.get(f, f)}</b> = <code>{val:,.2f}</code> "
                           f"{'≤' if val <= thr else '>'} <code>{thr:,.2f}</code>")
                html += f'<div class="step"><div class="n">{i}</div><div class="t">{txt}</div></div>'
            st.markdown(html, unsafe_allow_html=True)

        st.write("")
        with st.container(border=True):
            st.markdown('<div class="sec">⚖️ Contraste caja blanca vs. caja negra</div>', unsafe_allow_html=True)
            colores = {"Árbol de Decisión": "#1F3A5F", "Random Forest": "#2E8B57", "SVM (RBF)": "#D97706"}
            expl = {"Árbol de Decisión": "Alta", "Random Forest": "Media", "SVM (RBF)": "Baja"}
            rows = ""
            for n, v in p.items():
                tag = '<span class="tag si">RIESGO</span>' if cls[n] else '<span class="tag no">SIN RIESGO</span>'
                rows += (f'<div class="mrow"><div class="name">{n}<br><span style="font-weight:400;font-size:.75rem;'
                         f'color:#64748B">Explicabilidad {expl[n]}</span></div>'
                         f'<div class="track"><div class="fill" style="width:{v*100:.0f}%;background:{colores[n]}"></div></div>'
                         f'<div class="pct">{v:.0%}</div>{tag}</div>')
            st.markdown(rows, unsafe_allow_html=True)
            st.caption("En la SVM la probabilidad viene de una calibración de Platt posterior al entrenamiento y puede no "
                       "coincidir con su clasificación, que usa la distancia al hiperplano.")
    else:
        st.info("Completa los datos y pulsa **Evaluar riesgo**, o prueba un **caso de ejemplo** desde el panel izquierdo.",
                icon="👈")

# ----------------------------------------------------------------------------- tab 2
with tab2:
    res = pd.read_csv(BASE / "resultados" / "fase2_comparativo.csv")
    st.markdown('<div class="sec">Fase 2 · Rendimiento en el conjunto de prueba (n = 5 494)</div>', unsafe_allow_html=True)
    cols = st.columns(3, gap="medium")
    for col, (_, r) in zip(cols, res.iterrows()):
        with col.container(border=True):
            st.markdown(f"**{r.Modelo}**")
            k1, k2 = st.columns(2)
            k1.metric("F1-Score", f"{r['F1-Score']:.3f}")
            k2.metric("ROC-AUC", f"{r['ROC-AUC']:.3f}")
            k1.metric("Recall", f"{r.Recall:.3f}")
            k2.metric("Entrenamiento", f"{r['T. entrenamiento (s)']:.2f} s")
            st.caption(f"Explicabilidad: **{r.Explicabilidad}**")
    with st.expander("Ver tabla completa"):
        st.dataframe(res.style.format({c: "{:.4f}" for c in res.select_dtypes("number").columns}),
                     hide_index=True, width="stretch")
    c1, c2 = st.columns(2, gap="large")
    c1.image(str(BASE / "figuras" / "roc.png"), caption="Curvas ROC")
    c2.image(str(BASE / "figuras" / "importancias.png"), caption="Importancia de variables")
    st.markdown('<div class="sec">Fase 3 · Robustez ante perturbaciones</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    c1.image(str(BASE / "figuras" / "perturbacion_auc.png"), caption="AUC por escenario de fallo")
    c2.image(str(BASE / "figuras" / "curva_degradacion.png"), caption="Degradación progresiva de la variable principal")
    with st.expander("Ver el árbol de decisión"):
        st.image(str(BASE / "figuras" / "arbol.png"))

# ----------------------------------------------------------------------------- tab 3
with tab3:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("#### 🎯 Problema")
            st.markdown("Estimar el riesgo de que un nuevo postor se parezca a los proveedores sancionados por el "
                        "Tribunal de Contrataciones del Estado, **antes** de adjudicarle una obra.")
        with st.container(border=True):
            st.markdown("#### 🗂️ Datos")
            st.markdown("- **Universo:** 369 647 personas jurídicas del RNP (conformación jurídica, OECE).\n"
                        "- **Clase positiva:** 5 494 RUC con inhabilitación o multa.\n"
                        "- **Grupo de control:** 21 976 proveedores no sancionados (4 por cada sancionado).")
    with c2:
        with st.container(border=True):
            st.markdown("#### 🏗️ Decisión de arquitectura")
            st.markdown("Con un F1 casi idéntico (≈ 0,47), se despliega el **Árbol de Decisión** (max_depth = 4): "
                        "cada resultado se justifica con reglas legibles (deber de motivación del acto administrativo), "
                        "corre sin GPU y es el más rápido.")
        with st.container(border=True):
            st.markdown("#### ⚠️ Limitaciones")
            st.markdown("- Detecta correlaciones con sanciones pasadas, no fraude.\n"
                        "- Las empresas recién creadas sin historial salen de bajo riesgo (punto ciego).\n"
                        "- Solo cubre personas jurídicas (RUC 20).")

st.markdown('<div class="foot">Herramienta académica de apoyo · No reemplaza la evaluación legal del Tribunal de '
            'Contrataciones del Estado · Datos abiertos del OECE</div>', unsafe_allow_html=True)
