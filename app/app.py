"""Aplicacion web - Clasificacion de riesgo de proveedores del Estado (Caso 3, OECE)."""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
RES = BASE / "resultados"
st.set_page_config(page_title="Riesgo de Proveedores del Estado", page_icon=":material/gavel:", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- iconos SVG (Lucide)
_P = {
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10M12 3v18M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "building": '<rect x="4" y="2" width="16" height="20" rx="2"/><path d="M9 22v-4h6v4M8 6h.01M16 6h.01M12 6h.01M12 10h.01M12 14h.01M16 10h.01M16 14h.01M8 10h.01M8 14h.01"/>',
    "network": '<rect x="16" y="16" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="9" y="2" width="6" height="6" rx="1"/><path d="M5 16v-3a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v3M12 12V8"/>',
    "file": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4M10 9H8M16 13H8M16 17H8"/>',
    "branch": '<line x1="6" x2="6" y1="3" y2="15"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M18 9a9 9 0 0 1-9 9"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="M12 8v4M12 16h.01"/>',
    "check": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "compare": '<path d="M3 3v18h18"/><path d="M18 17V9M13 17V5M8 17v-3"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4M12 17h.01"/>',
}


def ico(nombre, size=16, color="currentColor", sw=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align:-0.18em;flex-shrink:0">{_P[nombre]}</svg>')


# ----------------------------------------------------------------------------- tema (oscuro / claro)
with st.sidebar:
    st.markdown(f'<div class="brand"><div class="logo">{ico("scale", 19, "#fff")}</div>'
                '<div><div class="t1">Riesgo de Proveedores</div><div class="t2">Caso 3 · Aplicación ML · OECE</div></div></div>',
                unsafe_allow_html=True)
    OSCURO = st.toggle(":material/dark_mode: Modo oscuro", value=True, key="dark")

PAL = (dict(bg="#0B1220", side="#0E1729", card="#111A2E", card2="#16223B", inp="#16223B", borde="#22314F",
            txt="#E2E8F0", txt2="#CBD5E1", fuerte="#F1F5F9", mut="#8EA0BF", acc="#60A5FA", code="#BFDBFE",
            rojo="#F87171", ambar="#FBBF24", verde="#34D399", grid="#1E2A44", dom="#334155",
            hero="linear-gradient(120deg,#0F1D3A 0%,#13284F 55%,#1D3F7A 100%)",
            mod=["#60A5FA", "#34D399", "#FBBF24"])
       if OSCURO else
       dict(bg="#F4F7FB", side="#FFFFFF", card="#FFFFFF", card2="#EEF3FA", inp="#F8FAFC", borde="#DCE4EF",
            txt="#0F172A", txt2="#334155", fuerte="#0B1220", mut="#64748B", acc="#2563EB", code="#1E3A8A",
            rojo="#DC2626", ambar="#D97706", verde="#059669", grid="#E5EBF3", dom="#CBD5E1",
            hero="linear-gradient(120deg,#E8F0FE 0%,#DCE8FD 55%,#C7DBFB 100%)",
            mod=["#2563EB", "#059669", "#D97706"]))

st.markdown(f"""<style>:root {{ --bg:{PAL['bg']}; --side:{PAL['side']}; --card:{PAL['card']}; --card2:{PAL['card2']};
  --inp:{PAL['inp']}; --borde:{PAL['borde']}; --txt:{PAL['txt']}; --txt2:{PAL['txt2']}; --fuerte:{PAL['fuerte']};
  --mut:{PAL['mut']}; --acc:{PAL['acc']}; --code:{PAL['code']}; --rojo:{PAL['rojo']}; --ambar:{PAL['ambar']};
  --verde:{PAL['verde']}; --hero:{PAL['hero']}; }}</style>""", unsafe_allow_html=True)

if not OSCURO:
    st.markdown("""<style>
[data-testid="stApp"], [data-testid="stHeader"], [data-testid="stBottomBlockContainer"] { background: var(--bg) !important; color: var(--txt) !important; }
[data-testid="stApp"] p, [data-testid="stApp"] li, [data-testid="stApp"] label, [data-testid="stApp"] h1,
[data-testid="stApp"] h2, [data-testid="stApp"] h3, [data-testid="stApp"] h4, [data-testid="stCaptionContainer"] { color: var(--txt); }
[data-testid="stCaptionContainer"] p { color: var(--mut) !important; }
[data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="input"] input, [data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"] { background: var(--inp) !important; color: var(--txt) !important; border-color: var(--borde) !important; }
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { background: var(--inp) !important; color: var(--txt2) !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li { background: var(--card) !important; color: var(--txt) !important; }
[data-baseweb="tab-list"] button p { color: var(--txt2); }
[data-baseweb="tab-list"] button[aria-selected="true"] p { color: var(--acc); }
[data-testid="stSidebar"] .stButton button { color: var(--txt) !important; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label { color: var(--txt) !important; }
div[role="dialog"] { background: var(--card) !important; color: var(--txt) !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--borde) !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] { color: var(--txt2) !important; }
[data-testid="stApp"], [data-testid="stSidebar"], .brand .t1, .legend, .risk, .step, .mrow, .kpi, .card, .howto { color: var(--txt); }
[data-testid="stApp"] input, [data-testid="stApp"] textarea { color: var(--txt) !important; -webkit-text-fill-color: var(--txt) !important; }
[data-testid="stSelectbox"] [role="group"] { background: var(--inp) !important; border-color: var(--borde) !important; color: var(--txt) !important; }
[data-testid="stSelectbox"] svg, [data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { color: var(--mut) !important; }
[role="listbox"], [role="option"] { background: var(--card) !important; color: var(--txt) !important; }
[role="option"]:hover, [role="option"][data-focused] { background: var(--card2) !important; }
[data-testid="stSidebarCollapseButton"] svg, [data-testid="stBaseButton-headerNoPadding"] svg { color: var(--mut) !important; }
</style>""", unsafe_allow_html=True)

st.markdown("""
<style>
.block-container { padding-top: 3.2rem; padding-bottom: 1rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--borde); }
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { overflow: hidden !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: .2rem; padding-bottom: .5rem; }
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: .7rem; }
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start !important; padding: .45rem .9rem;
        background: var(--card); border: 1px solid var(--borde); font-size: .86rem; min-height: 2.2rem; }
section[data-testid="stSidebar"] .stButton button > div, section[data-testid="stSidebar"] .stButton button > div > span { justify-content: flex-start !important; width: 100%; text-align: left; }
section[data-testid="stSidebar"] .stButton button p { text-align: left; }
section[data-testid="stSidebar"] .stButton button:hover { border-color: var(--acc); color: var(--acc); }
.brand { display:flex; gap:10px; align-items:center; margin: 0 0 6px 0; }
.brand .logo { width:34px; height:34px; border-radius:9px; background: linear-gradient(135deg,#2563EB,#60A5FA);
               display:flex; align-items:center; justify-content:center; }
.brand .t1 { font-weight:700; font-size:1rem; line-height:1.1; }
.brand .t2 { color: var(--mut); font-size:.75rem; }
.side-h { color: var(--mut); font-size:.7rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin:18px 0 2px; }
.legend { display:flex; flex-direction:column; gap:9px; font-size:.84rem; margin-top:8px; }
.legend span.d { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:8px; }
.side-foot { color: var(--mut); font-size:.72rem; line-height:1.45; margin-top: 22px; padding-top: 14px; border-top: 1px solid var(--borde); }
.side-foot a { color: var(--acc); }

.topbar { display:flex; align-items:center; gap:14px; background: var(--hero);
          border:1px solid var(--borde); border-radius:14px; padding:14px 20px; }
.topbar .logo { width:44px; height:44px; border-radius:11px; background: rgba(96,165,250,.15);
                display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.topbar h1 { font-size:1.35rem; margin:0; padding:0; color:var(--fuerte) !important; line-height:1.2; }
.topbar p { margin:2px 0 0 0; color: var(--mut); font-size:.86rem; }
.pills { display:flex; gap:6px; flex-wrap:wrap; margin-top:7px; }
.pill { display:inline-flex; gap:5px; align-items:center; font-size:.72rem; color:var(--txt2); padding:2px 9px;
        border-radius:999px; background: rgba(148,163,184,.10); border:1px solid rgba(148,163,184,.18); }

.sec { display:flex; gap:7px; align-items:center; font-size:.74rem; font-weight:700; letter-spacing:.07em;
       text-transform:uppercase; color: var(--acc); margin: 0 0 4px 0; }
div[data-testid="stForm"] { background: var(--card); border:1px solid var(--borde) !important; border-radius:14px;
       padding: 14px 18px 16px; }
div[data-testid="stForm"] div[data-testid="stVerticalBlock"] { gap: .55rem; }
div[data-testid="stForm"] label p { font-size: .84rem; color: var(--txt2); }

.risk { border-radius: 14px; padding: 18px 22px; border:1px solid; }
.risk .lbl { display:flex; gap:8px; align-items:center; font-size:.74rem; text-transform:uppercase; letter-spacing:.08em; color: var(--mut); }
.risk .val { font-size: 2.4rem; font-weight: 800; line-height:1.1; margin: 6px 0 2px 0; }
.risk .sub { font-size: .9rem; color:var(--txt2); }
.risk.alto { background: rgba(239,68,68,.10); border-color: rgba(239,68,68,.45); } .risk.alto .val { color:var(--rojo); }
.risk.medio { background: rgba(245,158,11,.10); border-color: rgba(245,158,11,.45); } .risk.medio .val { color:var(--ambar); }
.risk.bajo { background: rgba(16,185,129,.10); border-color: rgba(16,185,129,.45); } .risk.bajo .val { color:var(--verde); }
.bar { background: rgba(148,163,184,.18); height: 8px; border-radius: 99px; margin-top: 12px; overflow:hidden; }
.bar > div { height:100%; border-radius:99px; }
.step { display:flex; gap:12px; align-items:center; padding:9px 12px; border:1px solid var(--borde);
        border-radius: 10px; margin-bottom: 7px; background: var(--card); }
.step .n { flex: 0 0 24px; height:24px; border-radius:7px; background: rgba(96,165,250,.16); color: var(--acc);
           font-weight:700; font-size:.78rem; display:flex; align-items:center; justify-content:center; }
.step .t { font-size:.88rem; color:var(--txt2); } .step .t b { color:var(--fuerte); }
.step code { background: rgba(96,165,250,.12); color: var(--code); padding: 1px 6px; border-radius: 5px; }
.mrow { display:flex; align-items:center; gap:12px; padding: 9px 0; border-bottom: 1px solid var(--borde); }
.mrow:last-child { border-bottom: none; }
.mrow .name { flex: 0 0 160px; font-weight:600; font-size:.9rem; }
.mrow .name small { display:block; font-weight:400; font-size:.72rem; color: var(--mut); }
.mrow .track { flex: 1; background: rgba(148,163,184,.15); height: 10px; border-radius: 99px; overflow:hidden; }
.mrow .fill { height:100%; border-radius:99px; }
.mrow .pct { flex: 0 0 48px; text-align:right; font-weight:700; font-variant-numeric: tabular-nums; }
.tag { flex: 0 0 96px; text-align:center; font-size:.7rem; font-weight:700; padding:3px 8px; border-radius:99px; letter-spacing:.04em; }
.tag.si { background: rgba(239,68,68,.15); color:var(--rojo); } .tag.no { background: rgba(16,185,129,.15); color:var(--verde); }
.kpi { background: var(--card); border:1px solid var(--borde); border-radius:12px; padding:12px 14px; }
.kpi .h { display:flex; justify-content:space-between; align-items:center; font-weight:700; font-size:.92rem; margin-bottom:8px; }
.kpi .badge { font-size:.68rem; font-weight:700; padding:2px 8px; border-radius:99px; }
.kpi .grid { display:grid; grid-template-columns: 1fr 1fr; gap:6px 12px; }
.kpi .g .l { color: var(--mut); font-size:.7rem; text-transform:uppercase; letter-spacing:.05em; }
.kpi .g .v { font-size:1.15rem; font-weight:700; font-variant-numeric: tabular-nums; }
.card { background: var(--card); border:1px solid var(--borde); border-radius:12px; padding:14px 16px; height:100%; }
.card h4 { display:flex; gap:8px; align-items:center; margin:0 0 6px 0; font-size:1rem; }
.card p, .card li { color:var(--txt2); font-size:.88rem; }
.tbl { width:100%; border-collapse:collapse; font-size:.84rem; background:var(--card); border:1px solid var(--borde); border-radius:12px; overflow:hidden; }
.tbl th { text-align:left; color:var(--mut); font-weight:600; padding:9px 12px; border-bottom:1px solid var(--borde); }
.tbl td { padding:9px 12px; border-bottom:1px solid var(--borde); color:var(--txt2); font-variant-numeric:tabular-nums; }
.tbl tr:last-child td { border-bottom:none; }
.howto { display:flex; gap:12px; margin-bottom:12px; }
.howto .n { flex:0 0 28px; height:28px; border-radius:8px; background: rgba(96,165,250,.16); color: var(--acc);
            font-weight:700; display:flex; align-items:center; justify-content:center; }
.howto .t b { display:block; margin-bottom:2px; } .howto .t span { color: var(--mut); font-size:.88rem; }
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
COLORES = dict(zip(["Árbol de Decisión", "Random Forest", "SVM (RBF)"], PAL["mod"]))
NOMBRES = {
    "ANTIGUEDAD_ANIOS": "Antigüedad en el RNP (años)",
    "MAX_EMPRESAS_POR_PERSONA": "Máx. otras empresas de un integrante",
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
EJEMPLOS = {  # nombre: (icono material, valores)
    "Empresa limpia": (":material/verified_user:", {}),
    "Socios en empresas sancionadas": (":material/hub:", dict(max_emp=3, n_vinc=2)),
    "Historial de penalidades": (":material/receipt_long:", dict(forma=EIRL, n_per=1, n_soc=1, n_pen=3,
                                                                 m_pen=15000.0, n_cpen=2)),
    "Caso dudoso (modelos discrepan)": (":material/balance:", dict(antig=9.0, max_emp=2)),
    "Dato fuera de rango": (":material/report:", dict(antig=30.0)),
}
for k, v in DEF.items():
    st.session_state.setdefault(k, v)


def cargar_ejemplo(nombre):
    for k, v in {**DEF, **EJEMPLOS[nombre][1]}.items():
        st.session_state[k] = v
    st.session_state["auto_eval"] = True


@st.dialog("Cómo usar esta web", width="large")
def ayuda():
    pasos = [
        ("Elige un caso o ingresa tus datos", "En el panel izquierdo hay 5 casos de ejemplo que se evalúan con un clic. "
                                              "También puedes escribir el perfil de cualquier postor en el formulario."),
        ("Completa los tres bloques", "Perfil societario (forma, antigüedad, socios), estructura y red (vínculos con otras "
                                      "empresas) e historial contractual (penalidades). Pasa el cursor por el ícono (?) "
                                      "de cada campo para ver qué significa."),
        ("Pulsa «Evaluar riesgo»", "El Árbol de Decisión, que es el modelo oficial, asigna un nivel BAJO (< 50 %), "
                                   "MEDIO (50–66 %) o ALTO (≥ 66 %) y sugiere una acción."),
        ("Lee el porqué", "La ruta de decisión muestra las reglas exactas que llevaron al resultado. Así cualquier "
                          "observación al postor queda motivada."),
        ("Compara con las cajas negras", "Random Forest y SVM dan una segunda opinión. Si no coinciden, aparece un aviso "
                                         "para derivar el caso a revisión humana."),
        ("Atiende las alertas", "Si un valor está fuera del rango con el que se entrenó el modelo, la web lo avisa: "
                                "el resultado es menos confiable."),
    ]
    html = "".join(f'<div class="howto"><div class="n">{i}</div><div class="t"><b>{t}</b><span>{d}</span></div></div>'
                   for i, (t, d) in enumerate(pasos, 1))
    st.markdown(html, unsafe_allow_html=True)
    st.markdown("La pestaña **Comparativo de modelos** muestra las métricas, curvas ROC, matrices de confusión, "
                "importancia de variables y las pruebas de robustez. **Acerca del modelo** resume datos, decisión de "
                "arquitectura y limitaciones.")
    st.caption("Herramienta académica de apoyo. No reemplaza la evaluación legal del Tribunal de Contrataciones del Estado.")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="side-h">Casos de ejemplo</div>', unsafe_allow_html=True)
    for nombre, (icono, _) in EJEMPLOS.items():
        st.button(nombre, icon=icono, on_click=cargar_ejemplo, args=(nombre,), width="stretch")
    st.markdown('<div class="side-h">Niveles de riesgo</div>'
                '<div class="legend">'
                '<div><span class="d" style="background:#34D399"></span><b>Bajo</b> · menos de 50 %</div>'
                '<div><span class="d" style="background:#FBBF24"></span><b>Medio</b> · 50 % a 66 %</div>'
                '<div><span class="d" style="background:#F87171"></span><b>Alto</b> · 66 % o más</div></div>'
                '<div class="side-foot">Datos abiertos del OECE (ex OSCE). Herramienta académica: no reemplaza la '
                'evaluación del Tribunal de Contrataciones del Estado. '
                '<a href="https://github.com/deepboy00/riesgo-proveedores-oece" target="_blank">Código en GitHub</a></div>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------- encabezado
h1, h2 = st.columns([30, 1.4], vertical_alignment="center")
with h1:
    st.markdown(f"""
    <div class="topbar">
      <div class="logo">{ico("shield", 24, PAL["acc"])}</div>
      <div>
        <h1>Clasificación de idoneidad y riesgo de proveedores del Estado</h1>
        <p>Estima, antes de adjudicar, cuánto se parece un postor a los proveedores sancionados y explica por qué.</p>
        <div class="pills">
          <span class="pill">{ico("branch", 12)} Árbol de Decisión · oficial</span>
          <span class="pill">{ico("layers", 12)} Random Forest</span>
          <span class="pill">{ico("target", 12)} SVM (RBF)</span>
          <span class="pill">{ico("database", 12)} 369 647 proveedores del RNP</span>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)
with h2:
    if st.button("", icon=":material/priority_high:", help="Cómo usar esta web", type="primary"):
        ayuda()

tab1, tab2, tab3 = st.tabs([":material/manage_search: Evaluar un postor", ":material/monitoring: Comparativo de modelos",
                            ":material/info: Acerca del modelo"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    with st.form("postor", border=False):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown(f'<div class="sec">{ico("building", 14)} Perfil societario</div>', unsafe_allow_html=True)
            st.selectbox("Forma societaria", FORMAS, key="forma")
            st.number_input(NOMBRES["ANTIGUEDAD_ANIOS"], 0.0, 100.0, step=0.5, key="antig",
                            help="Años desde el inicio de vigencia de su conformación en el RNP")
            st.number_input(NOMBRES["N_SOCIOS"], 0, 1000, key="n_soc")
            st.number_input(NOMBRES["N_REPRESENTANTES"], 0, 100, key="n_rep")
        with c2:
            st.markdown(f'<div class="sec">{ico("network", 14)} Estructura y red</div>', unsafe_allow_html=True)
            st.number_input(NOMBRES["N_ORGANOS"], 0, 1000, key="n_org")
            st.number_input(NOMBRES["N_PERSONAS"], 1, 1000, key="n_per",
                            help="Personas distintas (socios, representantes y órganos)")
            st.number_input(NOMBRES["MAX_EMPRESAS_POR_PERSONA"], 0, 500, key="max_emp",
                            help="El mayor número de OTRAS empresas del RNP en las que participa alguno de sus integrantes")
            st.number_input(NOMBRES["N_VINCULOS_SANCIONADOS"], 0, 500, key="n_vinc",
                            help="Empresas sancionadas que comparten socios o representantes con este postor")
        with c3:
            st.markdown(f'<div class="sec">{ico("file", 14)} Historial contractual</div>', unsafe_allow_html=True)
            st.number_input(NOMBRES["N_PENALIDADES"], 0, 10000, key="n_pen")
            st.number_input(NOMBRES["MONTO_PENALIDADES"], 0.0, 1e11, step=1000.0, key="m_pen")
            st.number_input(NOMBRES["N_CONTRATOS_PENALIZADOS"], 0, 1000, key="n_cpen")
            st.slider(NOMBRES["PCT_EXTRANJEROS"], 0, 100, key="pct_ext")
        enviado = st.form_submit_button("Evaluar riesgo", type="primary", icon=":material/query_stats:", width="stretch")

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
        nivel, css, col = (("ALTO", "alto", PAL["rojo"]) if pa >= 0.66 else
                           ("MEDIO", "medio", PAL["ambar"]) if pa >= 0.5 else ("BAJO", "bajo", PAL["verde"]))
        accion = {"alto": "Revisión documental exhaustiva antes de adjudicar.",
                  "medio": "Verificar antecedentes y vínculos societarios.",
                  "bajo": "Sin alertas: continuar el procedimiento regular."}[css]

        st.write("")
        if fuera:
            st.warning("**Datos fuera del rango de entrenamiento:** " + ", ".join(fuera) +
                       ". El modelo está extrapolando (la SVM es especialmente poco confiable aquí). "
                       "Se recomienda revisión humana.", icon=":material/warning:")
        if len(set(cls.values())) > 1:
            st.info("**Los modelos no coinciden.** El caso está cerca de la frontera de decisión: "
                    "derivar a revisión manual por un especialista.", icon=":material/balance:")

        a, b = st.columns([1, 1.35], gap="large")
        with a:
            icono = "alert" if css != "bajo" else "check"
            st.markdown(f"""
            <div class="risk {css}">
              <div class="lbl">{ico(icono, 15, col)} Nivel de riesgo · Árbol de Decisión</div>
              <div class="val">{nivel}</div>
              <div class="sub">Puntaje <b>{pa:.0%}</b> · {accion}</div>
              <div class="bar"><div style="width:{pa*100:.0f}%;background:{col}"></div></div>
            </div>""", unsafe_allow_html=True)
        with b:
            st.markdown(f'<div class="sec">{ico("branch", 14)} Ruta de decisión del árbol</div>', unsafe_allow_html=True)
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
            st.markdown(f'<div class="sec">{ico("compare", 14)} Contraste caja blanca vs. caja negra</div>',
                        unsafe_allow_html=True)
            expl = {"Árbol de Decisión": "Alta", "Random Forest": "Media", "SVM (RBF)": "Baja"}
            rows = ""
            for n, v in p.items():
                tag = '<span class="tag si">RIESGO</span>' if cls[n] else '<span class="tag no">SIN RIESGO</span>'
                rows += (f'<div class="mrow"><div class="name">{n}<small>Explicabilidad {expl[n]}</small></div>'
                         f'<div class="track"><div class="fill" style="width:{v*100:.0f}%;background:{COLORES[n]}"></div></div>'
                         f'<div class="pct">{v:.0%}</div>{tag}</div>')
            st.markdown(rows, unsafe_allow_html=True)
            st.caption("En la SVM la probabilidad viene de una calibración de Platt posterior al entrenamiento y puede no "
                       "coincidir con su clasificación, que usa la distancia al hiperplano.")

# ----------------------------------------------------------------------------- tab 2
ESC_COLOR = alt.Scale(domain=list(COLORES), range=list(COLORES.values()))


def _cfg(ch, h=340):
    return (ch.properties(height=h).configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=PAL["mut"], titleColor=PAL["txt2"], gridColor=PAL["grid"], domainColor=PAL["dom"],
                            labelFontSize=11, titleFontSize=12)
            .configure_legend(labelColor=PAL["txt2"], titleColor=PAL["txt2"], orient="bottom", labelFontSize=12)
            .configure_title(color=PAL["txt"], fontSize=14, anchor="start"))


with tab2:
    res = pd.read_csv(RES / "fase2_comparativo.csv")
    cols = st.columns(3, gap="medium")
    for col, (_, r) in zip(cols, res.iterrows()):
        c = COLORES[r.Modelo]
        col.markdown(f"""
        <div class="kpi"><div class="h"><span>{r.Modelo}</span>
          <span class="badge" style="background:{c}22;color:{c}">Explicabilidad {r.Explicabilidad}</span></div>
          <div class="grid">
            <div class="g"><div class="l">F1-Score</div><div class="v">{r['F1-Score']:.3f}</div></div>
            <div class="g"><div class="l">ROC-AUC</div><div class="v">{r['ROC-AUC']:.3f}</div></div>
            <div class="g"><div class="l">Recall</div><div class="v">{r.Recall:.3f}</div></div>
            <div class="g"><div class="l">Entrenamiento</div><div class="v">{r['T. entrenamiento (s)']:.2f} s</div></div>
          </div></div>""", unsafe_allow_html=True)
    st.write("")

    g1, g2, g3, g4, g5, g6 = st.tabs([":material/bar_chart: Métricas", ":material/show_chart: Curvas ROC",
                                      ":material/grid_on: Matrices de confusión", ":material/leaderboard: Importancia",
                                      ":material/bolt: Robustez (Fase 3)", ":material/account_tree: Árbol"])
    with g1:
        m = res.melt(id_vars="Modelo", value_vars=["Accuracy", "Precisión", "Recall", "F1-Score", "ROC-AUC"],
                     var_name="Métrica", value_name="Valor")
        a, b = st.columns([2, 1], gap="large")
        with a:
            ch = alt.Chart(m).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("Métrica:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Modelo:N"),
                y=alt.Y("Valor:Q", scale=alt.Scale(domain=[0, 1]), title="Valor"),
                color=alt.Color("Modelo:N", scale=ESC_COLOR, title=None),
                tooltip=["Modelo", "Métrica", alt.Tooltip("Valor:Q", format=".4f")])
            st.altair_chart(_cfg(ch.properties(title="Métricas de clasificación (clase sancionado)")),
                            width="stretch", theme=None)
        with b:
            t = res[["Modelo", "T. entrenamiento (s)", "T. inferencia (s)"]].melt(
                id_vars="Modelo", var_name="Tiempo", value_name="Segundos")
            ch = alt.Chart(t).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("Modelo:N", title=None), yOffset="Tiempo:N",
                x=alt.X("Segundos:Q", scale=alt.Scale(type="log", domain=[0.001, 1000]), title="Segundos (escala log)",
                        axis=alt.Axis(values=[0.001, 0.01, 0.1, 1, 10, 100, 1000], format="~g")),
                x2=alt.datum(0.001),
                color=alt.Color("Modelo:N", scale=ESC_COLOR, legend=None),
                opacity=alt.Opacity("Tiempo:N", scale=alt.Scale(range=[1, .45]), title=None, legend=alt.Legend(columns=1)),
                tooltip=["Modelo", "Tiempo", alt.Tooltip("Segundos:Q", format=".3f")])
            st.altair_chart(_cfg(ch.properties(title="Complejidad temporal")), width="stretch", theme=None)
        cab = "".join(f"<th>{c}</th>" for c in res.columns)
        fil = "".join("<tr>" + "".join(f"<td>{v:.4f}</td>" if isinstance(v, float) else f"<td>{v}</td>" for v in r)
                      + "</tr>" for r in res.itertuples(index=False))
        st.markdown(f'<table class="tbl"><thead><tr>{cab}</tr></thead><tbody>{fil}</tbody></table>', unsafe_allow_html=True)
    with g2:
        roc = pd.read_csv(RES / "roc_puntos.csv")
        auc = dict(zip(res.Modelo, res["ROC-AUC"]))
        roc["Leyenda"] = roc.Modelo.map(lambda n: f"{n} (AUC {auc[n]:.3f})")
        esc = alt.Scale(domain=[f"{n} (AUC {auc[n]:.3f})" for n in COLORES], range=list(COLORES.values()))
        lineas = alt.Chart(roc).mark_line(strokeWidth=2.5).encode(
            x=alt.X("FPR:Q", title="Tasa de falsos positivos"), y=alt.Y("TPR:Q", title="Tasa de verdaderos positivos"),
            color=alt.Color("Leyenda:N", scale=esc, title=None),
            tooltip=["Modelo", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 5], color=PAL["dom"]).encode(
            x="x:Q", y="y:Q")
        st.altair_chart(_cfg((lineas + diag).properties(title="Curvas ROC en el conjunto de prueba"), 420),
                        width="stretch", theme=None)
    with g3:
        cm = pd.read_csv(RES / "confusion.csv")
        cm["Pct"] = cm.N / cm.groupby(["Modelo", "Real"]).N.transform("sum")
        cols = st.columns(3, gap="medium")
        for col, n in zip(cols, COLORES):
            d = cm[cm.Modelo == n]
            base = alt.Chart(d).encode(x=alt.X("Predicho:N", title="Predicho", axis=alt.Axis(labelAngle=0)),
                                       y=alt.Y("Real:N", title="Real"))
            heat = base.mark_rect(cornerRadius=6).encode(
                color=alt.Color("Pct:Q", scale=alt.Scale(range=[PAL["card2"], COLORES[n]]), legend=None),
                tooltip=["Real", "Predicho", "N", alt.Tooltip("Pct:Q", format=".1%")])
            txt = base.mark_text(fontSize=16, fontWeight="bold").encode(
                text="N:Q", color=alt.condition("datum.Pct > 0.45", alt.value("#FFFFFF"), alt.value(PAL["txt"])))
            col.altair_chart(_cfg((heat + txt).properties(title=n), 280), width="stretch", theme=None)
        st.caption("Filas: clase real. Columnas: clase predicha. El color indica el porcentaje de cada fila.")
    with g4:
        imp = pd.read_csv(RES / "importancias.csv").head(10).melt(id_vars="variable", var_name="Modelo",
                                                                  value_name="Importancia")
        imp["Modelo"] = imp.Modelo.replace({"Árbol": "Árbol de Decisión"})
        imp["Variable"] = imp.variable.map(lambda v: NOMBRES.get(v, v.replace("FORMA_SOCIETARIA_", "Forma: ").title()))
        orden = imp[imp.Modelo == "Random Forest"].sort_values("Importancia", ascending=False).Variable.tolist()
        ch = alt.Chart(imp).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Variable:N", sort=orden, title=None), yOffset="Modelo:N",
            x=alt.X("Importancia:Q", axis=alt.Axis(format="%"), title="Importancia (reducción de Gini)"),
            color=alt.Color("Modelo:N", scale=ESC_COLOR, title=None),
            tooltip=["Variable", "Modelo", alt.Tooltip("Importancia:Q", format=".1%")])
        st.altair_chart(_cfg(ch.properties(title="Importancia de variables: Árbol vs. Random Forest"), 460),
                        width="stretch", theme=None)
        st.caption("La SVM con kernel RBF no ofrece importancias nativas: es la caja más negra de las tres.")
    with g5:
        f3 = pd.read_csv(RES / "fase3_perturbacion.csv")
        corto = {"0": "Línea base", "1": "30 % faltante", "2": "30 % en cero", "3": "30 % con ruido",
                 "4": "30 % fuera de rango", "5": "Monto en miles", "6": "Categoría nueva"}
        f3["Caso"] = f3.Escenario.str[0].map(corto)
        ch = alt.Chart(f3).mark_bar(cornerRadiusEnd=4, clip=True).encode(
            x=alt.X("Caso:N", sort=list(corto.values()), title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
            xOffset="Modelo:N",
            y=alt.Y("AUC:Q", scale=alt.Scale(domain=[0.55, 0.8]), title="ROC-AUC", axis=alt.Axis(format=".2f")),
            y2=alt.datum(0.55),
            color=alt.Color("Modelo:N", scale=ESC_COLOR, title=None),
            tooltip=["Escenario", "Modelo", alt.Tooltip("AUC:Q", format=".3f"),
                     alt.Tooltip("ΔAUC vs base:Q", format="+.3f"), alt.Tooltip("F1:Q", format=".3f")])
        st.altair_chart(_cfg(ch.properties(title="AUC ante fallos simulados de la variable principal (antigüedad)"), 400),
                        width="stretch", theme=None)
        c = pd.read_csv(RES / "fase3_curva_degradacion.csv")
        c["Porcentaje"] = c.frac * 100
        a, b = st.columns(2, gap="large")
        for col, met in ((a, "AUC"), (b, "F1")):
            ln = alt.Chart(c).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("Porcentaje:Q", title="% de la antigüedad perdido (imputado)"),
                y=alt.Y(f"{met}:Q", scale=alt.Scale(zero=False), title=met),
                color=alt.Color("Modelo:N", scale=ESC_COLOR, title=None),
                tooltip=["Modelo", "Porcentaje", alt.Tooltip(f"{met}:Q", format=".3f")])
            rule = alt.Chart(pd.DataFrame({"x": [30]})).mark_rule(strokeDash=[4, 4], color=PAL["mut"]).encode(x="x:Q")
            col.altair_chart(_cfg((ln + rule).properties(title=f"Degradación progresiva · {met}"), 300),
                             width="stretch", theme=None)
        st.caption("La SVM colapsa con datos fuera de rango (AUC 0,61); Random Forest es el más estable en conjunto.")
    with g6:
        st.image(str(BASE / "figuras" / "arbol.png"), caption="Primeros 3 de 4 niveles del Árbol de Decisión desplegado",
                 width="stretch")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    tarjetas = [
        ("target", "Problema", "<p>Estimar el riesgo de que un nuevo postor se parezca a los proveedores sancionados por el "
                               "Tribunal de Contrataciones del Estado, <b>antes</b> de adjudicarle una obra.</p>"),
        ("database", "Datos", "<ul><li><b>Universo:</b> 369 647 personas jurídicas del RNP (OECE).</li>"
                              "<li><b>Clase positiva:</b> 5 494 RUC con inhabilitación o multa.</li>"
                              "<li><b>Control:</b> 21 976 proveedores no sancionados (4 por cada sancionado).</li></ul>"),
        ("layers", "Decisión de arquitectura", "<p>Con un F1 casi idéntico (≈ 0,47) se despliega el <b>Árbol de Decisión</b> "
                                               "(max_depth = 4): cada resultado se justifica con reglas legibles, como exige "
                                               "el deber de motivación del acto administrativo. Corre sin GPU y es el más rápido.</p>"),
        ("alert", "Limitaciones", "<ul><li>Detecta correlaciones con sanciones pasadas, no fraude.</li>"
                                  "<li>Las empresas recién creadas sin historial salen de bajo riesgo (punto ciego).</li>"
                                  "<li>Solo cubre personas jurídicas (RUC 20).</li></ul>"),
    ]
    for fila in (tarjetas[:2], tarjetas[2:]):
        cols = st.columns(2, gap="medium")
        for col, (ic, tit, body) in zip(cols, fila):
            col.markdown(f'<div class="card"><h4>{ico(ic, 18, PAL["acc"])} {tit}</h4>{body}</div>', unsafe_allow_html=True)
        st.write("")
