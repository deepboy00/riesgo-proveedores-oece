"""Genera el informe final en Word (.docx)."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figuras", ROOT / "resultados"
APP_URL = "https://riesgo-proveedores-oece.streamlit.app"
REPO_URL = "https://github.com/deepboy00/riesgo-proveedores-oece"
AZUL = RGBColor(0x1F, 0x3A, 0x5F)

cfg = json.load(open(RES / "config.json", encoding="utf-8"))
f2 = pd.read_csv(RES / "fase2_comparativo.csv")
f3 = pd.read_csv(RES / "fase3_perturbacion.csv")
ood = pd.read_csv(RES / "fase3_ood.csv")
imp = pd.read_csv(RES / "importancias.csv")

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Cm(2.5))

st = doc.styles
st["Normal"].font.name = "Calibri"; st["Normal"].font.size = Pt(11)
st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.15
for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
    h = st[f"Heading {lvl}"]
    h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = AZUL
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
    h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True


def P(texto="", bold_prefix=None, align=None, italic=False, size=None):
    p = doc.add_paragraph()
    if bold_prefix:
        r = p.add_run(bold_prefix); r.bold = True
    r = p.add_run(texto); r.italic = italic
    if size: r.font.size = Pt(size)
    p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def B(texto, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        r = p.add_run(bold_prefix); r.bold = True
    p.add_run(texto); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


_fig = [0]; _tab = [0]


def FIGURA(nombre, pie, ancho=15.5):
    doc.add_picture(str(FIG / nombre), width=Cm(ancho))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    _fig[0] += 1
    p = P(f"Figura {_fig[0]}. {pie}", align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=9)
    p.paragraph_format.space_after = Pt(10)


def sombrear(celda, color):
    tcPr = celda._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def TABLA(encab, filas, titulo, anchos=None, fuente=9):
    _tab[0] += 1
    p = P(f"Tabla {_tab[0]}. {titulo}", align=WD_ALIGN_PARAGRAPH.LEFT, size=9.5)
    p.runs[0].bold = True; p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1, cols=len(encab)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(encab):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(str(h)); r.bold = True
        r.font.size = Pt(fuente); r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); sombrear(c, "1F3A5F")
    for k, fila in enumerate(filas):
        cells = t.add_row().cells
        for i, v in enumerate(fila):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(fuente)
            if k % 2: sombrear(cells[i], "EEF2F7")
    if anchos:
        for row in t.rows:
            for i, w in enumerate(anchos):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def salto():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ============================ CARATULA ======================================
for _ in range(2): doc.add_paragraph()
for txt, sz, b in (("[NOMBRE DE LA UNIVERSIDAD]", 18, True), ("[Facultad / Escuela Profesional]", 13, False),
                   ("", 10, False), ("Curso: [NOMBRE DEL CURSO] — Sección B2", 12, False)):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(txt); r.font.size = Pt(sz); r.bold = b; r.font.color.rgb = AZUL
for _ in range(3): doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("DESARROLLO DE APLICACIÓN ML"); r.font.size = Pt(14); r.bold = True
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Caso 3: Clasificación de Idoneidad y Riesgo de Proveedores del Estado"); r.font.size = Pt(20); r.bold = True
r.font.color.rgb = AZUL
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Árbol de Decisión vs. Random Forest vs. Máquinas de Soporte Vectorial con datos abiertos del OECE")
r.font.size = Pt(12); r.italic = True
for _ in range(4): doc.add_paragraph()
for et, val in (("Estudiante: ", "AQUINO ALEJO, Angelo Percy"), ("Docente: ", "[NOMBRE DEL DOCENTE]"),
                ("Aplicación web: ", APP_URL), ("Repositorio: ", REPO_URL)):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(et); r.bold = True; p.add_run(val)
for _ in range(4): doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run("Lima, Perú — diciembre de 2026").font.size = Pt(12)
salto()

# ============================ INDICE ========================================
doc.add_heading("Índice", 1)
p = doc.add_paragraph()
for tag, txt in (("begin", None), (None, 'TOC \\o "1-3" \\h \\z \\u'), ("separate", None)):
    r = p.add_run()
    if tag:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
p.add_run("Clic derecho → «Actualizar campo» para generar el índice.").italic = True
r = p.add_run(); e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r._r.append(e)
salto()

# ============================ 1. INTRODUCCION ===============================
doc.add_heading("1. Introducción", 1)
P("Cada año el Estado peruano adjudica miles de contratos de bienes, servicios, consultorías y obras a través del "
  "Sistema Electrónico de Contrataciones del Estado (SEACE). Cuando un contratista incumple, presenta documentos "
  "falsos o información inexacta, el Tribunal de Contrataciones del Estado (TCE) puede sancionarlo con una multa o "
  "con la inhabilitación temporal o definitiva para contratar con el Estado. Sin embargo, la sanción llega después "
  "del daño: la obra ya se paralizó o el servicio ya no se prestó. Este trabajo explora si los datos públicos del "
  "Organismo Especializado para las Contrataciones Públicas Eficientes (OECE, antes OSCE) permiten anticipar el "
  "riesgo de un postor antes de adjudicarle un contrato.")
P("El enfoque no es solo maximizar una métrica, sino auditar críticamente el comportamiento de tres algoritmos con "
  "filosofías opuestas: un Árbol de Decisión (caja blanca, reglas legibles), un Random Forest (ensamble de cientos de "
  "árboles) y una Máquina de Soporte Vectorial con kernel RBF (frontera geométrica en un espacio de alta dimensión). "
  "En un contexto de función pública, donde todo acto administrativo debe estar motivado y es impugnable, la "
  "capacidad de explicar una decisión pesa tanto como la precisión. El trabajo se complementa con una aplicación web "
  f"desplegada en producción ({APP_URL}) que permite a cualquier usuario evaluar un postor.")

# ============================ 2. TAREA ======================================
doc.add_heading("2. Tarea a realizar", 1)
TABLA(["Elemento", "Descripción"], [
    ["Caso", "3 — Clasificación de Idoneidad y Riesgo de Proveedores del Estado"],
    ["Dataset oficial", "Proveedores sancionados con inhabilitación vigente y con multa — OECE (datosabiertos.gob.pe)"],
    ["Problema sistémico", "Modelar el nivel de riesgo de incumplimiento o fraude de un nuevo postor antes de adjudicar una "
                           "obra. Como el dataset solo contiene sancionados, se debe construir un grupo de control de "
                           "proveedores no sancionados."],
    ["Algoritmos obligatorios", "Árboles de Decisión vs. Bosques Aleatorios vs. Máquinas de Soporte Vectorial (SVM)"],
    ["Giro de ingeniería", "Enfrentamiento directo de Caja Blanca (Árbol) vs. Caja Negra (Random Forest/SVM) bajo el marco "
                           "normativo legal público."],
    ["Entregables", "Informe (Fases 1–4) y aplicación web funcional que expone el modelo a usuarios finales."],
], "Ficha del caso asignado", anchos=[4, 12])
P("La pregunta de negocio se formula como una clasificación binaria: dado el perfil societario, la red de vínculos "
  "y el historial de ejecución contractual de una persona jurídica inscrita en el Registro Nacional de Proveedores "
  "(RNP), ¿pertenece al grupo de proveedores sancionados por el TCE (clase 1) o al grupo de control (clase 0)? La "
  "probabilidad estimada se traduce en un nivel de riesgo (bajo, medio o alto) para priorizar la revisión humana.")

# ============================ 3. SOLUCION ===================================
doc.add_heading("3. Solución", 1)
P("La solución se implementó en Python 3 (pandas, scikit-learn, matplotlib) en cuatro scripts reproducibles "
  f"publicados en {REPO_URL}: 01_construir_dataset.py, 02_modelar.py, 03_perturbacion.py y 04_informe.py. La "
  "Figura 1 resume la arquitectura de datos.")
TABLA(["Capa", "Componente", "Detalle"], [
    ["Ingesta", "Plataforma Nacional de Datos Abiertos / wiki PNDA del OECE", "4 archivos CSV delimitados por «|», codificación Latin-1"],
    ["Integración", "Llave RUC", "Unión de sanciones, penalidades y conformación jurídica del RNP"],
    ["Ingeniería de variables", "Agregación por proveedor", "Perfil societario, red de vínculos e historial de penalidades (11 numéricas + 1 categórica)"],
    ["Muestreo", "Caso-control 1:4", "5 494 sancionados + 21 976 controles aleatorios"],
    ["Modelado", "Pipelines de scikit-learn", "Preprocesamiento diferencial por algoritmo + clasificador"],
    ["Servicio", "Streamlit Community Cloud", "App web con explicación de la ruta de decisión y guardarraíles de entrada"],
], "Arquitectura de datos de la solución", anchos=[3, 5, 8])

# ---------------------------- FASE 1 ----------------------------------------
doc.add_heading("3.1 Fase 1: Preprocesamiento del dataset", 2)
doc.add_heading("3.1.1 Descarga y descripción de los datasets originales", 3)
P("Los conjuntos de datos se ubicaron en la Plataforma Nacional de Datos Abiertos buscando «sancionados» y «OECE». "
  "Las fichas del portal enlazan a la wiki pública del OECE (Portal Nacional de Datos Abiertos – PNDA), de donde se "
  "descargaron los CSV con fecha de corte 12/12/2026 (sanciones) y 01/12/2026 (RNP).")
TABLA(["Dataset (OECE)", "Filas", "Col.", "RUC únicos", "Uso en el modelo"], [
    ["Proveedores sancionados con inhabilitación", "9 803", "8", "6 215", "Etiqueta (clase 1)"],
    ["Proveedores sancionados con multa", "3 717", "9", "2 709", "Etiqueta (clase 1)"],
    ["Penalidades de contratistas (2017–2026)", "15 191", "8", "3 470", "Variables de historial"],
    ["Conformación jurídica de proveedores (RNP)", "1 491 948", "9", "369 647*", "Universo y grupo de control"],
], "Dimensiones de los datasets originales (*personas jurídicas, RUC 20)", anchos=[6.2, 2, 1.2, 2.2, 4.4])
P("Campos del dataset principal de sanciones:", bold_prefix=None)
TABLA(["Campo", "Tipo", "Descripción / observación"], [
    ["FECHA_CORTE", "Fecha", "Fecha de generación del listado (semanal)"],
    ["RUC", "Texto (11)", "Llave de integración. 65 % son personas jurídicas (prefijo 20)"],
    ["NOMBRE_RAZONODENOMINACIONSOCIAL", "Texto", "Razón social. Se descarta (identificador, dato personal en personas naturales)"],
    ["FECHA_INICIO / FECHA_FIN", "Fecha", "Vigencia de la sanción. FECHA_FIN vacía en 11,3 % = inhabilitación definitiva"],
    ["NUMERO_RESOLUCION", "Texto", "Resolución del TCE"],
    ["ID / DE_MOTIVO_INFRACCION", "Categórica", "Literal infringido del art. 50 de la Ley 30225 (p. ej. documentos falsos, información inexacta)"],
    ["MONTO (solo multas)", "Numérico", "Monto de la multa en soles"],
], "Diccionario de campos del dataset de sanciones", anchos=[5, 2.5, 8.5])
P("Las infracciones más frecuentes en inhabilitación son: contratar estando impedido (2 232), ocasionar la resolución "
  "del contrato (1 521), presentar información inexacta (2 467 en dos redacciones) y presentar documentos falsos (1 669). "
  "En multas domina el incumplimiento injustificado de la obligación de perfeccionar el contrato (95 %).")

doc.add_heading("3.1.2 Construcción del grupo de control", 3)
P("El dataset asignado solo contiene la clase positiva; entrenar con él es imposible. Se construyó el grupo de control "
  "a partir del universo del RNP: las 369 647 personas jurídicas que declararon su conformación societaria ante el "
  "OECE. Un RUC es positivo si figura en alguno de los dos listados de sanciones (5 494 coincidencias; 537 RUC "
  "sancionados no tienen registro en el RNP y quedan fuera). La tasa de sanción en el universo es de 1,49 %. Para "
  "que los algoritmos vean suficientes positivos sin perder realismo, se tomó una muestra caso-control de 4 controles "
  "aleatorios por cada sancionado (27 470 proveedores, 20 % positivos), y además se usaron pesos de clase balanceados.")
P("Advertencia de auditoría: ", bold_prefix=None).runs[0].bold = True
doc.paragraphs[-1].add_run(
    "un grupo de control mal diseñado puede producir métricas infladas si el modelo aprende la forma en que se armó la "
    "muestra en lugar del riesgo real. Para evitarlo: (1) ambos grupos provienen de la misma fuente (RNP), con las mismas "
    "variables calculadas del mismo modo; (2) se excluyeron el RUC y la razón social; (3) la variable de red descuenta a "
    "la propia empresa. Que el rendimiento final sea moderado (AUC ≈ 0,75) y no casi perfecto es evidencia de que no hay "
    "fuga de la etiqueta.")

doc.add_heading("3.1.3 Ingeniería de variables", 3)
TABLA(["Variable", "Grupo", "Definición"], [
    ["ANTIGUEDAD_ANIOS", "Perfil", "Años desde el inicio de vigencia más antiguo de su conformación en el RNP"],
    ["FORMA_SOCIETARIA", "Perfil", "SAC, EIRL, SRL, SA, asociación u «OTRAS» (<1 %)"],
    ["N_PERSONAS / N_SOCIOS / N_REPRESENTANTES / N_ORGANOS", "Estructura", "Conteos de integrantes por rol"],
    ["PCT_EXTRANJEROS", "Estructura", "Proporción de integrantes con carné de extranjería o pasaporte"],
    ["MAX_EMPRESAS_POR_PERSONA", "Red", "Mayor número de OTRAS empresas del RNP en las que participa alguno de sus integrantes"],
    ["N_VINCULOS_SANCIONADOS", "Red", "Empresas sancionadas (distintas de ella) que comparten socios o representantes"],
    ["N_PENALIDADES / MONTO_PENALIDADES / N_CONTRATOS_PENALIZADOS", "Historial", "Penalidades por mora u otras en contratos previos"],
], "Variables derivadas por proveedor", anchos=[6, 2.2, 7.8])

doc.add_heading("3.1.4 Matriz de correlación", 3)
FIGURA("matriz_correlacion.png", "Matriz de correlación de Pearson de las variables numéricas y la etiqueta.", 14.5)
P("Comentarios sobre la matriz:")
B(" ANTIGUEDAD_ANIOS y ANIOS_DESDE_ULT_CAMBIO tienen correlación ≈ 1 (el RNP registra una sola fecha de vigencia "
  "por proveedor en la mayoría de casos). Se eliminó la segunda por redundancia (multicolinealidad perfecta).",
  "Redundancia:")
B(" N_PERSONAS, N_SOCIOS y N_ORGANOS están fuertemente correlacionadas entre sí (tamaño de la empresa); también "
  "N_PENALIDADES con N_CONTRATOS_PENALIZADOS. Esto no afecta a los árboles, pero sí reparte el peso en la SVM.",
  "Bloques colineales:")
B(" las variables con mayor correlación lineal con SANCIONADO son la antigüedad (0,27), los vínculos con "
  "sancionados (0,22), el número de empresas por persona (0,20) y los contratos penalizados (0,17). Ninguna supera 0,3: "
  "el problema no es linealmente separable y ninguna variable por sí sola delata la etiqueta.",
  "Relación con la etiqueta:")
B(" la antigüedad positiva no significa que «ser antiguo cause sanción»: una empresa con más años ha tenido más "
  "tiempo de exposición para ser sancionada (sesgo de exposición). Se discute en la Fase 4.", "Cautela causal:")

doc.add_heading("3.1.5 Estrategia de limpieza", 3)
for pre, txt in (
        ("Lectura robusta: ", "archivos en Latin-1 con separador «|»; 124 filas de penalidades con un separador extra en la "
                              "descripción se descartaron (0,8 %)."),
        ("Normalización de llaves: ", "RUC y números de documento con espacios y tabulaciones al inicio se recortaron."),
        ("Filtro de universo: ", "solo personas jurídicas (RUC 20), porque el RNP de conformación no cubre personas naturales."),
        ("Duplicados: ", "un mismo proveedor puede tener varias sanciones; se colapsó a un registro por RUC."),
        ("Fechas: ", "conversión de AAAAMMDD a fecha; la antigüedad se mide a la fecha de corte 12/12/2026."),
        ("Categorías raras: ", "formas societarias con menos de 1 % se agruparon en «OTRAS»."),
        ("Variables excluidas: ", "RUC, razón social, número de resolución y fechas de la sanción (posteriores al hecho: fuga)."),
        ("Valores faltantes: ", "tras la agregación no quedan nulos; la ausencia de penalidades o vínculos es un cero real.")):
    B(txt, pre)

doc.add_heading("3.1.6 Tratamiento de datos dispersos", 3)
sp = cfg["sparsity"]
P(f"Las variables de historial y de red son estructuralmente dispersas: N_PENALIDADES tiene {sp['N_PENALIDADES']:.1%} "
  f"de ceros, N_VINCULOS_SANCIONADOS {sp['N_VINCULOS_SANCIONADOS']:.1%}, PCT_EXTRANJEROS {sp['PCT_EXTRANJEROS']:.1%} y "
  f"MAX_EMPRESAS_POR_PERSONA {sp['MAX_EMPRESAS_POR_PERSONA']:.1%}. Estos ceros no son datos faltantes: significan «nunca "
  "fue penalizado». Por eso no se imputan ni se eliminan. La variable categórica se codifica con One-Hot en formato de "
  "matriz dispersa (scipy CSR), que almacena solo los valores distintos de cero y reduce memoria y tiempo de cómputo.")

doc.add_heading("3.1.7 Escalado diferencial según la sensibilidad de cada algoritmo", 3)
TABLA(["Algoritmo", "¿Sensible a la escala?", "Transformación aplicada", "Justificación"], [
    ["Árbol de Decisión", "No", "Ninguna (variables originales)", "Los cortes «x ≤ umbral» son invariantes a transformaciones monótonas; "
                                                                  "conservar la escala original mantiene las reglas legibles (soles, años)."],
    ["Random Forest", "No", "Ninguna", "Mismo motivo; además es robusto a valores atípicos."],
    ["SVM (RBF)", "Sí, crítica", "log(1+x) + estandarización z", "El kernel RBF usa distancias euclidianas: sin escalar, MONTO_PENALIDADES "
                                                                 "(hasta 2,5 × 10⁸) dominaría a PCT_EXTRANJEROS (0–1). log1p reduce la asimetría."],
], "Escalado diferencial por algoritmo", anchos=[3, 2.5, 3.8, 6.7])

# ---------------------------- FASE 2 ----------------------------------------
doc.add_heading("3.2 Fase 2: Cuadro comparativo de rendimiento sistémico", 2)
P(f"Se dividió la muestra en entrenamiento (80 %, n = {cfg['n_train']:,}) y prueba (20 %, n = {cfg['n_test']:,}) de "
  "forma estratificada. Los hiperparámetros se eligieron con validación cruzada estratificada sobre el conjunto de "
  "entrenamiento. Todas las métricas de clasificación se reportan para la clase positiva (sancionado).".replace(",", " "))
filas = []
for _, r in f2.iterrows():
    filas.append([r.Modelo, f"{r.Accuracy:.4f}", f"{r['Precisión']:.4f}", f"{r.Recall:.4f}", f"{r['F1-Score']:.4f}",
                  f"{r['ROC-AUC']:.4f}", f"{r['T. entrenamiento (s)']:.3f}", f"{r['T. inferencia (s)']:.3f}", r.Explicabilidad])
TABLA(["Modelo", "Accuracy", "Precisión", "Recall", "F1", "ROC-AUC", "T. entren. (s)", "T. infer. (s)", "Explicab."],
      filas, "Cuadro comparativo de rendimiento sistémico (conjunto de prueba, 5 494 proveedores)",
      anchos=[3, 1.6, 1.7, 1.5, 1.5, 1.6, 1.8, 1.7, 1.6], fuente=8.5)
P("Configuración final: Árbol con max_depth = 4, min_samples_leaf = 20; Random Forest con 300 árboles y "
  f"min_samples_leaf = 5; SVM con kernel RBF, C = {cfg['svm_C']} y gamma = «{cfg['svm_gamma']}». Todos con "
  "class_weight = «balanced». Tiempos medidos en una laptop con CPU de consumo; la inferencia es sobre los 5 494 casos.")
FIGURA("matrices_confusion.png", "Matrices de confusión en el conjunto de prueba.", 16)
FIGURA("roc.png", "Curvas ROC de los tres modelos.", 10)
P("Lectura crítica del cuadro:")
B(" los tres modelos empatan técnicamente en F1 (0,468–0,470). Random Forest gana en AUC por apenas 0,012 sobre el "
  "árbol. La complejidad adicional de las cajas negras no compra rendimiento.", "Empate en desempeño:")
B(" la SVM tiene el mejor recall (0,70: detecta más sancionados) a costa de la peor precisión (0,35). En compras "
  "públicas un falso positivo es grave: bloquear o demorar a un postor sin motivo vulnera la libre concurrencia.",
  "Trade-off precisión/recall:")
B(" el árbol entrena en 0,04 s; el Random Forest es unas 54 veces más lento y la SVM unas 5 000 veces más lenta (188 s, "
  "porque su costo crece entre O(n²) y O(n³) y la calibración de probabilidades repite el ajuste con validación cruzada "
  "interna). En inferencia, la SVM es unas 600 veces más lenta que el árbol.", "Complejidad temporal:")
B(" una precisión cercana a 0,37 con 20 % de positivos implica un lift de casi 2 veces sobre el azar. Es un filtro "
  "para priorizar revisión, no un veredicto.", "Utilidad real:")

doc.add_heading("Auditoría de sobreajuste del árbol y ajuste del parámetro C de la SVM", 3)
FIGURA("arbol_max_depth.png", "F1 de entrenamiento vs. validación según la profundidad del árbol.", 12)
P("A partir de la profundidad 6 la curva de entrenamiento sigue subiendo mientras la de validación baja: el árbol "
  "empieza a memorizar. Se eligió max_depth = 4, el menor nivel cuyo F1 de validación está a menos de un punto del "
  "máximo. Así se privilegia la explicabilidad: un árbol de 4 niveles produce reglas de, como máximo, 4 condiciones.")
grid = [[eval(g["params"])["clf__C"], eval(g["params"])["clf__gamma"], f"{float(g['mean_test_score']):.4f}"] for g in cfg["svm_grid"]]
TABLA(["C", "gamma", "F1 medio (CV-3)"], grid, "Búsqueda de hiperparámetros de la SVM (submuestra de 6 000 casos)", anchos=[3, 3, 4])
P("C controla el costo de clasificar mal: con C = 10 el margen se estrecha y el modelo se ajusta al ruido (F1 cae a "
  "0,46); con C = 0,1 el margen es demasiado blando. C = 1 equilibra ambos extremos.")

doc.add_heading("Caja blanca vs. caja negra: explicabilidad", 3)
FIGURA("importancias.png", "Importancia de variables (reducción de impureza de Gini).", 13)
FIGURA("arbol.png", "Primeros niveles del Árbol de Decisión desplegado.", 16.5)
P("El árbol se lee como una política de compras: «si la empresa tiene menos de 7,6 años en el RNP, no registra "
  "penalidades, sus socios participan en otras empresas y al menos una de ellas está sancionada → riesgo». Cada "
  "predicción se justifica con 2 a 4 reglas. El Random Forest promedia 300 árboles distintos: sus importancias globales "
  "coinciden con el árbol (antigüedad 53 %, empresas por persona 14 %, vínculos sancionados 9 %), pero no existe una "
  "ruta única que explique un caso concreto. La SVM no ofrece importancias nativas: su decisión es la distancia a un "
  "hiperplano en un espacio de dimensión infinita inducido por el kernel RBF.")

# ---------------------------- FASE 3 ----------------------------------------
doc.add_heading("3.3 Fase 3: Análisis de perturbación y robustez (filtro crítico)", 2)
P("La variable principal, según la importancia de ambos modelos de árboles, es ANTIGUEDAD_ANIOS. Se simularon fallos "
  "de producción sobre el conjunto de prueba, cada uno repetido con 5 semillas aleatorias. Los modelos no se "
  "reentrenaron: se evalúa lo que pasaría con un modelo ya desplegado.")
orden = ["Árbol de Decisión", "Random Forest", "SVM (RBF)"]
filas = []
for esc in sorted(f3.Escenario.unique()):
    sub = f3[f3.Escenario == esc].set_index("Modelo")
    filas.append([esc] + [f"{sub.loc[m, 'AUC']:.3f} ({sub.loc[m, 'ΔAUC vs base']:+.3f})" for m in orden]
                 + [f"{sub.loc[m, 'F1']:.3f}" for m in orden])
TABLA(["Escenario", "AUC Árbol", "AUC RF", "AUC SVM", "F1 Árbol", "F1 RF", "F1 SVM"], filas,
      "Resultados de las perturbaciones (AUC y, entre paréntesis, variación respecto a la línea base)",
      anchos=[5.2, 2.1, 2.1, 2.1, 1.5, 1.5, 1.5], fuente=8)
FIGURA("perturbacion_auc.png", "ROC-AUC de cada modelo bajo cada escenario de fallo.", 16)
FIGURA("curva_degradacion.png", "Degradación progresiva: porcentaje de la variable principal perdido e imputado con la mediana.", 16)

doc.add_heading("Datos fuera de distribución (intentos de hacer fallar al modelo)", 3)
filas = [[r.Caso] + [str(r[m]) for m in orden] for _, r in ood.iterrows()]
TABLA(["Caso sintético", "P(riesgo) Árbol", "P(riesgo) RF", "P(riesgo) SVM"], filas,
      "Probabilidad de riesgo asignada a casos imposibles o extremos", anchos=[7.5, 2.8, 2.8, 2.9])
for pre, txt in (
        ("SVM — fallo silencioso: ", "ante valores extremos (1 000 penalidades, S/ 10 000 millones, 40 vínculos sancionados) "
                                     "devuelve 0,35: el kernel RBF decae a cero lejos de los vectores de soporte y el "
                                     "modelo «olvida» la evidencia, justo donde el riesgo es más obvio."),
        ("SVM — caída: ", "con valores negativos (error de captura) log(1+x) produce NaN y la predicción lanza ValueError. "
                          "En producción, el servicio se cae."),
        ("Árboles — saturación: ", "extrapolan con la hoja del extremo (0,83–0,94): respuesta acotada y coherente con la "
                                   "intuición, aunque no «saben» que el dato es absurdo."),
        ("Punto ciego compartido: ", "una empresa recién creada, sin socios en otras empresas ni historial, recibe riesgo bajo "
                                     "en los tres modelos (0,07–0,16). Una empresa fachada constituida para una sola "
                                     "licitación pasaría el filtro. El modelo no sustituye la verificación documental.")):
    B(txt, pre)

doc.add_heading("Respuesta conceptual: degradación del 30 % de la variable principal", 3)
P("Pregunta: si una política pública o una falla de infraestructura degrada la calidad o la disponibilidad del 30 % "
  "de la variable principal, ¿qué algoritmo colapsa primero y cuál se mantiene estable?", italic=True)
P("La SVM colapsa primero. Cuando el fallo es de calidad (valores corruptos que el sistema no detecta), su AUC cae de "
  "0,747 a 0,608 con un 30 % de antigüedades fuera de rango (−0,140, cuatro veces más que los árboles), y con un 30 % "
  "cargado en cero es el modelo que más pierde (−0,041). La razón es geométrica: la SVM decide por distancias en un "
  "espacio estandarizado. Un valor corrupto desplaza al proveedor a una región del espacio sin vectores de soporte, "
  "donde el kernel RBF devuelve valores cercanos a cero y la clasificación queda a merced del sesgo del modelo. Además, "
  "su preprocesamiento (log1p y escalado z con media y desviación del entrenamiento) amplifica cualquier valor "
  "imposible y puede romper el servicio.", bold_prefix="Colapsa primero: ")
P("El Random Forest es el más estable en conjunto. Su peor caída de AUC en todos los escenarios es de −0,036; mantiene "
  "el AUC más alto en 6 de los 7 escenarios y su respuesta a valores extremos es acotada. La estabilidad viene de su "
  "redundancia: cada árbol se entrena con una muestra bootstrap y un subconjunto aleatorio de variables, de modo que "
  "muchos árboles deciden también con las variables de red e historial, que están correlacionadas con la antigüedad y "
  "sustituyen parcialmente la señal perdida. Los cortes por umbral, además, convierten cualquier valor extremo en «el "
  "último intervalo» en lugar de proyectarlo al infinito.", bold_prefix="Se mantiene estable: ")
P("Hay un matiz: si el fallo es de disponibilidad (el dato falta y se imputa con la mediana), la SVM es la que menos "
  "pierde (−0,017 de AUC), porque reparte su decisión entre todas las variables. En cambio, el árbol individual, con la "
  "antigüedad en el nodo raíz, ve caer su recall de 0,63 a 0,50: es un punto único de falla. La lección de arquitectura "
  "es que ningún modelo debe recibir datos sin validar. Por eso la aplicación incorpora guardarraíles de entrada que "
  "alertan cuando un valor sale del rango de entrenamiento y derivan el caso a revisión humana.",
  bold_prefix="Matiz importante: ")

# ---------------------------- FASE 4 ----------------------------------------
doc.add_heading("3.4 Fase 4: Conclusiones y decisiones de arquitectura", 2)
doc.add_heading("Matriz de decisión multicriterio", 3)
TABLA(["Criterio", "Peso", "Árbol", "Random Forest", "SVM (RBF)"], [
    ["Desempeño (F1 / AUC)", "25 %", "4 — F1 0,470 / AUC 0,744", "5 — F1 0,470 / AUC 0,756", "4 — F1 0,468 / AUC 0,747"],
    ["Explicabilidad y motivación legal", "30 %", "5 — reglas legibles por caso", "3 — importancias globales", "1 — sin explicación nativa"],
    ["Robustez en producción", "20 %", "3 — estable, pero punto único de falla", "5 — la más estable", "1 — colapsa y puede caerse"],
    ["Costo computacional y hardware", "15 %", "5 — 0,04 s, 3 KB", "4 — 2 s, 9 MB", "1 — 188 s, O(n²)"],
    ["Mantenibilidad / auditoría", "10 %", "5 — se revisa en papel", "3", "2"],
    ["Puntaje ponderado (1–5)", "100 %", "4,35", "4,05", "1,85"],
], "Matriz de decisión para el despliegue (escala 1 = peor, 5 = mejor)", anchos=[4.3, 1.4, 3.6, 3.4, 3.3], fuente=8.5)

doc.add_heading("Modelo ganador: Árbol de Decisión (con Random Forest como auditor)", 3)
P("Se despliega el Árbol de Decisión de profundidad 4 como modelo oficial. La decisión no se basa en la precisión "
  "matemática, donde hay empate técnico, sino en la viabilidad del despliegue en el sector público:")
for pre, txt in (
        ("Restricción legal: ", "la Ley N.º 27444 (TUO aprobado por D.S. 004-2019-JUS) exige que todo acto administrativo "
                                "esté debidamente motivado, y la Ley N.º 30225 garantiza los principios de libertad de "
                                "concurrencia, igualdad de trato y transparencia. Si un postor es observado, la entidad debe "
                                "poder decirle por qué. El árbol entrega esa motivación (por ejemplo, «menos de 7,6 años en el "
                                "RNP y vínculo con 2 empresas sancionadas»). Una SVM no puede hacerlo."),
        ("Restricción ética: ", "un modelo opaco puede discriminar sin que nadie lo note. El árbol hace visible, por ejemplo, "
                                "que la antigüedad pesa mucho, lo que podría perjudicar a micro y pequeñas empresas nuevas. "
                                "Ese sesgo se puede debatir y corregir solo si se ve. Por eso el modelo no excluye a nadie: "
                                "solo prioriza la revisión humana."),
        ("Protección de datos: ", "la Ley N.º 29733 limita el tratamiento de datos personales. El modelo trabaja con variables "
                                  "agregadas por empresa (conteos y proporciones) y no almacena DNI ni nombres. La app no "
                                  "permite buscar empresas reales por RUC, para evitar que se use como lista negra."),
        ("Restricción presupuestaria y de hardware: ", "el árbol pesa 3 KB, entrena en milisegundos y corre en cualquier "
                                                       "servidor sin GPU, incluso en el plan gratuito de Streamlit. "
                                                       "Reentrenarlo cada semana, cuando el OECE actualiza sus listados, cuesta "
                                                       "prácticamente nada. La SVM requeriría minutos de CPU por reentrenamiento, "
                                                       "y su tiempo crece de forma cuadrática con los datos."),
        ("Robustez compensada: ", "la debilidad del árbol (punto único de falla en la antigüedad) se mitiga con "
                                  "guardarraíles de entrada y con el Random Forest como segunda opinión: si ambos modelos "
                                  "discrepan, el caso pasa a revisión manual.")):
    B(txt, pre)

doc.add_heading("Arquitectura de despliegue", 3)
TABLA(["Componente", "Decisión"], [
    ["Interfaz", f"Aplicación Streamlit pública: {APP_URL}"],
    ["Código y versionado", f"GitHub: {REPO_URL} (despliegue continuo con cada commit)"],
    ["Modelo oficial", "Árbol de Decisión (joblib, 3 KB) con la explicación de su ruta de decisión en pantalla"],
    ["Modelos de contraste", "Random Forest y SVM se muestran como segunda opinión, con alerta si discrepan"],
    ["Guardarraíles", "Validación de rangos de entrada y aviso de extrapolación; las categorías nuevas se ignoran (handle_unknown)"],
    ["Reentrenamiento", "Semanal, con los listados actualizados del OECE; supervisar la deriva de la tasa de sanción"],
    ["Gobernanza", "La salida es una alerta de priorización, nunca una decisión automática de exclusión"],
], "Decisiones de arquitectura para producción", anchos=[4, 12])
P("Funcionamiento de la aplicación: el usuario ingresa el perfil del postor en un formulario de tres bloques (perfil "
  "societario, estructura y red, historial contractual). La app devuelve el nivel de riesgo (bajo, medio o alto), la "
  "ruta de reglas del árbol que justifica el resultado y una tabla con la opinión del Random Forest y de la SVM. Una "
  "segunda pestaña muestra el cuadro comparativo y los gráficos de robustez.")
if (FIG / "app_captura.png").exists():
    FIGURA("app_captura.png", "Aplicación web desplegada en Streamlit Community Cloud.", 16)

# ============================ CONCLUSIONES ==================================
doc.add_heading("4. Conclusiones", 1)
for txt in (
        "Es posible construir un clasificador de riesgo de proveedores únicamente con datos abiertos del OECE si se diseña "
        "con cuidado el grupo de control. Usar el RNP como universo común evitó la fuga de la etiqueta y produjo un "
        "rendimiento realista (AUC ≈ 0,75; lift de casi 2 veces), útil para priorizar fiscalización, no para sancionar.",
        "Las cajas negras no aportaron ventaja material: los tres algoritmos empatan en F1 (≈ 0,47). Random Forest supera al "
        "árbol por solo 0,012 de AUC, y la SVM cuesta unas 5 000 veces más tiempo de entrenamiento.",
        "La SVM es el modelo más frágil en producción: pierde hasta 0,14 de AUC ante datos corruptos, ignora evidencia "
        "extrema por el decaimiento del kernel RBF y se cae con valores negativos. Random Forest es el más estable por su "
        "redundancia interna.",
        "Las señales de riesgo más fuertes son la antigüedad en el RNP, la participación de socios o representantes en "
        "varias empresas y los vínculos con empresas ya sancionadas. Esto concuerda con la práctica de crear nuevas "
        "personas jurídicas para eludir inhabilitaciones.",
        "Bajo el marco normativo peruano (deber de motivación, libre concurrencia y protección de datos), el modelo ganador "
        "es el Árbol de Decisión. Su explicabilidad, bajo costo y facilidad de auditoría pesan más que una diferencia "
        "marginal de precisión. Se recomienda desplegarlo con guardarraíles y con el Random Forest como auditor.",
        "Limitaciones: la antigüedad arrastra un sesgo de exposición, solo se cubren personas jurídicas y las empresas "
        "nuevas sin historial son un punto ciego. Como trabajo futuro, se propone incorporar datos de adjudicaciones del "
        "SEACE (montos, entidades, número de postores) y validar el modelo con un corte temporal."):
    B(txt)

# ============================ BIBLIOGRAFIA ==================================
doc.add_heading("5. Bibliografía", 1)
refs = [
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). Classification and regression trees. Wadsworth.",
    "Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273–297. https://doi.org/10.1007/BF00994018",
    "Congreso de la República del Perú. (2011). Ley N.º 29733, Ley de Protección de Datos Personales. Diario Oficial El Peruano.",
    "Congreso de la República del Perú. (2014). Ley N.º 30225, Ley de Contrataciones del Estado. Diario Oficial El Peruano.",
    "Doshi-Velez, F., & Kim, B. (2017). Towards a rigorous science of interpretable machine learning. arXiv:1702.08608.",
    "Géron, A. (2022). Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow (3.ª ed.). O'Reilly Media.",
    "Ministerio de Justicia y Derechos Humanos. (2019). Decreto Supremo N.º 004-2019-JUS, Texto Único Ordenado de la Ley N.º 27444, "
    "Ley del Procedimiento Administrativo General. Diario Oficial El Peruano.",
    "Organismo Especializado para las Contrataciones Públicas Eficientes. (2026). Proveedores sancionados con inhabilitación vigente "
    "[Conjunto de datos]. Plataforma Nacional de Datos Abiertos. https://www.datosabiertos.gob.pe",
    "Organismo Especializado para las Contrataciones Públicas Eficientes. (2026). Proveedores sancionados con multa [Conjunto de datos]. "
    "Plataforma Nacional de Datos Abiertos. https://www.datosabiertos.gob.pe",
    "Organismo Especializado para las Contrataciones Públicas Eficientes. (2026). Personas declaradas en la conformación jurídica de "
    "proveedores en el RNP; Penalidades de contratistas [Conjuntos de datos]. Portal Nacional de Datos Abiertos del OECE. "
    "https://osce-gob-pe.atlassian.net/wiki/spaces/PNDA",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. "
    "En Advances in Large Margin Classifiers (pp. 61–74). MIT Press.",
    "Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models "
    "instead. Nature Machine Intelligence, 1(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x",
]
for r in refs:
    p = doc.add_paragraph(r); p.paragraph_format.left_indent = Cm(1.25); p.paragraph_format.first_line_indent = Cm(-1.25)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT

# Numeros de pagina en el pie
for s in doc.sections:
    fp = s.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = fp.add_run()
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText"); e.text = txt
        r._r.append(e)

out = ROOT / "Informe_Caso3_Riesgo_Proveedores_OECE.docx"
doc.save(out)
print("Guardado:", out)
