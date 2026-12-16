# Clasificación de idoneidad y riesgo de proveedores del Estado (Caso 3 · OECE)

Proyecto académico de Machine Learning con datos abiertos del Organismo Especializado para las
Contrataciones Públicas Eficientes (OECE, ex OSCE), publicados en la Plataforma Nacional de Datos Abiertos del Perú.

- **App web (Streamlit):** `app/app.py`
- **Pipeline:** `src/01_construir_dataset.py` → `src/02_modelar.py` → `src/03_perturbacion.py`
- **Modelos:** Árbol de Decisión (desplegado), Random Forest y SVM (RBF)

## Ejecutar localmente
```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

## Fuentes
- Proveedores sancionados con inhabilitación (OECE)
- Proveedores sancionados con multa (OECE)
- Penalidades de contratistas (OECE)
- Personas declaradas en la conformación jurídica de proveedores en el RNP (OECE)

Los datos crudos no se incluyen por su tamaño; los scripts indican cómo reconstruirlos.

> Herramienta académica de apoyo. No reemplaza la evaluación legal del Tribunal de Contrataciones del Estado.
