"""Fase 1a - Construccion del dataset analitico (un registro por proveedor/RUC).

Fuentes (OECE, Plataforma Nacional de Datos Abiertos):
  - inhabilitados.csv        : proveedores sancionados con inhabilitacion
  - multas.csv               : proveedores sancionados con multa
  - penalidades.csv          : penalidades aplicadas en ejecucion contractual
  - conformacion_juridica.csv: RNP - socios, representantes y organos de cada proveedor

Universo: personas juridicas inscritas en el RNP (RUC 20...).
Etiqueta: SANCIONADO = 1 si el RUC figura en inhabilitados o multas, 0 en caso contrario
(grupo de control de proveedores no sancionados).
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data_raw"
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
FECHA_REF = pd.Timestamp("2026-12-12")
RATIO_CONTROL = 4          # controles por cada sancionado
SEED = 42


def leer(nombre, **kw):
    return pd.read_csv(RAW / nombre, sep="|", encoding="latin1", dtype=str,
                       on_bad_lines="skip", **kw)


# --- 1. Sanciones ----------------------------------------------------------
inh = leer("inhabilitados.csv")
mul = leer("multas.csv")
for d in (inh, mul):
    d["RUC"] = d["RUC"].str.strip()
sancionados = set(inh.RUC) | set(mul.RUC)

# --- 2. Penalidades (historial de ejecucion contractual) --------------------
pen = leer("penalidades.csv")
pen.columns = [c.strip().upper().replace(" ", "_") for c in pen.columns]
pen["RUC"] = pen["RUC_CONTRATISTA"].str.strip()
pen["MONTO"] = pd.to_numeric(pen["MONTO"].str.replace(",", ""), errors="coerce")
pen_agg = pen.groupby("RUC").agg(
    N_PENALIDADES=("MONTO", "size"),
    MONTO_PENALIDADES=("MONTO", "sum"),
    N_CONTRATOS_PENALIZADOS=("ID_CONTRATO", "nunique"),
)

# --- 3. RNP: conformacion juridica (por bloques, archivo de ~220 MB) --------
cols = ["TIPO_DOCUMENTO", "NUMERO_DOCUMENTO", "RUC", "TIPO_CONF_JURIDICA",
        "FECHA_INICIO_VIGENCIA", "DE_FORMA_SOCIETARIA"]
partes = []
for ch in leer("conformacion_juridica.csv", usecols=cols, chunksize=500_000):
    ch["RUC"] = ch["RUC"].str.strip()
    ch["NUMERO_DOCUMENTO"] = ch["NUMERO_DOCUMENTO"].str.strip()
    ch = ch[ch.RUC.str.startswith("20", na=False)]
    partes.append(ch)
rnp = pd.concat(partes, ignore_index=True)
rnp["FECHA"] = pd.to_datetime(rnp["FECHA_INICIO_VIGENCIA"], format="%Y%m%d", errors="coerce")
rnp["EXTRANJERO"] = rnp["TIPO_DOCUMENTO"].str.contains("EXTRANJ|PASAPORTE", case=False, na=False)
print("RNP filas:", len(rnp), "RUC unicos:", rnp.RUC.nunique())

tipo = rnp["TIPO_CONF_JURIDICA"].fillna("")
rnp["ES_SOCIO"] = tipo.str.contains("SOCIO")
rnp["ES_REPRES"] = tipo.str.contains("REPRES")
rnp["ES_ORGANO"] = tipo.str.contains("ORGANO")

g = rnp.groupby("RUC")
base = pd.DataFrame({
    "N_PERSONAS": g["NUMERO_DOCUMENTO"].nunique(),
    "N_SOCIOS": g["ES_SOCIO"].sum(),
    "N_REPRESENTANTES": g["ES_REPRES"].sum(),
    "N_ORGANOS": g["ES_ORGANO"].sum(),
    "PCT_EXTRANJEROS": g["EXTRANJERO"].mean(),
    "FECHA_MIN": g["FECHA"].min(),
    "FECHA_MAX": g["FECHA"].max(),
    "FORMA_SOCIETARIA": g["DE_FORMA_SOCIETARIA"].agg(lambda s: s.mode().iat[0] if s.notna().any() else np.nan),
})
base["ANTIGUEDAD_ANIOS"] = (FECHA_REF - base.FECHA_MIN).dt.days / 365.25
base["ANIOS_DESDE_ULT_CAMBIO"] = (FECHA_REF - base.FECHA_MAX).dt.days / 365.25

# --- 4. Variable de red: vinculos con otras empresas / empresas sancionadas --
pers = rnp[["NUMERO_DOCUMENTO", "RUC"]].dropna().drop_duplicates()
pers = pers[pers.NUMERO_DOCUMENTO.str.len() >= 6]
pers["SANC"] = pers.RUC.isin(sancionados).astype(int)
por_persona = pers.groupby("NUMERO_DOCUMENTO").agg(N_EMP=("RUC", "size"), N_SANC=("SANC", "sum"))
pers = pers.join(por_persona, on="NUMERO_DOCUMENTO")
# se descuenta la propia empresa para evitar fuga de la etiqueta
pers["OTRAS_EMP"] = pers.N_EMP - 1
pers["OTRAS_SANC"] = pers.N_SANC - pers.SANC
red = pers.groupby("RUC").agg(
    MAX_EMPRESAS_POR_PERSONA=("OTRAS_EMP", "max"),
    N_VINCULOS_SANCIONADOS=("OTRAS_SANC", "sum"),
)
base = base.join(red).join(pen_agg)
for c in ["N_PENALIDADES", "MONTO_PENALIDADES", "N_CONTRATOS_PENALIZADOS",
          "MAX_EMPRESAS_POR_PERSONA", "N_VINCULOS_SANCIONADOS"]:
    base[c] = base[c].fillna(0)

base["SANCIONADO"] = base.index.isin(sancionados).astype(int)
base = base.drop(columns=["FECHA_MIN", "FECHA_MAX"]).reset_index()
print("Universo RNP (juridicas):", base.shape, "sancionados:", base.SANCIONADO.sum())
base.to_csv(OUT / "universo_rnp.csv.gz", index=False)

# --- 5. Muestra caso-control ------------------------------------------------
pos = base[base.SANCIONADO == 1]
neg = base[base.SANCIONADO == 0].sample(n=min(len(pos) * RATIO_CONTROL, (base.SANCIONADO == 0).sum()),
                                         random_state=SEED)
ds = pd.concat([pos, neg]).sample(frac=1, random_state=SEED).reset_index(drop=True)
ds.to_csv(OUT / "dataset_modelo.csv", index=False)
print("Dataset de modelado:", ds.shape)
print(ds.SANCIONADO.value_counts())
print("Sancionados sin registro en RNP (no entran al modelo):",
      len({r for r in sancionados if r.startswith("20")} - set(base.RUC)))
