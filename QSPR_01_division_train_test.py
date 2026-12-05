#!/usr/bin/env python
# coding: utf-8

# # Notebook 1 — División entrenamiento/prueba de los 220 pigmentos por grupos de similitud
# 
# ## Propósito
# Dividir **una sola vez** los 220 pigmentos en un conjunto de entrenamiento (70 %) y uno de prueba (30 %), de modo que **(a) las estructuras parecidas nunca queden repartidas entre los dos** y **(b) ambos conjuntos sean lo más parecidos posible** en familia, clase, solubilidad y descriptores. Si un pigmento de la prueba tiene un «gemelo» en el entrenamiento, el modelo puede acertarlo por reconocimiento y no por predicción, y las métricas salen infladas (Wallach y Heifets, 2018, *J. Chem. Inf. Model.* 58, 916–932). Este cuaderno **solo construye y verifica la división**: no entrena ningún modelo y no usa ningún resultado de modelos.
# 
# ## Qué cambia respecto a la versión anterior (carpeta V2)
# - **Ya no hay restricción de comparabilidad con SolTranNet:** las referencias de la evaluación son ahora ESOL (ecuación original) y regresiones logísticas simples, que no se entrenaron con AqSolDB. Por eso los 220 pigmentos pueden entrar al conjunto de prueba.
# - **Prueba de 30 %** (unos 66 pigmentos) en lugar de ≈25 % de 160. El tamaño se eligió porque el ruido de las métricas baja despacio con el tamaño y se necesitan suficientes flavonoides (unos 45) y quinonas para reportar por familia; más de 30 % dejaría demasiado poco entrenamiento (estimación de simulación propia, con supuestos, no un resultado de los datos).
# - **Equilibrio explícito** por familia × clase, distribución de logS, pigmentos con logS dudoso y descriptores (MolLogP y MolWt), porque en la versión anterior el 83 % de la prueba eran flavonoides y no había carotenoides ni logS dudosos en ella.
# - **La prueba anterior ya se vio.** Esta división se rehízo porque el criterio de comparabilidad con SolTranNet dejó de aplicar y para poder reportar por familia, **no** para mejorar un resultado; el informe debe decirlo.
# 
# ## Diseño
# 1. **Grupos de similitud.** Similitud de Tanimoto entre todos los pares (huellas de Morgan de 2048 bits, radio 2); se unen en un mismo grupo todos los pares con similitud **≥ 0,70** (componentes conexas del grafo de similitud). Así, por construcción, **ningún par de pigmentos de grupos distintos alcanza 0,70**. Esto es más estricto que el agrupamiento Butina, que puede dejar pares muy parecidos en grupos distintos.
# 2. **Umbral.** 0,70 es el valor que usan Tran-Nguyen et al. (2023, *Nature Protocols* 18, 3460–3511) en su ejemplo; ellos mismos lo presentan como ajustable. **No es un valor validado para pigmentos**: debe declararse como una elección.
# 3. **Selección de grupos completos para la prueba.** Una búsqueda aleatoria con mejora local (semilla 42) elige grupos completos hasta cerca del 30 % de los pigmentos y minimiza un puntaje de desequilibrio: diferencias entre prueba y lo esperado (30 % del total) en cada una de estas categorías: familia × clase, cuartiles de logS, logS dudoso, terciles de MolLogP y de MolWt (este último con doble peso), número de solubles y tamaño total.
# 4. **Verificación por código** de que no hay fuga (ningún grupo cruza la división, ningún par entrenamiento–prueba llega a 0,70) y de que ambos conjuntos tienen las dos clases en cada familia relevante.
# 
# ## Limitaciones que hay que declarar
# - **Prueba pequeña** (unos 66 pigmentos, unos 27 solubles): cualquier métrica calculada sobre ella será ruidosa; los carotenoides (≈6) solo sirven para constatar su presencia, no para evaluarlos por separado.
# - **El equilibrio es aproximado:** con grupos de hasta 20 pigmentos que deben ir completos, no se puede igualar todo exactamente; la sección 4 muestra cuánto se logró y cuáles diferencias quedan.
# - **Equilibrar por logS y clase** hace que la prueba se parezca al entrenamiento en la distribución de la etiqueta (práctica estándar, no usa rendimiento de modelos), por lo que una prueba mala no podría atribuirse a un reparto desbalanceado de la etiqueta.
# - **Una sola partición:** otra semilla daría una prueba con otros pigmentos (la sección 6 mide cuánto cambia).
# - **Similitud residual:** garantizar que ningún par supere 0,70 no impide pares con 0,60–0,69.
# - Los criterios y pesos del puntaje son una propuesta de trabajo, no provienen de una fuente que los fije.
# - La clase «soluble» es logS ≥ −4 (corte del trabajo; no una frontera física).
# 
# ## Archivo necesario (en la misma carpeta que este cuaderno)
# `Pigmentos_curados.csv`.
# 
# ## Qué produce
# Dos archivos en la carpeta del cuaderno: **`Pigmentos_train.csv`** y **`Pigmentos_test.csv`**, con todas las columnas de `Pigmentos_curados.csv`, el grupo de similitud (`grupo_sim`) y la clase (`soluble`); el de prueba añade la similitud máxima de cada pigmento con el entrenamiento. Tablas y figuras en `resultados_division/`. Se ejecuta en unos minutos.

# ## 0. Preparación del entorno
# 
# **Qué hace.** Importa las bibliotecas y define el estilo de las figuras.
# 
# **Qué esperar.** Un diccionario con las versiones. Si falta algún paquete (por ejemplo RDKit), el error aparece aquí.

# In[ ]:


import os, platform, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

VERSIONES = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
             "scipy": __import__("scipy").__version__, "rdkit": rdkit.__version__, "matplotlib": matplotlib.__version__}
print(VERSIONES)

COL_FAM = {"Flavonoides": "#0072B2", "Quinonas": "#D55E00", "Carotenoides": "#009E73"}
COL_CLASE = {"Soluble": "#0072B2", "Insoluble": "#D55E00"}
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})

# ## 1. Configuración (única celda que conviene editar)
# 
# **Qué hace.** Define los parámetros de la división, las rutas y la carpeta de salida.
# 
# **Qué esperar.** El resumen de la configuración. Cambiar `UMBRAL_SIM`, `FRAC_TEST` o `SEED` cambia la división; con los valores por defecto se obtiene la división de referencia.

# In[ ]:


DATA_PATH = "Pigmentos_curados.csv"
SALIDA_TRAIN = "Pigmentos_train.csv"
SALIDA_TEST = "Pigmentos_test.csv"

SEED = 42
UMBRAL_LOGS = -4.0          # logS >= UMBRAL_LOGS -> soluble (clase positiva = 1)
UMBRAL_SIM = 0.70           # Tanimoto >= UMBRAL_SIM -> mismo grupo (Morgan, 2048 bits, radio 2)
FRAC_TEST = 0.30            # fracción de los pigmentos que va a la prueba
N_REINICIOS = 30            # reinicios de la búsqueda de la división
N_PASOS = 4000              # pasos de mejora local por reinicio
PESO_MW = 2.0               # peso extra del equilibrio de MolWt (en una prueba de factibilidad era el descriptor más desequilibrado)
N_SEMILLAS = 5              # semillas para medir cuánto cambia la división (sección 6)

OUT_DIR = Path("resultados_division")
FIG_DIR, TAB_DIR = OUT_DIR / "figuras", OUT_DIR / "tablas"
for _d in (FIG_DIR, TAB_DIR): _d.mkdir(parents=True, exist_ok=True)

print(f"semilla {SEED} | similitud para agrupar: Tanimoto >= {UMBRAL_SIM} | prueba ≈ {FRAC_TEST:.0%} | solubles: logS >= {UMBRAL_LOGS}")
print("Resultados en:", OUT_DIR.resolve())


def guardar(fig, nombre):
    fig.savefig(FIG_DIR / f"{nombre}.png", dpi=300, bbox_inches="tight")
    plt.show()

# ## 2. Datos y grupos de similitud
# 
# **Qué hace.** Lee los 220 pigmentos, calcula las huellas de Morgan y la matriz de similitud de todos contra todos, y forma los grupos de similitud (componentes conexas con Tanimoto ≥ 0,70). Comprueba que ningún grupo mezcla familias.
# 
# **Qué esperar.** Los recuentos (220 pigmentos, 89 solubles), el número de grupos (unos 114), el tamaño del mayor grupo (unos 20) y una tabla con la distribución del tamaño de los grupos.

# In[ ]:


if not Path(DATA_PATH).exists():
    raise FileNotFoundError(f"Falta '{DATA_PATH}' en {Path.cwd()}")
FEATS = ["MolLogP", "MolWt", "TPSA", "NumHDonors", "NumRotatableBonds", "AromaticProportion", "FractionCSP3"]
FAMS = ["Flavonoides", "Quinonas", "Carotenoides"]

df_all = pd.read_csv(DATA_PATH)
faltan = [c for c in ["ID", "SMILES", "Familia", "logS", "logS_dudoso", "clasificacion_dudosa"] + FEATS if c not in df_all.columns]
assert not faltan, f"Faltan columnas: {faltan}"
assert len(df_all) == 220 and df_all["ID"].is_unique, f"Se esperaban 220 pigmentos únicos y hay {len(df_all)}"
assert df_all[FEATS + ["logS"]].notna().all().all(), "Hay valores faltantes en descriptores o logS"
df_all["soluble"] = (df_all["logS"] >= UMBRAL_LOGS).astype(int)
print(f"Pigmentos: {len(df_all)} | solubles: {int(df_all.soluble.sum())} ({df_all.soluble.mean():.1%}) | logS dudoso: {int(df_all.logS_dudoso.sum())} | clasificación dudosa: {int(df_all.clasificacion_dudosa.sum())}")

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_fps = [_gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df_all["SMILES"]]
SIM = np.array([DataStructs.BulkTanimotoSimilarity(f, _fps) for f in _fps])
_n = len(df_all)
_A = (SIM >= UMBRAL_SIM) & ~np.eye(_n, dtype=bool)
NGRUPOS, COMP = connected_components(csr_matrix(_A), directed=False)
df_all["grupo_sim"] = COMP
assert df_all.groupby("grupo_sim")["Familia"].nunique().max() == 1, "Hay grupos que mezclan familias"
tam = pd.Series(np.bincount(COMP))
print(f"\nGrupos de similitud (Tanimoto >= {UMBRAL_SIM}): {NGRUPOS} | mayor grupo: {tam.max()} pigmentos | grupos de 1 pigmento: {int((tam == 1).sum())} | ningún grupo mezcla familias")
TAB_TAM = tam.value_counts().sort_index().rename_axis("pigmentos por grupo").rename("número de grupos").reset_index()
TAB_TAM.to_csv(TAB_DIR / "tamano_de_grupos.csv", index=False); display(TAB_TAM.T)

# ## 3. Construcción de la división
# 
# **Qué hace.** Define `generar_division()` y la aplica con la semilla 42. La función:
# 1. agrega los pigmentos por grupo y construye, para cada grupo, un vector de recuentos por categoría: familia × clase, cuartil de logS, logS dudoso, tercil de MolLogP, tercil de MolWt, solubles y tamaño;
# 2. fija como objetivo el 30 % de cada recuento del conjunto completo;
# 3. busca el conjunto de grupos completos cuya suma se acerque más a ese objetivo: parte de combinaciones aleatorias (`N_REINICIOS` reinicios) y las mejora cambiando grupos uno a uno o de a dos (`N_PASOS` pasos), aceptando solo los cambios que reducen el puntaje. El puntaje es la suma de las diferencias absolutas, ponderadas por 1/√(esperado+1), con doble peso para MolWt y un castigo de 3 por pigmento de diferencia en el tamaño de la prueba.
# 
# Todo lo que no queda en la prueba va a entrenamiento. Si ya existían `Pigmentos_train.csv` y `Pigmentos_test.csv`, antes de sobrescribirlos se comprueba si coinciden con la nueva división.
# 
# **Qué esperar.** Una frase con el tamaño de cada conjunto y el puntaje (menor es mejor) y, si existía un archivo previo, si coincide con él. Con la semilla 42 y los parámetros por defecto, la misma división se obtiene siempre.

# In[ ]:


def _matriz_categorias(d):
    d = d.copy()
    d["cel"] = d.Familia + "_" + d.soluble.astype(str)
    d["qlogS"] = "q" + pd.qcut(d.logS, 4, labels=False).astype(str)
    d["lp"] = "lp" + pd.qcut(d.MolLogP, 3, labels=False).astype(str)
    d["mw"] = "mw" + pd.qcut(d.MolWt, 3, labels=False).astype(str)
    cols = []
    for c in ("cel", "qlogS", "lp", "mw"):
        cols.append(pd.get_dummies(d[c]).astype(float))
    cols.append(pd.DataFrame({"dudoso": d.logS_dudoso.astype(float), "solubles": d.soluble.astype(float), "n": 1.0}, index=d.index))
    return pd.concat(cols, axis=1)


def generar_division(d_all, comp, seed, frac, reinicios=N_REINICIOS, pasos=N_PASOS, peso_mw=PESO_MW):
    d = d_all.reset_index(drop=True).copy(); d["grupo_sim"] = comp
    F = _matriz_categorias(d); cols = list(F.columns)
    grupos = np.sort(d.grupo_sim.unique())
    GF = F.groupby(d.grupo_sim.values).sum().loc[grupos].to_numpy()          # grupos x categorias
    tot = GF.sum(0); exp = frac * tot; T = round(frac * len(d)); i_n = cols.index("n")
    w = 1 / np.sqrt(exp + 1)
    for j, c in enumerate(cols):
        if c.startswith("mw"): w[j] *= peso_mw
    tam_ = GF[:, i_n]
    def puntaje(sel):
        obs = GF[sel].sum(0)
        return float((np.abs(obs - exp) * w).sum() + 3 * abs(obs[i_n] - T))
    rng_ = np.random.default_rng(seed); mejor = None
    for _ in range(reinicios):
        perm = rng_.permutation(len(grupos)); sel = np.zeros(len(grupos), bool); c = 0
        for i in perm:
            if c + tam_[i] <= T + 1: sel[i] = True; c += tam_[i]
            if c >= T - 1: break
        s = puntaje(sel)
        for _ in range(pasos):
            i = rng_.integers(len(grupos)); sel2 = sel.copy(); sel2[i] = ~sel2[i]
            if rng_.random() < 0.6:
                j = rng_.integers(len(grupos)); sel2[j] = ~sel2[j]
            s2 = puntaje(sel2)
            if s2 < s: sel, s = sel2, s2
        if mejor is None or s < mejor[0]: mejor = (s, sel.copy())
    s, sel = mejor
    out = d[["ID", "Familia", "grupo_sim", "logS", "soluble"]].copy()
    out["conjunto"] = np.where(d.grupo_sim.isin(grupos[sel]), "test", "train")
    out.attrs["puntaje"] = s
    return out


DIV = generar_division(df_all, COMP, SEED, FRAC_TEST)
es_te = (DIV["conjunto"] == "test").to_numpy(); es_tr = ~es_te
print(f"División construida: entrenamiento = {int(es_tr.sum())} pigmentos | prueba = {int(es_te.sum())} pigmentos ({int(DIV.loc[es_te, 'soluble'].sum())} solubles) | puntaje de desequilibrio = {DIV.attrs['puntaje']:.2f}")
if Path(SALIDA_TRAIN).exists() and Path(SALIDA_TEST).exists():
    _ant = set(pd.read_csv(SALIDA_TEST)["ID"]); _nuevo = set(DIV.loc[es_te, "ID"])
    _igual = _ant == _nuevo
    print(f"¿Coincide con los archivos existentes ('{SALIDA_TEST}')? {_igual}" + ("" if _igual else "  (se sobrescribirán con la nueva división)"))

# ## 4. Verificaciones: ¿hay fuga entre entrenamiento y prueba? ¿Qué tan equilibrada quedó?
# 
# **Qué hace.** (1) Comprueba por código, y se detiene si alguna falla, que: ningún pigmento está en los dos conjuntos; ningún grupo de similitud cruza la división; **ningún par entrenamiento–prueba tiene Tanimoto ≥ 0,70**; ambos conjuntos tienen solubles e insolubles; los 220 pigmentos están repartidos. (2) Tabula el equilibrio entre ambos conjuntos: tamaño y solubles por familia, pigmentos con logS dudoso y media de logS y de los descriptores con una prueba de Kolmogorov–Smirnov de dos muestras (solo descriptiva: con n≈66 una diferencia no significativa no demuestra que no la haya). (3) Guarda `Pigmentos_train.csv`, `Pigmentos_test.csv` y la similitud máxima de cada pigmento de prueba con el entrenamiento.
# 
# **Qué esperar.** Un mensaje «OK» con la similitud máxima prueba→entrenamiento (siempre menor que 0,70) y cuántos pigmentos de prueba tienen un vecino entre 0,60 y 0,70 (la similitud residual que hay que declarar). Dos tablas de equilibrio: **lee la columna «diferencia relativa»**; las que más se alejan de cero son las limitaciones que hay que mencionar.

# In[ ]:


from scipy.stats import ks_2samp

assert not (set(DIV.loc[es_tr, "ID"]) & set(DIV.loc[es_te, "ID"])), "¡Un pigmento está en entrenamiento y en prueba!"
assert not (set(COMP[es_tr]) & set(COMP[es_te])), "¡Un grupo de similitud está repartido entre entrenamiento y prueba!"
SIM_MAX_TE = SIM[np.ix_(np.where(es_te)[0], np.where(es_tr)[0])].max(axis=1)
assert SIM_MAX_TE.max() < UMBRAL_SIM, "¡Hay pares entrenamiento-prueba con Tanimoto >= umbral!"
assert DIV.loc[es_te, "soluble"].nunique() == 2 and DIV.loc[es_tr, "soluble"].nunique() == 2, "Falta una clase en algún conjunto"
assert len(DIV) == 220 and DIV["ID"].is_unique and int(es_tr.sum()) + int(es_te.sum()) == 220
for fam in ("Flavonoides", "Quinonas"):
    sub = DIV[DIV.Familia == fam]
    assert sub.loc[sub.conjunto == "test", "soluble"].nunique() == 2 and sub.loc[sub.conjunto == "train", "soluble"].nunique() == 2, f"{fam}: falta una clase en algún conjunto"
print(f"OK: ningún grupo cruza la división; similitud máxima prueba→entrenamiento = {SIM_MAX_TE.max():.3f} (< {UMBRAL_SIM}).")
cerca = int((SIM_MAX_TE >= 0.60).sum())
print(f"Pigmentos de prueba con un vecino en entrenamiento entre 0.60 y {UMBRAL_SIM}: {cerca} de {len(SIM_MAX_TE)} | similitud máxima media = {SIM_MAX_TE.mean():.3f}")

# ---------- tabla de equilibrio: recuentos ----------
dd = df_all.copy(); dd["conjunto"] = np.where(es_te, "prueba", "entrenamiento")
filas = []
for fam in FAMS:
    for cl, nom in ((1, "solubles"), (0, "insolubles")):
        m = (dd.Familia == fam) & (dd.soluble == cl); tot = int(m.sum()); te_ = int((m & es_te).sum())
        filas.append({"categoría": f"{fam} {nom}", "total": tot, "en prueba": te_, "esperado (30 %)": round(FRAC_TEST * tot, 1), "diferencia relativa": round((te_ - FRAC_TEST * tot) / max(FRAC_TEST * tot, 1), 2)})
for nom, m in (("logS dudoso", dd.logS_dudoso.astype(bool)), ("clasificación dudosa", dd.clasificacion_dudosa.astype(bool)), ("solubles (todas las familias)", dd.soluble == 1)):
    tot = int(m.sum()); te_ = int((m & es_te).sum())
    filas.append({"categoría": nom, "total": tot, "en prueba": te_, "esperado (30 %)": round(FRAC_TEST * tot, 1), "diferencia relativa": round((te_ - FRAC_TEST * tot) / max(FRAC_TEST * tot, 1), 2)})
TAB_EQ1 = pd.DataFrame(filas); TAB_EQ1.to_csv(TAB_DIR / "equilibrio_recuentos.csv", index=False); display(TAB_EQ1)

# ---------- tabla de equilibrio: variables continuas ----------
filas = []
for c in ["logS"] + FEATS:
    a, b = dd.loc[es_tr, c], dd.loc[es_te, c]
    filas.append({"variable": c, "media entrenamiento": round(a.mean(), 2), "media prueba": round(b.mean(), 2), "diferencia / DE": round((b.mean() - a.mean()) / dd[c].std(), 2),
                  "p (Kolmogorov–Smirnov)": round(ks_2samp(a, b).pvalue, 2)})
TAB_EQ2 = pd.DataFrame(filas); TAB_EQ2.to_csv(TAB_DIR / "equilibrio_variables.csv", index=False); display(TAB_EQ2)

# ---------- archivos ----------
DIV["max_sim_a_entrenamiento"] = np.nan
DIV.loc[es_te, "max_sim_a_entrenamiento"] = SIM_MAX_TE
COLS_ORIG = [c for c in pd.read_csv(DATA_PATH, nrows=0).columns]
EXTRA = ["grupo_sim", "soluble"]
FULL = df_all.merge(DIV[["ID", "max_sim_a_entrenamiento"]], on="ID", how="left", validate="one_to_one")
train_df = FULL.loc[es_tr, COLS_ORIG + EXTRA].reset_index(drop=True)
test_df = FULL.loc[es_te, COLS_ORIG + EXTRA + ["max_sim_a_entrenamiento"]].reset_index(drop=True)
assert len(train_df) + len(test_df) == 220 and not (set(train_df["ID"]) & set(test_df["ID"]))
train_df.to_csv(SALIDA_TRAIN, index=False); test_df.to_csv(SALIDA_TEST, index=False)
DIV.loc[es_te, ["ID", "Familia", "soluble", "max_sim_a_entrenamiento"]].to_csv(TAB_DIR / "similitud_prueba_a_entrenamiento.csv", index=False)
print(f"Escrito: {SALIDA_TRAIN} ({len(train_df)} pigmentos) y {SALIDA_TEST} ({len(test_df)} pigmentos)")

# ## 5. Composición de los conjuntos y figura
# 
# **Qué hace.** Resume el tamaño, las clases, las familias y los grupos de cada conjunto, y dibuja (izquierda) los pigmentos por familia y clase en cada conjunto, (centro) la distribución de logS en entrenamiento y prueba y (derecha) la similitud máxima de cada pigmento de prueba con el entrenamiento, con una línea en 0,70.
# 
# **Qué esperar.** Proporciones de solubles parecidas en ambos conjuntos, las tres familias representadas en la prueba (los carotenoides con pocos pigmentos), distribuciones de logS que se superponen y un histograma de similitud que **no pasa de 0,70**.

# In[ ]:


filas = []
for nom, m in (("entrenamiento", es_tr), ("prueba", es_te)):
    c = DIV.loc[m, "Familia"].value_counts().reindex(FAMS).fillna(0).astype(int)
    filas.append({"conjunto": nom, "pigmentos": int(m.sum()), "solubles": int(DIV.loc[m, "soluble"].sum()), "insolubles": int((1 - DIV.loc[m, "soluble"]).sum()),
                  "% solubles": round(100 * DIV.loc[m, "soluble"].mean(), 1), **{k: int(c[k]) for k in FAMS}, "grupos": len(set(COMP[m])),
                  "mayor grupo": int(np.bincount(COMP[m]).max())})
TAB_DIV = pd.DataFrame(filas); TAB_DIV.to_csv(TAB_DIR / "composicion_division.csv", index=False); display(TAB_DIV)
ytr, yte = DIV.loc[es_tr, "soluble"].to_numpy(), DIV.loc[es_te, "soluble"].to_numpy()
print(f"AP de un clasificador de azar (prevalencia): {yte.mean():.3f} en la prueba, {ytr.mean():.3f} en el entrenamiento")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
xs = np.arange(len(FAMS)); w = 0.2
for k, (nom, m) in enumerate((("entrenam.", es_tr), ("prueba", es_te))):
    sol = [int(((DIV.Familia == f) & m & (DIV.soluble == 1)).sum()) for f in FAMS]; ins = [int(((DIV.Familia == f) & m & (DIV.soluble == 0)).sum()) for f in FAMS]
    ax[0].bar(xs + (k - 0.5) * 2 * w - w / 2, sol, w, color=COL_CLASE["Soluble"], alpha=1.0 if k == 0 else 0.55, label=f"solubles, {nom}")
    ax[0].bar(xs + (k - 0.5) * 2 * w + w / 2, ins, w, color=COL_CLASE["Insoluble"], alpha=1.0 if k == 0 else 0.55, label=f"insolubles, {nom}")
ax[0].set_xticks(xs); ax[0].set_xticklabels(FAMS); ax[0].set(ylabel="pigmentos", title="Familia y clase en cada conjunto"); ax[0].legend(fontsize=7)
bins = np.linspace(DIV.logS.min(), DIV.logS.max(), 14)
ax[1].hist(DIV.loc[es_tr, "logS"], bins=bins, density=True, alpha=0.6, color="#0072B2", label="entrenamiento")
ax[1].hist(DIV.loc[es_te, "logS"], bins=bins, density=True, alpha=0.6, color="#D55E00", label="prueba")
ax[1].axvline(UMBRAL_LOGS, color="k", ls="--", lw=1); ax[1].set(xlabel="logS", ylabel="densidad", title="Distribución de logS"); ax[1].legend()
ax[2].hist(SIM_MAX_TE, bins=np.linspace(0, 0.75, 16), color="#6a8caf", edgecolor="white")
ax[2].axvline(UMBRAL_SIM, color="k", ls="--", lw=1); ax[2].text(UMBRAL_SIM, ax[2].get_ylim()[1] * 0.92, " umbral 0,70", ha="left", fontsize=9)
ax[2].set(xlabel="similitud de Tanimoto máxima con el entrenamiento", ylabel="pigmentos de prueba", title="Parecido de la prueba con el entrenamiento")
fig.tight_layout(); guardar(fig, "01_division_train_test")

# ## 6. ¿Cuánto cambia la división con otra semilla?
# 
# **Qué hace.** Repite la construcción con `N_SEMILLAS` semillas distintas (la primera es la de trabajo) y tabula el tamaño de la prueba, los solubles, las familias, el puntaje de desequilibrio, la similitud máxima y **cuántos pigmentos de prueba comparte cada semilla con la de trabajo**. **No se usa para elegir una semilla** (elegir la «mejor» según los resultados de los modelos sería manipular la prueba): solo muestra la variabilidad de la partición.
# 
# **Qué esperar.** Los totales casi no cambian porque el criterio los fuerza a parecerse a los esperados; lo que cambia son los pigmentos concretos de la prueba. Por eso los resultados sobre una sola prueba dependen de esa elección y deben presentarse con cautela. Tarda unos minutos.

# In[ ]:


filas = []
TEST_REF = set(DIV.loc[es_te, "ID"])
for k in range(N_SEMILLAS):
    sem = SEED + k
    d_ = generar_division(df_all, COMP, sem, FRAC_TEST); te_ = (d_["conjunto"] == "test").to_numpy(); tr_ = ~te_
    mx = SIM[np.ix_(np.where(te_)[0], np.where(tr_)[0])].max(axis=1)
    c = d_.loc[te_, "Familia"].value_counts().reindex(FAMS).fillna(0).astype(int)
    filas.append({"semilla": sem, "prueba": int(te_.sum()), "solubles": int(d_.loc[te_, "soluble"].sum()), **{k_: int(c[k_]) for k_ in FAMS},
                  "puntaje": round(d_.attrs["puntaje"], 2), "sim. máx.": round(float(mx.max()), 3), "n con vecino ≥0.60": int((mx >= 0.60).sum()),
                  "pigmentos en común con la semilla de trabajo": len(TEST_REF & set(d_.loc[te_, "ID"]))})
TAB_SEM = pd.DataFrame(filas); TAB_SEM.to_csv(TAB_DIR / "variabilidad_por_semilla.csv", index=False); display(TAB_SEM)

# ## 7. Registro y archivos generados
# 
# **Qué hace.** Guarda `entorno.txt` con las versiones y los parámetros y lista los archivos generados.
# 
# **Qué esperar.** La lista de archivos. Para el informe: `Pigmentos_train.csv` y `Pigmentos_test.csv` (la división), las tablas de equilibrio, `composicion_division.csv` y la figura `01_division_train_test.png`, junto con las limitaciones de la introducción.

# In[ ]:


with open(OUT_DIR / "entorno.txt", "w") as fh:
    fh.write(f"SEED: {SEED}\nUMBRAL_SIM: {UMBRAL_SIM}\nFRAC_TEST: {FRAC_TEST}\nUMBRAL_LOGS: {UMBRAL_LOGS}\nN_REINICIOS={N_REINICIOS} N_PASOS={N_PASOS} PESO_MW={PESO_MW}\n")
    fh.write(f"entrenamiento={int(es_tr.sum())} prueba={int(es_te.sum())} solubles_prueba={int(yte.sum())} puntaje={DIV.attrs['puntaje']:.2f}\n")
    for k, v in VERSIONES.items(): fh.write(f"{k}: {v}\n")
print("Archivos en", OUT_DIR.resolve(), "|", Path(SALIDA_TRAIN).resolve(), "|", Path(SALIDA_TEST).resolve())
for p in sorted(OUT_DIR.rglob("*")):
    if p.is_file(): print("  ", p.relative_to(OUT_DIR))
