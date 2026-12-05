#!/usr/bin/env python
# coding: utf-8

# # Notebook 2 (Parte 1) — Optimización y validación anidada de los modelos de clasificación con el conjunto de entrenamiento
# 
# ## Propósito
# Entrenar y validar cinco algoritmos de clasificación de la solubilidad de pigmentos (Elastic Net, SVC, Random Forest, XGBoost y CatBoost) **usando únicamente `Pigmentos_train.csv`**. Para cada algoritmo se optimizan los hiperparámetros, se mide cuánto generaliza el procedimiento mediante **validación anidada** y se entrega su **curva precisión–recall**. Al final queda un modelo final por algoritmo, entrenado con todo el entrenamiento y **congelado** para la Parte 2.
# 
# ## Qué NO hace este cuaderno
# - **No carga ni usa `Pigmentos_test.csv`.** El conjunto de prueba queda intacto para la Parte 2.
# - **No incluye ESOL ni ninguna referencia externa.** La comparación con ESOL y con las referencias simples se hace en la Parte 2 (notebook 3), sobre el conjunto de prueba.
# 
# ## Diseño
# 1. **Validación anidada.** Pliegues externos (`StratifiedGroupKFold`: estratificados por clase y agrupados por los grupos de similitud, para que las estructuras parecidas no se repartan entre ajuste y evaluación), repetidos `N_REPEATS` veces con mezclas distintas. Dentro de cada entrenamiento externo, pliegues internos con el mismo criterio para elegir los hiperparámetros (Optuna, 300 ensayos, maximizando el AP medio interno) y el umbral de decisión (el que maximiza el F1 sobre los puntajes fuera de pliegue internos). Cada pliegue externo se predice con un modelo que no lo vio ni para ajustarse ni para elegir hiperparámetros; así la medida no tiene el sesgo de selección de una validación cruzada simple (Varma y Simon, 2006).
# 2. **Agregación** (Forman y Scholz, 2010): AP y AUC-ROC por pliegue externo y luego promedio; precisión, recall, F1, MCC y exactitud balanceada a partir de los conteos sumados de los pliegues; media ± desviación estándar entre repeticiones.
# 3. **Referencias entrenables** (clasificador de azar y regresión logística solo con MolLogP y con los 7 descriptores): se evalúan con las mismas particiones, como piso con el que leer los modelos. No son modelos de la literatura.
# 4. **Modelo final.** Los modelos de los pliegues externos **solo sirven para medir** y se descartan. El modelo final de cada algoritmo se obtiene repitiendo el procedimiento (búsqueda de hiperparámetros, umbral y ajuste) con **todos los pigmentos de entrenamiento**, y se guarda congelado.
# 5. **Análisis por familia.** Como el entrenamiento mezcla familias con proporciones de solubles muy distintas (los carotenoides son casi todos solubles), un AP global alto puede deberse a que el modelo separa familias y no a que ordene bien los pigmentos dentro de cada una. Por eso se calcula también el AUC-ROC y el AP de los puntajes fuera de pliegue **dentro de cada familia** (sección 5, final).
# 
# ## Cómo leer la curva precisión–recall
# Es la curva de pigmentos **evaluados fuera de ajuste** (validación anidada), no una curva sobre los datos con los que se ajustó el modelo: esa saldría casi perfecta en los modelos de árboles y no diría nada sobre la generalización. La línea de referencia es el clasificador de azar, cuyo AP es la proporción de solubles.
# 
# ## Limitaciones que hay que declarar
# - **Pliegues pequeños:** cada pliegue externo tiene unos 31 pigmentos (unos 12 solubles) y cada entrenamiento interno unos 98: la elección de hiperparámetros es ruidosa. Por eso la validación externa se repite varias veces.
# - **La desviación estándar entre repeticiones** (5 valores) describe cuánto depende el resultado de cómo se cortan los datos; **no** recoge la incertidumbre por tener pocos pigmentos, que es la dominante.
# - **Las cifras describen el entrenamiento, no el conjunto de prueba**, y no deben leerse como el desempeño esperado en pigmentos nuevos: la validación anidada global mezcla familias muy distintas y su AP puede estar inflado por la separación entre familias (ver el análisis por familia).
# - **Similitud residual:** el umbral de 0,70 con que se construyeron los grupos garantiza que ningún par entre grupos distintos lo supere, pero puede haber pares con 0,60–0,69. Ese 0,70 se tomó del ejemplo de Tran-Nguyen et al. (2023), que lo presentan como ajustable; no es un valor validado para pigmentos.
# - **Composición:** con la división de este trabajo, unos dos tercios del entrenamiento son flavonoides (≈105 de 154) y los carotenoides son pocos (≈14) y casi todos solubles: el análisis por familia de estos últimos es solo descriptivo.
# - Los rangos de búsqueda de hiperparámetros son una propuesta de trabajo (no provienen de una fuente que los fije).
# 
# ## Archivo necesario (en la misma carpeta que este cuaderno)
# `Pigmentos_train.csv` (lo genera el notebook 1, de la división).
# 
# ## Qué esperar
# La etapa larga es la validación anidada (sección 5): con la configuración por defecto, 5 algoritmos + 3 referencias, 5 pliegues externos y 5 repeticiones (125 tareas de Optuna con 300 ensayos, más las referencias, que son rápidas). No se midió el tiempo con estos datos; por proporción con una corrida anterior en este equipo (250 tareas en unos 77 minutos), calcula del orden de 40 minutos. Si se interrumpe, al volver a ejecutar retoma desde los *checkpoints*. Con `PILOT = True` (sección 1) se hace una corrida diminuta solo para verificar que todo funciona; **sus números no se interpretan**.

# ## 0. Preparación del entorno
# 
# **Qué hace.** Importa las bibliotecas, limita cada biblioteca numérica a un hilo (las tareas se paralelizan por procesos) y define el estilo de las figuras.
# 
# **Qué esperar.** Un diccionario con las versiones. Si falta algún paquete, el error aparece aquí. Los resultados del cuaderno principal se obtuvieron con scikit-learn 1.7.2; con otras versiones, las regresiones logísticas pueden dar resultados algo distintos.

# In[7]:


import os, sys, time, pickle, warnings, platform, math, itertools
from pathlib import Path

# Cada modelo usa 1 hilo; se paralelizan las tareas (ver N_JOBS). Se fija ANTES de importar numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"          # también para los procesos hijos
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats

import sklearn, optuna, xgboost, catboost, joblib
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from IPython.display import display
import hashlib
from sklearn.metrics import (precision_score, recall_score, f1_score, matthews_corrcoef, balanced_accuracy_score, average_precision_score, roc_auc_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_curve)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier



VERSIONES = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
             "scikit-learn": sklearn.__version__, "optuna": optuna.__version__, "xgboost": xgboost.__version__,
             "catboost": catboost.__version__, "matplotlib": matplotlib.__version__,
             "scipy": __import__("scipy").__version__}
print(VERSIONES)

# ---- Estilo de figuras ----
COL_FAM = {"Flavonoides": "#0072B2", "Quinonas": "#D55E00", "Carotenoides": "#009E73"}   # color fijo por familia
COL_CLASE = {"Soluble": "#0072B2", "Insoluble": "#D55E00"}                                # color fijo por clase
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})

# ## 1. Configuración (única celda que conviene editar)
# 
# **Qué hace.** Define los parámetros, la ruta de entrada y la carpeta de salida (`resultados_clasificacion_parte1/`).
# 
# **Qué esperar.** El resumen de la configuración. `PILOT = True` hace una corrida diminuta solo para verificar que todo funciona; **para los resultados reales debe quedar en `False`**. `N_REPEATS` es el número de repeticiones de la validación externa (con pliegues tan pequeños, una sola repetición depende mucho del corte). Cada algoritmo usa 1 hilo y las tareas se reparten entre `N_JOBS` procesos; reduce `N_JOBS` si el equipo se satura.

# In[8]:


PILOT = False                         # True = corrida diminuta solo para verificar que todo funciona
DATA_TRAIN = "Pigmentos_train.csv"

SEED = 42
UMBRAL_LOGS = -4.0                    # logS >= UMBRAL_LOGS -> soluble (clase positiva = 1)

if PILOT:
    N_OUTER, N_REPEATS, N_INNER, N_TRIALS = 3, 1, 3, 3
else:
    N_OUTER, N_REPEATS, N_INNER, N_TRIALS = 5, 5, 5, 300

N_JOBS = max(1, os.cpu_count() or 1)  # procesos en paralelo; reduce si el equipo se satura
INNER_REPEATS = 1                     # repeticiones de la validación interna (en la anidada y en el ajuste final)

OUT_DIR = Path("resultados_clasificacion_parte1_piloto" if PILOT else "resultados_clasificacion_parte1")
TAG = f"o{N_OUTER}r{N_REPEATS}i{N_INNER}t{N_TRIALS}"
CK_DIR, FIG_DIR, TAB_DIR = (OUT_DIR / "ckpt" / TAG, OUT_DIR / "figuras", OUT_DIR / "tablas")
for _d in (CK_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

P_DESC = 7
TIEMPOS = {}

print("*** MODO PILOTO: los números NO se interpretan ***" if PILOT else "Corrida real")
print(f"validación anidada (solo entrenamiento): externa {N_OUTER} pliegues x {N_REPEATS} repeticiones | interna {N_INNER} pliegues | ensayos de Optuna: {N_TRIALS}")
print(f"procesos en paralelo: {N_JOBS} | umbral de solubilidad: logS >= {UMBRAL_LOGS} -> soluble (positiva)")
print("Resultados en:", OUT_DIR.resolve())


def guardar(fig, nombre):
    # guarda la figura en PNG (300 dpi) y la muestra
    fig.savefig(FIG_DIR / f"{nombre}.png", dpi=300, bbox_inches="tight")
    plt.show()

# ## 2. Carga de datos: solo el entrenamiento
# 
# **Qué hace.** Lee `Pigmentos_train.csv` y comprueba por código que tiene las columnas necesarias, que cada pigmento aparece una sola vez, que la clase `soluble` coincide con logS ≥ −4 y que hay solubles e insolubles. Define los descriptores (7), la clase y los grupos de similitud (`grupo_sim`) que se usarán para agrupar los pliegues.
# 
# **Qué esperar.** Un mensaje «OK», una tabla con el tamaño y la composición del entrenamiento y el AP de un clasificador de azar (la proporción de solubles). **Este cuaderno no abre el archivo de prueba.**

# In[9]:


if not Path(DATA_TRAIN).exists():
    raise FileNotFoundError(f"Falta '{DATA_TRAIN}' en {Path.cwd()} (se genera con el cuaderno de la división)")
FEATS = ["MolLogP", "MolWt", "TPSA", "NumHDonors", "NumRotatableBonds", "AromaticProportion", "FractionCSP3"]
FAMS = ["Flavonoides", "Quinonas", "Carotenoides"]

tr_df = pd.read_csv(DATA_TRAIN)
faltan = [c for c in ["ID", "Familia", "logS", "grupo_sim", "soluble"] + FEATS if c not in tr_df.columns]
assert not faltan, f"Faltan columnas: {faltan}"
assert tr_df["ID"].is_unique, "Hay pigmentos repetidos"
assert ((tr_df["logS"] >= UMBRAL_LOGS).astype(int) == tr_df["soluble"]).all(), "La clase 'soluble' no coincide con logS >= umbral"
assert tr_df["soluble"].nunique() == 2, "Falta una clase"
assert tr_df[FEATS].notna().all().all(), "Hay descriptores sin valor"
print(f"OK: {len(tr_df)} pigmentos de entrenamiento, sin repetidos, clases consistentes con logS >= {UMBRAL_LOGS}.")

Xtr = tr_df[FEATS].to_numpy(float); ytr = tr_df["soluble"].to_numpy(int); gtr = tr_df["grupo_sim"].to_numpy()
ftr = tr_df["Familia"].to_numpy(); idtr = tr_df["ID"].to_numpy()
PREV_TR = float(ytr.mean())

c = pd.Series(ftr).value_counts().reindex(FAMS).fillna(0).astype(int)
TAB_DIV = pd.DataFrame([{"conjunto": "entrenamiento", "pigmentos": len(ytr), "solubles": int(ytr.sum()), "insolubles": int((1 - ytr).sum()),
                         "% solubles": round(100 * PREV_TR, 1), **{k: int(c[k]) for k in FAMS}, "grupos": len(set(gtr)), "mayor grupo": int(pd.Series(gtr).value_counts().max())}])
TAB_DIV.to_csv(TAB_DIR / "composicion_entrenamiento.csv", index=False); display(TAB_DIV)
print(f"AP de un clasificador de azar (prevalencia de solubles): {PREV_TR:.3f}")

# ## 3. Algoritmos y espacios de búsqueda de hiperparámetros
# 
# **Qué hace.** Declara, en una sola tabla (`SPACES`), el espacio de búsqueda de **cada hiperparámetro** de los cinco algoritmos. De esa misma tabla se generan (i) las sugerencias de Optuna y (ii) la tabla que verás impresa, de modo que lo documentado es exactamente lo que se ejecuta. Los hiperparámetros condicionales (por ejemplo, `gamma` solo existe para los núcleos `rbf` y `poly`; `max_samples` solo si `bootstrap=True`) se muestrean únicamente cuando aplican. `construir()` crea el modelo; la regresión logística con penalización elástica y el SVC llevan un `StandardScaler` dentro de un `Pipeline`, de modo que el escalado se ajusta **solo con los datos de entrenamiento de cada pliegue** (sin fuga de información); los modelos de árboles no se escalan.
# 
# **El «Elastic Net» de clasificación** es una regresión logística con penalización mezcla L1/L2 (`C` = inversa de la fuerza de regularización, `l1_ratio` = mezcla L1/L2): es el análogo directo del Elastic Net de la regresión.
# 
# **Qué esperar.** Una tabla con 5 algoritmos y sus hiperparámetros, tipo, rango, escala (log/lineal) y condición. Estos rangos son una propuesta de trabajo basada en prácticas habituales (no provienen de una fuente que los fije); deben declararse como tal en los métodos de la tesis.

# In[10]:


def _f(n, lo, hi, log=False, cond=None): return dict(n=n, tipo="float", lo=lo, hi=hi, log=log, cond=cond)
def _i(n, lo, hi, cond=None): return dict(n=n, tipo="int", lo=lo, hi=hi, log=False, cond=cond)
def _c(n, op, cond=None): return dict(n=n, tipo="cat", op=op, log=False, cond=cond)

SPACES = {
    "ElasticNet": [_f("C", 1e-3, 100, True), _f("l1_ratio", 0.0, 1.0)],
    "SVC": [_c("kernel", ["rbf", "linear", "poly"]), _f("C", 0.1, 1000, True),
            _f("gamma", 1e-4, 1.0, True, ("kernel", ["rbf", "poly"])),
            _i("degree", 2, 3, ("kernel", ["poly"])), _f("coef0", 0.0, 1.0, False, ("kernel", ["poly"]))],
    "RandomForest": [_i("n_estimators", 100, 1000), _i("max_depth", 3, 15), _i("min_samples_leaf", 1, 10),
                     _i("min_samples_split", 2, 10), _f("max_features", 0.3, 1.0), _c("bootstrap", [True, False]),
                     _f("max_samples", 0.5, 1.0, False, ("bootstrap", [True]))],
    "XGBoost": [_i("n_estimators", 100, 600), _f("learning_rate", 0.01, 0.3, True), _i("max_depth", 2, 6),
                _i("min_child_weight", 1, 10), _f("subsample", 0.6, 1.0), _f("colsample_bytree", 0.6, 1.0),
                _f("reg_lambda", 0.01, 10, True), _f("gamma", 0.0, 5.0), _f("reg_alpha", 1e-3, 10, True)],
    "CatBoost": [_i("iterations", 200, 800), _f("learning_rate", 0.01, 0.3, True), _i("depth", 3, 8),
                 _f("l2_leaf_reg", 1, 10, True), _f("random_strength", 0.1, 10, True), _i("border_count", 32, 255)],
}
MODELOS = list(SPACES)
ETIQ = {"Azar": "Azar (prior, ref.)", "LR_logP": "Reg. logística MolLogP (ref.)", "LR": "Reg. logística 7 desc. (ref.)",
        "ElasticNet": "Elastic Net", "SVC": "SVC", "RandomForest": "Random Forest", "XGBoost": "XGBoost", "CatBoost": "CatBoost"}
BASES = ["Azar", "LR_logP", "LR"]
TODOS = BASES + MODELOS
COL_MOD = dict(zip(TODOS, ["#999999", "#bbbbbb", "#666666", "#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#0072B2"]))
COL_MOD.update({"ESOL": "#8c564b"})
ETIQ.update({"ESOL": "ESOL (ecuación original, ref.)"})
SK_GE_18 = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)


def sugerir(nombre, trial):
    p = {}
    for e in SPACES[nombre]:
        if e["cond"] and p.get(e["cond"][0]) not in e["cond"][1]:
            continue
        if e["tipo"] == "float": p[e["n"]] = trial.suggest_float(e["n"], e["lo"], e["hi"], log=e["log"])
        elif e["tipo"] == "int": p[e["n"]] = trial.suggest_int(e["n"], e["lo"], e["hi"])
        else: p[e["n"]] = trial.suggest_categorical(e["n"], e["op"])
    return p


def _logistica_elastica(C, l1_ratio):
    # scikit-learn >= 1.8 deduce la penalización elástica de l1_ratio (el argumento 'penalty' quedó obsoleto)
    kw = dict(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=100000)
    if not SK_GE_18: kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def construir(nombre, p, prob=False, sem=None):
    '''prob=True solo afecta al SVC: activa las probabilidades de Platt (para Brier y log-loss).
    sem: semilla de los algoritmos estocásticos (SVC, RF, XGBoost, CatBoost); por defecto SEED. En la validación externa cada tarea usa una distinta.'''
    sem = SEED if sem is None else int(sem)
    if nombre == "ElasticNet":
        return Pipeline([("esc", StandardScaler()), ("lr", _logistica_elastica(p["C"], p["l1_ratio"]))])
    if nombre == "SVC":
        return Pipeline([("esc", StandardScaler()), ("svc", SVC(kernel=p["kernel"], C=p["C"], gamma=p.get("gamma", "scale"),
                         degree=p.get("degree", 3), coef0=p.get("coef0", 0.0), probability=prob, random_state=sem,
                         max_iter=1_000_000, cache_size=500))])
    if nombre == "RandomForest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                      min_samples_split=p["min_samples_split"], max_features=p["max_features"], bootstrap=p["bootstrap"],
                                      max_samples=p.get("max_samples"), n_jobs=1, random_state=sem)
    if nombre == "XGBoost":
        return XGBClassifier(**p, n_jobs=1, random_state=sem, tree_method="hist", verbosity=0, objective="binary:logistic", eval_metric="logloss")
    if nombre == "CatBoost":
        return CatBoostClassifier(**p, thread_count=1, random_seed=sem, verbose=0, allow_writing_files=False, loss_function="Logloss")
    if nombre == "Azar":
        return DummyClassifier(strategy="prior")
    if nombre == "LR":      # regresión logística prácticamente sin penalizar (C muy grande) sobre descriptores estandarizados
        return Pipeline([("esc", StandardScaler()), ("lr", LogisticRegression(C=1e6, max_iter=10000))])
    if nombre == "LR_logP":
        return Pipeline([("esc", StandardScaler()), ("lr", LogisticRegression(C=1e6, max_iter=10000))])
    raise ValueError(nombre)


def puntaje(nombre, m, Xq):
    '''Puntaje de ordenamiento: decision_function para el SVC; probabilidad de la clase positiva para el resto.'''
    if nombre == "SVC": return m.decision_function(Xq)
    return m.predict_proba(Xq)[:, 1]


def probabilidad(nombre, m, Xq):
    return m.predict_proba(Xq)[:, 1]


filas = []
for m, lst in SPACES.items():
    for e in lst:
        rango = str(e["op"]) if e["tipo"] == "cat" else f"{e['lo']} – {e['hi']}"
        filas.append((ETIQ[m], e["n"], e["tipo"], rango, "log" if e["log"] else "lineal" if e["tipo"] != "cat" else "—",
                      f"solo si {e['cond'][0]} ∈ {e['cond'][1]}" if e["cond"] else "siempre"))
TABLA_ESPACIOS = pd.DataFrame(filas, columns=["Algoritmo", "Hiperparámetro", "Tipo", "Rango", "Escala", "Condición"])
TABLA_ESPACIOS.to_csv(TAB_DIR / "espacios_busqueda.csv", index=False)
with pd.option_context("display.max_rows", None):
    display(TABLA_ESPACIOS)

# ## 4. Motor de entrenamiento (funciones)
# 
# **Qué hace.** Define las piezas del entrenamiento, que **solo ven los datos de entrenamiento**:
# 
# - `pliegues_internos()`: validación cruzada interna estratificada por clase y **agrupada por los grupos de similitud**, de modo que, dentro del entrenamiento, los pigmentos parecidos tampoco queden repartidos entre el ajuste y la validación (si no, la elección de hiperparámetros premiaría la memorización). Se calcula una sola vez y se repite `INNER_REPEATS` veces con mezclas distintas.
# - `buscar()`: **Optuna (TPE con semilla)**. Cada ensayo propone hiperparámetros, los evalúa en todos los pliegues internos y devuelve el **AP medio**; Optuna lo maximiza durante `N_TRIALS` ensayos.
# - `puntajes_fuera_de_pliegue()`: para unos hiperparámetros dados, puntajes de validación cruzada de cada pigmento del entrenamiento (promediados entre repeticiones) y AP por pliegue.
# - `elegir_umbral()`: umbral que maximiza el F1 sobre esos puntajes fuera de pliegue (en empate, el más bajo). Se obtiene **solo con el entrenamiento**.
# - `entrenar_modelo()`: busca hiperparámetros, elige el umbral y reajusta el modelo con todo el entrenamiento. Guarda un *checkpoint*.
# 
# **Qué esperar.** No imprime nada: solo define funciones.

# In[11]:


def pliegues_internos(y, g, n_splits, n_rep, seed):
    out = []
    for r in range(n_rep):
        sk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        out.append([(a, b) for a, b in sk.split(np.zeros((len(y), 1)), y, g)])
    return out


def verificar_pliegues(inner, y, g):
    for folds in inner:
        cuenta = np.zeros(len(y), int)
        for a, b in folds:
            assert not (set(g[a]) & set(g[b])), "¡Un grupo está repartido entre ajuste y validación internos!"
            assert len(set(y[a])) == 2 and len(set(y[b])) == 2, "Un pliegue interno no contiene ambas clases"
            cuenta[b] += 1
        assert (cuenta == 1).all(), "Cada pigmento debe validarse exactamente una vez por repetición"
    print("OK: validación interna sin fuga de grupos, ambas clases en todos los pliegues y cada pigmento validado una vez por repetición.")


def conteos(yt, s, thr):
    pred = np.asarray(s) >= thr; yt = np.asarray(yt).astype(bool)
    return dict(tp=int((pred & yt).sum()), fp=int((pred & ~yt).sum()), fn=int((~pred & yt).sum()), tn=int((~pred & ~yt).sum()))


def desde_conteos(tp, fp, fn, tn):
    pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    esp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return dict(precision=pre, recall=rec, f1=f1, mcc=mcc, bal_acc=(rec + esp) / 2)


def columnas(nombre):
    return [FEATS.index("MolLogP")] if nombre == "LR_logP" else list(range(len(FEATS)))


def puntajes_fuera_de_pliegue(nombre, p, Xc, y, inner, sem):
    S = np.zeros((len(inner), len(y))); aps = []
    for r, folds in enumerate(inner):
        for a, b in folds:
            m = construir(nombre, p, sem=sem); m.fit(Xc[a], y[a]); s = puntaje(nombre, m, Xc[b])
            S[r, b] = s; aps.append(average_precision_score(y[b], s))
    return S.mean(axis=0), np.array(aps)


def elegir_umbral(y, s):
    pre, rec, thr = precision_recall_curve(y, s)
    f1 = np.where((pre[:-1] + rec[:-1]) > 0, 2 * pre[:-1] * rec[:-1] / np.maximum(pre[:-1] + rec[:-1], 1e-12), 0.0)
    return float(thr[int(np.argmax(f1))])


def buscar(nombre, Xc, y, inner, n_trials, seed):
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    fallos = [0]

    def objetivo(trial):
        p = sugerir(nombre, trial); aps = []
        for folds in inner:
            for a, b in folds:
                try:
                    m = construir(nombre, p, sem=seed); m.fit(Xc[a], y[a]); s = puntaje(nombre, m, Xc[b])
                    if not np.all(np.isfinite(s)): raise ValueError("puntaje no finito")
                    aps.append(average_precision_score(y[b], s))
                except Exception:
                    fallos[0] += 1
                    return -1.0
        v = float(np.nanmean(aps)) if len(aps) else float("nan")
        return v if np.isfinite(v) else -1.0

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    try:
        imp = dict(optuna.importance.get_param_importances(study))
    except Exception:
        imp = None
    return dict(best=study.best_params, best_value=float(study.best_value), fallos=fallos[0],
                valores=[t.value for t in study.trials], imp=imp)


def _guardar_pkl(obj, ruta):
    tmp = str(ruta) + ".tmp"
    with open(tmp, "wb") as fh: pickle.dump(obj, fh)
    os.replace(tmp, ruta)


def entrenar_modelo(nombre, Xtr_, ytr_, inner, n_trials, seed, ck_dir):
    '''Un algoritmo: búsqueda de hiperparámetros -> umbral -> ajuste final. Solo usa datos de entrenamiento.'''
    ruta = Path(ck_dir) / f"{nombre}.pkl"
    if ruta.exists():
        with open(ruta, "rb") as fh: return pickle.load(fh)
    t0 = time.time()
    if nombre in BASES:
        p, info = None, dict(best=None, best_value=np.nan, fallos=0, valores=[], imp=None)
    else:
        info = buscar(nombre, Xtr_, ytr_, inner, n_trials, seed); p = info["best"]
    cols = columnas(nombre); Xc = Xtr_[:, cols]
    s_oof, aps_cv = puntajes_fuera_de_pliegue(nombre, p, Xc, ytr_, inner, seed)
    thr = elegir_umbral(ytr_, s_oof)
    modelo = construir(nombre, p, sem=seed); modelo.fit(Xc, ytr_)
    res = dict(nombre=nombre, params=p, info=info, thr=thr, s_oof=s_oof, ap_cv=float(aps_cv.mean()), ap_cv_sd=float(aps_cv.std(ddof=1)),
               modelo=modelo, cols=cols, seg=time.time() - t0)
    _guardar_pkl(res, ruta)
    return res

# ## 5. Validación anidada con `Pigmentos_train.csv`
# 
# **Qué hace.**
# 1. **Particiones.** Para cada repetición, parte el entrenamiento en `N_OUTER` pliegues externos (`StratifiedGroupKFold`: estratificados por clase y agrupados por `grupo_sim`) y, dentro de cada entrenamiento externo, `N_INNER` pliegues internos con el mismo criterio. Comprueba por código que ningún grupo cruza ajuste y validación (externa ni interna), que todos los pliegues tienen ambas clases y que cada pigmento se evalúa exactamente una vez por repetición.
# 2. **Tareas.** Para cada algoritmo, repetición y pliegue externo: búsqueda de hiperparámetros con Optuna sobre el entrenamiento externo (pliegues internos) → umbral que maximiza el F1 con los puntajes fuera de pliegue internos → ajuste con todo el entrenamiento externo → predicción del pliegue externo, que el optimizador nunca vio. Las tres referencias entrenables (azar, regresión logística solo con MolLogP y con los 7 descriptores) se evalúan con las mismas particiones. Cada tarea guarda un *checkpoint*.
# 3. **Agregación** (Forman y Scholz, 2010): AP y AUC por pliegue externo y luego promedio; precisión, recall, F1, MCC y exactitud balanceada a partir de los conteos sumados de los pliegues; media ± desviación estándar entre repeticiones.
# 
# **Qué esperar.** **Es la etapa más larga.** Barra de progreso; si se interrumpe, al volver a ejecutar retoma desde los *checkpoints*. Al terminar, un mensaje con el número de ensayos de Optuna que fallaron (debería ser cero o muy pocos) y la tabla de métricas de la validación anidada. **Estas cifras describen el entrenamiento, no la prueba; no son comparables con las de la Parte 2.**

# In[12]:


def _ok(y_, idx_pairs):
    return all(len(set(y_[i])) == 2 and len(set(y_[j])) == 2 for i, j in idx_pairs)


def _dividir(y_, g_, n, sem0):
    # StratifiedGroupKFold puede dejar un pliegue con una sola clase (depende de la versión de scikit-learn):
    # se reintenta con semillas consecutivas, de forma determinista, hasta que todos los pliegues tengan ambas clases.
    for k in range(200):
        sk = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=sem0 + 100000 * k)
        pares = [(a, b) for a, b in sk.split(np.zeros((len(y_), 1)), y_, g_)]
        if _ok(y_, pares): return pares
    raise RuntimeError("No se logró una partición con ambas clases en todos los pliegues")


def crear_particiones(y, g, n_outer, n_rep, n_inner, seed):
    OUT, INN = {}, {}
    for r in range(n_rep):
        OUT[r] = _dividir(y, g, n_outer, seed + r)
        for f, (a, b) in enumerate(OUT[r]):
            INN[(r, f)] = [(i, j) for i, j in _dividir(y[a], g[a], n_inner, seed + 100 * (r + 1) + f)]
    return OUT, INN


def verificar_anidada(OUT, INN, y, g):
    for r, folds in OUT.items():
        cuenta = np.zeros(len(y), int)
        for f, (a, b) in enumerate(folds):
            assert not (set(g[a]) & set(g[b])), "¡Un grupo está repartido entre ajuste y evaluación externos!"
            assert len(set(y[a])) == 2 and len(set(y[b])) == 2, "Un pliegue externo no contiene ambas clases"
            cuenta[b] += 1
            for i, j in INN[(r, f)]:
                assert not (set(g[a][i]) & set(g[a][j])), "¡Fuga de grupo en la validación interna!"
                assert len(set(y[a][i])) == 2 and len(set(y[a][j])) == 2, "Un pliegue interno no contiene ambas clases"
        assert (cuenta == 1).all(), "Cada pigmento debe evaluarse exactamente una vez por repetición"
    print("OK: sin fuga de grupos (externa e interna), ambas clases en todos los pliegues y cada pigmento se evalúa una vez por repetición.")


def tarea_externa(nombre, r, f, OUT, INN, Xtr_, ytr_, n_trials, seed, ck_dir):
    ruta = Path(ck_dir) / f"{nombre}_r{r}_f{f}.pkl"
    if ruta.exists():
        with open(ruta, "rb") as fh: return pickle.load(fh)
    a, b = OUT[r][f]; inner = [INN[(r, f)]]              # una repetición interna
    cols = columnas(nombre); Xc = Xtr_[:, cols]
    sem = seed + 7919 * (r + 1) + 101 * f                 # semilla distinta por tarea
    if nombre in BASES:
        p, fallos = None, 0
    else:
        info = buscar(nombre, Xc[a], ytr_[a], inner, n_trials, sem); p, fallos = info["best"], info["fallos"]
    s_oof, _ = puntajes_fuera_de_pliegue(nombre, p, Xc[a], ytr_[a], inner, sem)
    thr = elegir_umbral(ytr_[a], s_oof)
    m = construir(nombre, p, sem=sem); m.fit(Xc[a], ytr_[a])
    s = puntaje(nombre, m, Xc[b])
    res = dict(nombre=nombre, r=r, f=f, b=b, score=s, thr=thr, params=p, fallos=fallos)
    tmp = str(ruta) + ".tmp"
    with open(tmp, "wb") as fh: pickle.dump(res, fh)
    os.replace(tmp, ruta)
    return res


def ejecutar(tareas, n_jobs):
    gen_ = (delayed(tarea_externa)(*t) for t in tareas)
    try:
        sal = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(gen_)
        return list(tqdm(sal, total=len(tareas), desc="tareas"))
    except TypeError:                                    # versiones antiguas de joblib sin return_as
        return Parallel(n_jobs=n_jobs)(delayed(tarea_externa)(*t) for t in tareas)


t0 = time.time()
_hash_tr = hashlib.sha256((pd.DataFrame(Xtr).to_csv(index=False) + str(ytr.tolist()) + str(gtr.tolist()) + str(SEED)).encode()).hexdigest()[:10]
CK_ACTUAL = CK_DIR / _hash_tr; CK_ACTUAL.mkdir(parents=True, exist_ok=True)     # los checkpoints dependen de los datos de entrenamiento

OUTER, INNER_ANID = crear_particiones(ytr, gtr, N_OUTER, N_REPEATS, N_INNER, SEED)
verificar_anidada(OUTER, INNER_ANID, ytr, gtr)

TRAIN_ORDEN = BASES + MODELOS
_prio = {"CatBoost": 0, "RandomForest": 1, "XGBoost": 2, "SVC": 3, "ElasticNet": 4}
tareas = [(nom, r, f, OUTER, INNER_ANID, Xtr, ytr, N_TRIALS, SEED, CK_ACTUAL)
          for nom in sorted(TRAIN_ORDEN, key=lambda n: _prio.get(n, 9)) for r in range(N_REPEATS) for f in range(N_OUTER)]
print(f"{len(tareas)} tareas en {N_JOBS} procesos (las ya guardadas se reutilizan)...")
RES = {(t["nombre"], t["r"], t["f"]): t for t in ejecutar(tareas, N_JOBS)}
TIEMPOS["validación anidada"] = time.time() - t0
print(f"Tiempo de la validación anidada: {TIEMPOS['validación anidada'] / 60:.1f} min | ensayos de Optuna fallidos: {sum(t['fallos'] for t in RES.values())}")

filas_o, NEST_OOF = [], {}
for nom in TRAIN_ORDEN:
    S = np.full((N_REPEATS, len(ytr)), np.nan)
    for r in range(N_REPEATS):
        aps, aus, cnt = [], [], dict(tp=0, fp=0, fn=0, tn=0)
        for f, (a, b) in enumerate(OUTER[r]):
            t = RES[(nom, r, f)]; S[r, b] = t["score"]
            aps.append(average_precision_score(ytr[b], t["score"])); aus.append(roc_auc_score(ytr[b], t["score"]))
            c = conteos(ytr[b], t["score"], t["thr"])
            for k in cnt: cnt[k] += c[k]
        filas_o.append(dict(modelo=nom, rep=r, ap=np.mean(aps), auc=np.mean(aus), **cnt, **desde_conteos(**cnt)))
    NEST_OOF[nom] = S
PO_ANID = pd.DataFrame(filas_o); PO_ANID.to_csv(TAB_DIR / "validacion_anidada_por_repeticion.csv", index=False)

COLS = [("ap", "AP"), ("auc", "AUC-ROC"), ("precision", "Precisión"), ("recall", "Recall"), ("f1", "F1"), ("mcc", "MCC"), ("bal_acc", "Exactitud balanceada")]
filas = []
for nom in ["CatBoost", "RandomForest", "XGBoost", "SVC", "ElasticNet", "LR", "LR_logP", "Azar"]:
    d_ = PO_ANID[PO_ANID.modelo == nom]
    fila = {"Modelo": ETIQ[nom]}
    for k, lab in COLS: fila[lab] = f"{d_[k].mean():.3f} ± {d_[k].std(ddof=1) if len(d_) > 1 else 0:.3f}"
    filas.append(fila)
TAB_ANID = pd.DataFrame(filas); TAB_ANID.to_csv(TAB_DIR / "validacion_anidada_entrenamiento.csv", index=False)
display(TAB_ANID.set_index("Modelo"))
print(f"Media ± desviación estándar entre {N_REPEATS} repetición(es) de la validación externa. AP de azar = {PREV_TR:.3f}. "
      "Estas cifras describen el ENTRENAMIENTO; no se comparan con las del test.")

# ### Curva precisión–recall de la validación anidada
# 
# **Qué hace.** Dos figuras con los puntajes fuera de pliegue de cada pigmento. **(a)** Una curva por algoritmo y por referencia (el puntaje de cada pigmento promediado entre las repeticiones), con el AP de la tabla anterior (media de los pliegues externos) en la leyenda y el azar como línea horizontal. **(b)** Para cada algoritmo, una curva fina por repetición y una gruesa con el promedio, para ver cuánto cambia con el corte, junto con la regresión logística con los 7 descriptores como referencia. También guarda los puntos de las curvas en `tablas/curvas_PR_validacion_anidada.csv` y los puntajes fuera de pliegue en `puntajes_validacion_anidada.npz` (los necesita la Parte 2).
# 
# **Qué esperar.** Curvas en escalones (cada escalón es un pigmento) que parten arriba a la izquierda y bajan hacia la línea del azar cuando el recall llega a 1. **Aviso de lectura:** la curva junta los puntajes de pliegues distintos, lo que supone que son comparables entre sí; por eso el número que se reporta es el AP promediado por pliegue (Forman y Scholz, 2010) y la curva es solo una visualización. Con unos 62 solubles, los escalones serán finos pero la curva sigue siendo ruidosa.

# In[13]:


# puntajes fuera de pliegue de cada pigmento y repetición: los usa la Parte 2 para la curva de validación anidada
np.savez_compressed(OUT_DIR / "puntajes_validacion_anidada.npz", ids=idtr, y=ytr, **{n: NEST_OOF[n] for n in NEST_OOF})
ORDEN_P1 = ["CatBoost", "RandomForest", "XGBoost", "SVC", "ElasticNet", "LR", "LR_logP"]
filas_c = []
fig, ax = plt.subplots(figsize=(7.4, 5.6))
estilo = {"LR": ("--", 1.3), "LR_logP": ("--", 1.3)}
for nom in ORDEN_P1:
    s_med = NEST_OOF[nom].mean(axis=0); pre, rec, _ = precision_recall_curve(ytr, s_med)
    ap_m = PO_ANID[PO_ANID.modelo == nom]["ap"]; ls, lw = estilo.get(nom, ("-", 1.8))
    ax.step(rec, pre, where="post", color=COL_MOD[nom], ls=ls, lw=lw, label=f"{ETIQ[nom]} (AP {ap_m.mean():.2f})")
    filas_c += [{"modelo": ETIQ[nom], "repeticion": "media", "recall": a, "precision": b} for a, b in zip(rec, pre)]
ax.axhline(PREV_TR, color="gray", ls=":", lw=1.2, label=f"Azar ({PREV_TR:.2f})")
ax.set(xlabel="Recall", ylabel="Precisión", xlim=(0, 1), ylim=(0, 1.02),
       title=f"Validación anidada del entrenamiento (n={len(ytr)}, {int(ytr.sum())} solubles)")
ax.legend(fontsize=7.5, loc="lower left"); fig.tight_layout(); guardar(fig, "03_curvas_PR_validacion_anidada")

fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True, sharey=True); axs = axs.ravel()
pre_lr, rec_lr, _ = precision_recall_curve(ytr, NEST_OOF["LR"].mean(axis=0))
for a, nom in zip(axs, MODELOS):
    for r in range(N_REPEATS):
        pre, rec, _ = precision_recall_curve(ytr, NEST_OOF[nom][r])
        a.step(rec, pre, where="post", color=COL_MOD[nom], lw=0.9, alpha=0.5, label="una repetición" if r == 0 else None)
        filas_c += [{"modelo": ETIQ[nom], "repeticion": r + 1, "recall": x, "precision": y} for x, y in zip(rec, pre)]
    pre, rec, _ = precision_recall_curve(ytr, NEST_OOF[nom].mean(axis=0))
    a.step(rec, pre, where="post", color=COL_MOD[nom], lw=2.2, label=f"promedio (AP {PO_ANID[PO_ANID.modelo == nom]['ap'].mean():.2f})")
    a.step(rec_lr, pre_lr, where="post", color="#666666", ls="--", lw=1.2, label="Reg. logística 7 desc. (ref.)")
    a.axhline(PREV_TR, color="gray", ls=":", lw=1)
    a.set(title=ETIQ[nom], xlim=(0, 1), ylim=(0, 1.02)); a.legend(fontsize=7.5, loc="lower left")
axs[-1].axis("off")
for a in axs[3:5]: a.set_xlabel("Recall")
for a in (axs[0], axs[3]): a.set_ylabel("Precisión")
fig.suptitle("Validación anidada del entrenamiento: variación entre repeticiones (la línea gris punteada es el azar)", y=1.0)
fig.tight_layout(); guardar(fig, "04_curvas_PR_por_algoritmo")
pd.DataFrame(filas_c).to_csv(TAB_DIR / "curvas_PR_validacion_anidada.csv", index=False)

# ### Análisis por familia de la validación anidada
# 
# **Qué hace.** Para cada familia (flavonoides, quinonas, carotenoides) calcula el **AUC-ROC** y el **AP** de los puntajes fuera de pliegue, usando solo los pigmentos de esa familia, para cada repetición, y reporta la media ± desviación estándar entre repeticiones junto con la proporción de solubles de la familia (el AP del azar dentro de ella). Dibuja el AUC por familia y algoritmo y guarda `tablas/analisis_por_familia_validacion_anidada.csv`.
# 
# **Qué esperar.** Un AUC de 0,5 equivale al azar. **Cómo leerlo:** si el AUC dentro de una familia es mucho menor que el global, el desempeño global se debe en parte a que el modelo distingue unas familias de otras (por ejemplo, los carotenoides son casi todos solubles) y no a que ordene bien los pigmentos de una misma familia. Las familias pequeñas (carotenoides) tienen muy pocos insolubles: sus cifras son descriptivas y muy inestables. Los puntajes de pliegues distintos se juntan dentro de cada repetición (misma salvedad que en la curva precisión–recall).

# In[14]:


filas = []
for fam in FAMS:
    m = (ftr == fam)
    if m.sum() == 0: continue
    for nom in ORDEN_P1:
        aucs, aps = [], []
        for r in range(N_REPEATS):
            if len(set(ytr[m])) < 2: continue
            aucs.append(roc_auc_score(ytr[m], NEST_OOF[nom][r][m])); aps.append(average_precision_score(ytr[m], NEST_OOF[nom][r][m]))
        filas.append({"Familia": fam, "pigmentos": int(m.sum()), "solubles": int(ytr[m].sum()), "AP azar (prevalencia)": round(float(ytr[m].mean()), 3), "Modelo": ETIQ[nom],
                      "AUC-ROC": (f"{np.mean(aucs):.3f} ± {np.std(aucs, ddof=1) if len(aucs) > 1 else 0:.3f}" if aucs else "—"),
                      "AP": (f"{np.mean(aps):.3f} ± {np.std(aps, ddof=1) if len(aps) > 1 else 0:.3f}" if aps else "—"),
                      "_auc": float(np.mean(aucs)) if aucs else np.nan})
TAB_FAM = pd.DataFrame(filas)
TAB_FAM.drop(columns="_auc").to_csv(TAB_DIR / "analisis_por_familia_validacion_anidada.csv", index=False)
with pd.option_context("display.max_rows", None): display(TAB_FAM.drop(columns="_auc"))

fig, ax = plt.subplots(figsize=(9.5, 4.2)); w = 0.8 / len(ORDEN_P1)
for k, nom in enumerate(ORDEN_P1):
    v = [TAB_FAM[(TAB_FAM.Familia == f) & (TAB_FAM.Modelo == ETIQ[nom])]["_auc"].values for f in FAMS]
    v = [x[0] if len(x) else np.nan for x in v]
    ax.bar(np.arange(len(FAMS)) + (k - len(ORDEN_P1) / 2 + 0.5) * w, v, w, color=COL_MOD[nom], label=ETIQ[nom])
ax.axhline(0.5, color="gray", ls=":", lw=1.2); ax.set_xticks(range(len(FAMS)))
ax.set_xticklabels([f"{f}\n(n={int((ftr == f).sum())}, {int(ytr[ftr == f].sum())} sol.)" for f in FAMS])
ax.set(ylabel="AUC-ROC (puntajes fuera de pliegue)", ylim=(0, 1.05), title="Validación anidada dentro de cada familia (línea punteada = azar)")
ax.legend(fontsize=7, ncol=2, loc="upper right"); fig.tight_layout(); guardar(fig, "05_AUC_por_familia_validacion_anidada")

# ### Estabilidad de la elección de hiperparámetros entre pliegues
# 
# **Qué hace.** En cada tarea de la validación anidada, Optuna eligió unos hiperparámetros distintos. Esta tabla muestra, para cada algoritmo, cuántas tareas hubo, cuántas veces cada algoritmo eligió cada valor categórico (por ejemplo, el núcleo del SVC) y la mediana y el rango de los valores numéricos elegidos.
# 
# **Qué esperar.** Rangos amplios son normales con pliegues tan pequeños: indican que muchas configuraciones rinden parecido y que la elección es ruidosa. No se usa para escoger el modelo final (eso se hace en la sección 6, con todo el entrenamiento).

# In[15]:


filas = []
for nom in MODELOS:
    ps = [RES[(nom, r, f)]["params"] for r in range(N_REPEATS) for f in range(N_OUTER)]
    claves = sorted({k for p in ps for k in p})
    for k in claves:
        v = [p[k] for p in ps if k in p]
        if all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) for x in v):
            filas.append({"Algoritmo": ETIQ[nom], "Hiperparámetro": k, "tareas con el parámetro": len(v), "mediana": float(np.median(v)), "mínimo": float(np.min(v)), "máximo": float(np.max(v)), "valores elegidos": ""})
        else:
            cnt = pd.Series([str(x) for x in v]).value_counts().to_dict()
            filas.append({"Algoritmo": ETIQ[nom], "Hiperparámetro": k, "tareas con el parámetro": len(v), "mediana": np.nan, "mínimo": np.nan, "máximo": np.nan, "valores elegidos": str(cnt)})
TAB_HP = pd.DataFrame(filas); TAB_HP.to_csv(TAB_DIR / "estabilidad_hiperparametros_anidada.csv", index=False)
with pd.option_context("display.max_rows", None, "display.max_colwidth", 80): display(TAB_HP.round(4))

# ## 6. Modelo final: búsqueda de hiperparámetros y umbral con **todo** el entrenamiento
# 
# **Qué hace.** Repite, ahora con todos los pigmentos de `Pigmentos_train.csv`, el procedimiento de cada tarea de la validación anidada: búsqueda de hiperparámetros con Optuna (pliegues internos agrupados por similitud), elección del umbral con los puntajes fuera de pliegue y ajuste final. Se hace en paralelo, un proceso por algoritmo, con *checkpoints*. Las tres referencias entrenables se ajustan igual, sin hiperparámetros.
# 
# **Qué esperar.** La tabla de hiperparámetros ganadores, con el AP de la validación interna **(solo informativo: se usó para elegir los hiperparámetros, así que es optimista)** y el umbral elegido. **Todavía no se ha tocado el conjunto de prueba.**

# In[16]:


t0 = time.time()
INNER = pliegues_internos(ytr, gtr, N_INNER, INNER_REPEATS, SEED)
verificar_pliegues(INNER, ytr, gtr)
print(f"Entrenando {len(TRAIN_ORDEN)} modelos finales en {min(N_JOBS, len(TRAIN_ORDEN))} procesos (los ya guardados se reutilizan)...")
resultados = Parallel(n_jobs=min(N_JOBS, len(TRAIN_ORDEN)))(
    delayed(entrenar_modelo)(nom, Xtr, ytr, INNER, N_TRIALS, SEED, CK_ACTUAL) for nom in sorted(TRAIN_ORDEN, key=lambda n: _prio.get(n, 9)))
FIT = {r["nombre"]: r for r in resultados}
TIEMPOS["modelo final"] = time.time() - t0

filas = []
for nom in TRAIN_ORDEN:
    r = FIT[nom]
    filas.append({"Modelo": ETIQ[nom], "AP interno (optimista)": round(r["ap_cv"], 3), "umbral": round(r["thr"], 3), "ensayos fallidos": r["info"]["fallos"],
                  "seg": round(r["seg"], 1), "hiperparámetros": str({k: (round(v, 5) if isinstance(v, float) else v) for k, v in (r["params"] or {}).items()})})
TAB_FIT = pd.DataFrame(filas); TAB_FIT.to_csv(TAB_DIR / "hiperparametros_modelo_final.csv", index=False)
with pd.option_context("display.max_colwidth", 140): display(TAB_FIT)
print(f"Tiempo del ajuste final: {TIEMPOS['modelo final'] / 60:.1f} min | ensayos fallidos: {sum(FIT[n]['info']['fallos'] for n in MODELOS)}")

# ### Historia de la optimización (modelo final)
# 
# **Qué hace.** Grafica, por algoritmo, el mejor AP interno alcanzado a lo largo de los ensayos de Optuna en el ajuste final.
# 
# **Qué esperar.** Curvas que suben rápido y se aplanan. Si siguen subiendo al final, 300 ensayos pueden ser pocos para ese algoritmo; si son casi planas, el espacio de búsqueda apenas influye. Con `PILOT = True` hay solo 3 ensayos y la figura no tiene interpretación.

# In[17]:


fig, ax = plt.subplots(figsize=(7.5, 4.2))
for nom in MODELOS:
    v = np.array(FIT[nom]["info"]["valores"], float)
    if len(v): ax.plot(np.arange(1, len(v) + 1), np.maximum.accumulate(v), color=COL_MOD[nom], label=ETIQ[nom], lw=1.8)
ax.set(xlabel="ensayo de Optuna", ylabel="mejor AP interno hasta el ensayo", title="Historia de la optimización (ajuste final, solo entrenamiento)"); ax.legend(ncol=2, fontsize=8)
fig.tight_layout(); guardar(fig, "02_historia_optimizacion")

# ## 7. Congelar los modelos finales
# 
# **Qué hace.** Guarda en disco los cinco modelos finales y las tres referencias ya ajustados con todo el entrenamiento, con sus hiperparámetros y umbrales, y una huella (hash) de los datos de entrenamiento con que se ajustaron. **A partir de aquí no se vuelve a ajustar nada**: estos son los modelos que se evaluarán en la Parte 2.
# 
# **Qué esperar.** Un mensaje con la ruta del archivo `modelos_congelados.pkl` y la huella de los datos.

# In[18]:


_guardar_pkl({"modelos": {n: dict(params=FIT[n]["params"], thr=FIT[n]["thr"], modelo=FIT[n]["modelo"], cols=FIT[n]["cols"]) for n in TRAIN_ORDEN},
              "ids_entrenamiento": idtr, "hash_entrenamiento": _hash_tr, "features": FEATS, "semilla": SEED, "versiones": VERSIONES},
             OUT_DIR / "modelos_congelados.pkl")
print("Modelos congelados en", (OUT_DIR / "modelos_congelados.pkl").resolve(), "| huella de los datos de entrenamiento:", _hash_tr)

# ## 8. Resumen y registro del entorno
# 
# **Qué hace.** Imprime la tabla principal de la validación anidada, guarda `entorno.txt` (versiones, semillas y tiempos) y lista los archivos generados.
# 
# **Qué esperar.** Las cifras clave en un solo lugar y la lista de archivos. Para el informe de la Parte 1: `validacion_anidada_entrenamiento.csv`, las figuras 03 y 04, `hiperparametros_modelo_final.csv` y las limitaciones de la introducción.

# In[19]:


print(f"RESUMEN — validación anidada del entrenamiento (n={len(ytr)}, {int(ytr.sum())} solubles; AP de azar = {PREV_TR:.3f}; {N_REPEATS} repetición(es))")
display(TAB_ANID.set_index("Modelo"))
with open(OUT_DIR / "entorno.txt", "w") as fh:
    fh.write(f"MODO PILOTO: {PILOT}\nSEED: {SEED}\nN_OUTER={N_OUTER} N_REPEATS={N_REPEATS} N_INNER={N_INNER} N_TRIALS={N_TRIALS}\n")
    fh.write(f"pigmentos entrenamiento={len(ytr)} solubles={int(ytr.sum())}\nhash_entrenamiento={_hash_tr}\n")
    for k, v in VERSIONES.items(): fh.write(f"{k}: {v}\n")
    for k, v in TIEMPOS.items(): fh.write(f"tiempo {k}: {v / 60:.1f} min\n")
print("\nArchivos en", OUT_DIR.resolve())
for p in sorted(OUT_DIR.rglob("*")):
    if p.is_file() and "ckpt" not in p.parts: print("  ", p.relative_to(OUT_DIR))
