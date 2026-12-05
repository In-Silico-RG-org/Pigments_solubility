#!/usr/bin/env python
# coding: utf-8

# # Notebook 3 (Parte 2) — Evaluación única en el conjunto de prueba
# 
# ## Propósito
# Calificar **una sola vez** los modelos congelados en la Parte 1 con `Pigmentos_test.csv` (pigmentos que ningún modelo propio vio ni para ajustarse, ni para elegir hiperparámetros, ni para fijar el umbral) y compararlos, **sobre los mismos pigmentos**, con ESOL, con dos regresiones logísticas simples y con el azar. Los resultados se reportan **globalmente y por familia**.
# 
# ## Regla central
# **Nada se ajusta ni se cambia después de ver el conjunto de prueba:** ni hiperparámetros, ni umbrales, ni algoritmos, ni la lista de modelos, ni la división. Este cuaderno solo **lee** los modelos congelados (`modelos_congelados.pkl`) y verifica por código que se ajustaron con los mismos datos de entrenamiento que hay en `Pigmentos_train.csv`. Si se repite la Parte 1, hay que repetir también este cuaderno desde el principio. Cada evaluación del test queda anotada en `registro_evaluaciones_test.csv`: si se ejecuta más de una vez con los mismos modelos y datos, el cuaderno lo avisa (y el informe debe declararlo).
# 
# ## Qué hace
# 1. **Verifica los datos:** ningún pigmento ni grupo de similitud repartido entre entrenamiento y prueba, similitud máxima prueba→entrenamiento < 0,70 y clases consistentes con logS ≥ −4.
# 2. **Carga los modelos congelados** y comprueba que corresponden a estos datos.
# 3. **Evalúa en la prueba** (AP, AUC-ROC, precisión, recall, F1, MCC, exactitud balanceada) los cinco algoritmos y las referencias, y registra la evaluación. Incluye la tabla de diagnóstico de sobreajuste: AP de reajuste sobre el entrenamiento (optimista), de validación anidada (Parte 1) y de prueba.
# 4. **Resultados por familia:** AUC-ROC y AP de la prueba dentro de cada familia, con intervalos por remuestreo de grupos, junto a los de la validación anidada de la Parte 1.
# 5. **Curvas precisión–recall** de la prueba y, por algoritmo, reajuste vs validación anidada vs prueba.
# 6. **Incertidumbre global:** intervalos del 95 % por remuestreo de grupos de similitud y diferencias de AP frente a las referencias.
# 7. **Sensibilidad a la semilla** de los algoritmos aleatorios con los hiperparámetros congelados (solo descriptiva).
# 
# ## Referencias
# - **ESOL:** la ecuación original de Delaney (2004): logS = 0,16 − 0,63·cLogP − 0,0062·MW + 0,066·RB − 0,74·AP. Aquí cLogP se sustituye por el MolLogP de Crippen (RDKit), lo que puede cambiar sus predicciones respecto a la ESOL original. No tiene parámetros ajustados a estos datos. Se convierte a clase con logS ≥ −4; **no se le ajusta ningún umbral con la prueba**.
# - **Regresión logística con MolLogP** y **con los 7 descriptores**, y el **azar** (la proporción de solubles del entrenamiento): referencias entrenables ajustadas en la Parte 1 con el mismo procedimiento, sin hiperparámetros.
# 
# ## Limitaciones que hay que declarar
# - **Prueba pequeña:** unos 66 pigmentos y unos 27 solubles. Con tan pocos pigmentos, las diferencias pequeñas entre modelos **no son interpretables**; por eso se reportan intervalos. Por familia es todavía peor: los carotenoides de la prueba son unos 6 (casi todos solubles), insuficientes para calcular métricas fiables.
# - **Una sola partición:** los intervalos recogen la variación dentro de la prueba, **no** la debida a haber elegido esta partición entrenamiento/prueba en particular.
# - **La prueba anterior ya se vio** (carpeta V2, otra división): esta división se rehízo por razones de diseño y no para mejorar un resultado, pero la prueba actual ya no es una prueba «ciega» para quien conoció los resultados anteriores.
# - **ESOL con MolLogP de Crippen** y sin recalibrar; su desempeño aquí no es el de la ecuación original publicada.
# - **El diagnóstico de sobreajuste es orientativo:** una caída del AP entre la validación anidada y la prueba puede deberse a sobreajuste, a que la prueba es más difícil o al ruido de 66 pigmentos; los datos no permiten separar estas causas.
# - No se aplica corrección por comparaciones múltiples: las diferencias de AP son descriptivas.
# 
# ## Archivos necesarios (en la misma carpeta que este cuaderno)
# `Pigmentos_train.csv`, `Pigmentos_test.csv` (los genera el notebook 1) y la carpeta `resultados_clasificacion_parte1/` generada por el notebook 2 (con `modelos_congelados.pkl`, `puntajes_validacion_anidada.npz` y `tablas/validacion_anidada_por_repeticion.csv`).
# 
# ## Qué esperar
# Es rápido (minutos), salvo los intervalos por familia (un par de minutos): no hay búsqueda de hiperparámetros. Con `PILOT = True` se usa la carpeta del piloto de la Parte 1 y pocos remuestreos, solo para verificar que todo funciona; **sus números no se interpretan**.

# ## 0. Preparación del entorno
# 
# **Qué hace.** Importa las bibliotecas, limita cada biblioteca numérica a un hilo (las tareas se paralelizan por procesos) y define el estilo de las figuras.
# 
# **Qué esperar.** Un diccionario con las versiones. Si falta algún paquete, el error aparece aquí. Los resultados del cuaderno principal se obtuvieron con scikit-learn 1.7.2; con otras versiones, las regresiones logísticas pueden dar resultados algo distintos.

# In[1]:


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

# ## 1. Configuración
# 
# **Qué hace.** Define los parámetros, las rutas de entrada (incluida la carpeta de resultados de la Parte 1) y la carpeta de salida (`resultados_clasificacion_parte2/`).
# 
# **Qué esperar.** El resumen de la configuración. `PILOT = True` lee la carpeta del piloto de la Parte 1 y hace pocos remuestreos, solo para verificar; **para los resultados reales debe quedar en `False`**. `PILOT` debe coincidir con el de la Parte 1.

# In[2]:


PILOT = False                         # True = usar el piloto de la Parte 1 y pocos remuestreos (solo verificar)
DATA_TRAIN = "Pigmentos_train.csv"
DATA_TEST = "Pigmentos_test.csv"
DIR_P1 = Path("resultados_clasificacion_parte1_piloto" if PILOT else "resultados_clasificacion_parte1")

SEED = 42                             # debe ser la misma de la Parte 1
UMBRAL_LOGS = -4.0                    # logS >= UMBRAL_LOGS -> soluble (clase positiva = 1)
UMBRAL_SIM = 0.70                     # umbral de similitud de la división (solo para verificar)
N_BOOT, N_SEEDS = (200, 2) if PILOT else (5000, 10)
N_BOOT_FAM = min(N_BOOT, 2000)        # remuestreos por familia (más lentos)
N_JOBS = max(1, os.cpu_count() or 1)
P_DESC = 7

OUT_DIR = Path("resultados_clasificacion_parte2_piloto" if PILOT else "resultados_clasificacion_parte2")
FIG_DIR, TAB_DIR = OUT_DIR / "figuras", OUT_DIR / "tablas"
for _d in (FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)
TIEMPOS = {}

print("*** MODO PILOTO: los números NO se interpretan ***" if PILOT else "Corrida real")
print(f"resultados de la Parte 1: {DIR_P1.resolve()}")
print(f"remuestreos bootstrap: {N_BOOT} (por familia: {N_BOOT_FAM}) | semillas (sensibilidad): {N_SEEDS} | umbral de solubilidad: logS >= {UMBRAL_LOGS} -> soluble (positiva)")
print("Resultados en:", OUT_DIR.resolve())


def guardar(fig, nombre):
    # guarda la figura en PNG (300 dpi) y la muestra
    fig.savefig(FIG_DIR / f"{nombre}.png", dpi=300, bbox_inches="tight")
    plt.show()

# ## 2. Carga y verificación de los datos
# 
# **Qué hace.** Lee `Pigmentos_train.csv` y `Pigmentos_test.csv` y **verifica por código** que: (a) tienen las columnas necesarias; (b) ningún pigmento está en los dos archivos; (c) ningún grupo de similitud (`grupo_sim`) está repartido entre ellos; (d) la similitud máxima de cada pigmento de prueba con el entrenamiento es menor que 0,70; (e) la clase `soluble` coincide con logS ≥ −4; y (f) ambos conjuntos tienen las dos clases. Calcula las predicciones de **ESOL** con la ecuación original a partir de los descriptores (MolLogP, MolWt, enlaces rotables, proporción aromática).
# 
# **Qué esperar.** Mensajes «OK» y una tabla con el tamaño y la composición de cada conjunto y el AP de un clasificador de azar en cada uno (la proporción de solubles). Si alguna verificación falla, el cuaderno se detiene.

# In[3]:


for _p in (DATA_TRAIN, DATA_TEST):
    if not Path(_p).exists():
        raise FileNotFoundError(f"Falta '{_p}' en {Path.cwd()} (se genera con el notebook 1, de la división)")
FEATS = ["MolLogP", "MolWt", "TPSA", "NumHDonors", "NumRotatableBonds", "AromaticProportion", "FractionCSP3"]
FAMS = ["Flavonoides", "Quinonas", "Carotenoides"]

tr_df = pd.read_csv(DATA_TRAIN); te_df = pd.read_csv(DATA_TEST)
base = ["ID", "Familia", "logS", "grupo_sim", "soluble"] + FEATS
for nom, d_ in (("entrenamiento", tr_df), ("prueba", te_df)):
    faltan = [c for c in base if c not in d_.columns]
    assert not faltan, f"Faltan columnas en {nom}: {faltan}"
assert "max_sim_a_entrenamiento" in te_df.columns, "Falta la columna max_sim_a_entrenamiento en la prueba"

assert not (set(tr_df["ID"]) & set(te_df["ID"])), "¡Un pigmento está en entrenamiento y en prueba!"
assert not (set(tr_df["grupo_sim"]) & set(te_df["grupo_sim"])), "¡Un grupo de similitud está repartido entre entrenamiento y prueba!"
assert te_df["max_sim_a_entrenamiento"].max() < UMBRAL_SIM, "¡Hay pigmentos de prueba con similitud >= umbral con el entrenamiento!"
for nom, d_ in (("entrenamiento", tr_df), ("prueba", te_df)):
    assert d_["ID"].is_unique, f"Hay IDs repetidos en {nom}"
    assert ((d_["logS"] >= UMBRAL_LOGS).astype(int) == d_["soluble"]).all(), f"La clase 'soluble' no coincide con logS en {nom}"
    assert d_["soluble"].nunique() == 2, f"Falta una clase en {nom}"
    assert d_[FEATS].notna().all().all(), f"Hay descriptores sin valor en {nom}"
print(f"OK: sin pigmentos ni grupos compartidos; similitud máxima prueba→entrenamiento = {te_df['max_sim_a_entrenamiento'].max():.3f} (< {UMBRAL_SIM}).")

Xtr = tr_df[FEATS].to_numpy(float); ytr = tr_df["soluble"].to_numpy(int); gtr = tr_df["grupo_sim"].to_numpy(); ftr = tr_df["Familia"].to_numpy(); idtr = tr_df["ID"].to_numpy()
Xte = te_df[FEATS].to_numpy(float); yte = te_df["soluble"].to_numpy(int); gte = te_df["grupo_sim"].to_numpy(); fte = te_df["Familia"].to_numpy(); idte = te_df["ID"].to_numpy()
# ESOL (Delaney, 2004) con MolLogP de Crippen en lugar de cLogP
ESOL_LOGS = (0.16 - 0.63 * te_df.MolLogP - 0.0062 * te_df.MolWt + 0.066 * te_df.NumRotatableBonds - 0.74 * te_df.AromaticProportion).to_numpy()
PREV_TR, PREV_TE = float(ytr.mean()), float(yte.mean())

filas = []
for nom, f_, y_, g_ in (("entrenamiento", ftr, ytr, gtr), ("prueba", fte, yte, gte)):
    c = pd.Series(f_).value_counts().reindex(FAMS).fillna(0).astype(int)
    filas.append({"conjunto": nom, "pigmentos": len(y_), "solubles": int(y_.sum()), "insolubles": int((1 - y_).sum()), "% solubles": round(100 * y_.mean(), 1),
                  **{k: int(c[k]) for k in FAMS}, "grupos": len(set(g_))})
TAB_DIV = pd.DataFrame(filas); TAB_DIV.to_csv(TAB_DIR / "composicion_division.csv", index=False); display(TAB_DIV)
print(f"AP de un clasificador de azar: {PREV_TR:.3f} en el entrenamiento y {PREV_TE:.3f} en la prueba")
_hash_te = hashlib.sha256(pd.DataFrame({"id": idte, "y": yte}).to_csv(index=False).encode()).hexdigest()[:16]

# ## 3. Algoritmos y espacios de búsqueda de hiperparámetros
# 
# **Qué hace.** Declara, en una sola tabla (`SPACES`), el espacio de búsqueda de **cada hiperparámetro** de los cinco algoritmos. De esa misma tabla se generan (i) las sugerencias de Optuna y (ii) la tabla que verás impresa, de modo que lo documentado es exactamente lo que se ejecuta. Los hiperparámetros condicionales (por ejemplo, `gamma` solo existe para los núcleos `rbf` y `poly`; `max_samples` solo si `bootstrap=True`) se muestrean únicamente cuando aplican. `construir()` crea el modelo; la regresión logística con penalización elástica y el SVC llevan un `StandardScaler` dentro de un `Pipeline`, de modo que el escalado se ajusta **solo con los datos de entrenamiento de cada pliegue** (sin fuga de información); los modelos de árboles no se escalan.
# 
# **El «Elastic Net» de clasificación** es una regresión logística con penalización mezcla L1/L2 (`C` = inversa de la fuerza de regularización, `l1_ratio` = mezcla L1/L2): es el análogo directo del Elastic Net de la regresión.
# 
# **Qué esperar.** Una tabla con 5 algoritmos y sus hiperparámetros, tipo, rango, escala (log/lineal) y condición. Estos rangos son una propuesta de trabajo basada en prácticas habituales (no provienen de una fuente que los fije); deben declararse como tal en los métodos de la tesis.

# In[4]:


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

# ## 3b. Funciones auxiliares (de la Parte 1)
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

# In[5]:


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

# ## 4. Cargar los modelos congelados y verificar que corresponden a estos datos
# 
# **Qué hace.** Lee `modelos_congelados.pkl` y los resultados de la validación anidada de la Parte 1. Comprueba por código que los modelos se ajustaron con exactamente los datos de `Pigmentos_train.csv` que hay en esta carpeta (misma huella de datos y mismos IDs) y avisa si las versiones de las bibliotecas difieren de las de la Parte 1. **No se reajusta nada.**
# 
# **Qué esperar.** «OK» con la huella de los datos de entrenamiento, la lista de modelos cargados y, si es el caso, un aviso de versiones. Si falla la verificación de huella, la Parte 1 se hizo con otros datos o con otra semilla: hay que repetirla.

# In[6]:


_hash_tr = hashlib.sha256((pd.DataFrame(Xtr).to_csv(index=False) + str(ytr.tolist()) + str(gtr.tolist()) + str(SEED)).encode()).hexdigest()[:10]
_ruta = DIR_P1 / "modelos_congelados.pkl"
for _p in (_ruta, DIR_P1 / "puntajes_validacion_anidada.npz", DIR_P1 / "tablas" / "validacion_anidada_por_repeticion.csv"):
    if not _p.exists():
        raise FileNotFoundError(f"Falta {_p}: ejecuta primero la Parte 1 (con PILOT igual al de este cuaderno)")
with open(_ruta, "rb") as fh:
    CONG = pickle.load(fh)
assert CONG["hash_entrenamiento"] == _hash_tr, "Los modelos congelados NO se ajustaron con este Pigmentos_train.csv / esta semilla: repite la Parte 1"
assert list(CONG["ids_entrenamiento"]) == list(idtr), "Los IDs de entrenamiento de los modelos congelados no coinciden"
TRAIN_ORDEN = BASES + MODELOS
assert set(CONG["modelos"]) == set(TRAIN_ORDEN), f"Modelos distintos de los esperados: {sorted(CONG['modelos'])}"
FIT = {n: CONG["modelos"][n] for n in TRAIN_ORDEN}
print(f"OK: los modelos congelados se ajustaron con estos {len(idtr)} pigmentos de entrenamiento (huella {_hash_tr}).")
print("Modelos cargados:", ", ".join(ETIQ[n] for n in TRAIN_ORDEN))
_dif = {k: (CONG["versiones"].get(k), VERSIONES.get(k)) for k in VERSIONES if CONG["versiones"].get(k) != VERSIONES.get(k)}
if _dif:
    print("AVISO: versiones distintas a las de la Parte 1 (parte 1, ahora):", _dif)
    print("       Si scikit-learn, xgboost o catboost difieren, los modelos guardados podrían no comportarse igual; lo más seguro es repetir ambas partes en el mismo entorno.")

PO_ANID = pd.read_csv(DIR_P1 / "tablas" / "validacion_anidada_por_repeticion.csv")
_nz = np.load(DIR_P1 / "puntajes_validacion_anidada.npz", allow_pickle=True)
assert list(_nz["ids"]) == list(idtr) and (_nz["y"] == ytr).all(), "Los puntajes de la validación anidada no corresponden a estos pigmentos"
NEST_OOF = {n: _nz[n] for n in TRAIN_ORDEN}

# ## 5. Evaluación en el conjunto de prueba (se usa una sola vez)
# 
# **Qué hace.** (1) **Registra la evaluación:** anota en `registro_evaluaciones_test.csv` la fecha, la huella de los modelos y la de los datos de prueba, y avisa si esos mismos modelos ya se evaluaron antes en este test. (2) Aplica los modelos congelados a los pigmentos de prueba y calcula, para cada uno, AP, AUC-ROC, precisión, recall, F1, MCC y exactitud balanceada (estas cinco últimas con el umbral elegido en el entrenamiento). Para ESOL se usa el logS predicho como puntaje (para AP y AUC) y la regla logS predicho ≥ −4 para la clase. (3) Compara, para el diagnóstico de sobreajuste, tres APs de cada modelo: el del **entrenamiento (reajuste)**, el de la **validación anidada del entrenamiento** (honesto) y el de la **prueba**.
# 
# **Qué esperar.** Un mensaje de registro; una tabla de 9 filas (azar, dos regresiones logísticas, los cinco algoritmos y ESOL), **todas sobre los mismos pigmentos de prueba**, en `tablas/comparacion_prueba_todos_los_modelos.csv`; y la tabla de diagnóstico. Estas cifras provienen de **un solo conjunto de prueba pequeño**: léelas con los intervalos de las secciones 6 y 7. En la tabla de diagnóstico, el AP de reajuste de los modelos de árboles suele ser cercano a 1 aunque generalicen bien, por lo que no es informativo por sí solo; lo informativo es la brecha entre la validación anidada y la prueba y el nivel del AP de prueba frente al azar.

# In[7]:


import datetime
_hash_mod = hashlib.sha256(open(DIR_P1 / "modelos_congelados.pkl", "rb").read()).hexdigest()[:16]
REG = OUT_DIR / "registro_evaluaciones_test.csv"
_cols_reg = ["fecha", "hash_modelos", "hash_test", "n_test", "piloto"]
_prev = pd.read_csv(REG) if REG.exists() else pd.DataFrame(columns=_cols_reg)
_n_prev = int(((_prev.hash_modelos == _hash_mod) & (_prev.hash_test == _hash_te)).sum()) if len(_prev) else 0
_nueva = pd.DataFrame([{"fecha": datetime.datetime.now().isoformat(timespec="seconds"), "hash_modelos": _hash_mod, "hash_test": _hash_te, "n_test": len(yte), "piloto": PILOT}])
pd.concat([_prev, _nueva], ignore_index=True).to_csv(REG, index=False)
if _n_prev == 0:
    print(f"REGISTRO: primera evaluación de estos modelos (huella {_hash_mod}) en este test (huella {_hash_te}).")
else:
    print(f"AVISO: estos modelos ya se evaluaron {_n_prev} vez/veces antes en este test. Esta es la evaluación n.º {_n_prev + 1}: "
          "si algo se cambió entre una y otra, la evaluación única ya no es válida. Declara el número de evaluaciones en el informe.")

def metricas_prueba(y, s, thr):
    c = conteos(y, s, thr)
    return dict(ap=average_precision_score(y, s), auc=roc_auc_score(y, s), **c, **desde_conteos(**c))

PRUEBA, SCORE_TE, SCORE_TR = {}, {}, {}
for nom in TRAIN_ORDEN:
    r = FIT[nom]
    SCORE_TE[nom] = puntaje(nom, r["modelo"], Xte[:, r["cols"]])
    SCORE_TR[nom] = puntaje(nom, r["modelo"], Xtr[:, r["cols"]])          # reajuste: el modelo predice los pigmentos con los que se ajustó
    PRUEBA[nom] = metricas_prueba(yte, SCORE_TE[nom], r["thr"])
SCORE_TE["ESOL"] = ESOL_LOGS
PRUEBA["ESOL"] = metricas_prueba(yte, ESOL_LOGS, UMBRAL_LOGS)
ORDEN = ["CatBoost", "RandomForest", "XGBoost", "SVC", "ElasticNet", "LR", "LR_logP", "Azar", "ESOL"]

filas = []
for nom in ORDEN:
    m = PRUEBA[nom]
    filas.append({"Modelo": ETIQ[nom], "AP": m["ap"], "AUC-ROC": m["auc"], "Precisión": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                  "MCC": m["mcc"], "Exactitud balanceada": m["bal_acc"], "TP": m["tp"], "FP": m["fp"], "FN": m["fn"], "TN": m["tn"]})
TAB_PRUEBA = pd.DataFrame(filas); TAB_PRUEBA.to_csv(TAB_DIR / "comparacion_prueba_todos_los_modelos.csv", index=False)
display(TAB_PRUEBA.set_index("Modelo").round(3))
print(f"Prueba: {len(yte)} pigmentos ({int(yte.sum())} solubles). AP de azar = {PREV_TE:.3f}.")

filas = []
for nom in MODELOS + ["LR", "LR_logP"]:
    ap_tr = average_precision_score(ytr, SCORE_TR[nom]); d_ = PO_ANID[PO_ANID.modelo == nom]["ap"]
    filas.append({"Modelo": ETIQ[nom], "AP entrenamiento (reajuste)": ap_tr, "AP validación anidada (entrenamiento)": d_.mean(),
                  "± entre repeticiones": d_.std(ddof=1) if len(d_) > 1 else 0.0, "AP prueba": PRUEBA[nom]["ap"],
                  "brecha reajuste − anidada": ap_tr - d_.mean(), "brecha anidada − prueba": d_.mean() - PRUEBA[nom]["ap"]})
TAB_SOBRE = pd.DataFrame(filas); TAB_SOBRE.to_csv(TAB_DIR / "diagnostico_sobreajuste.csv", index=False)
display(TAB_SOBRE.set_index("Modelo").round(3))
pd.DataFrame({"ID": idte, "Familia": fte, "soluble": yte, **{f"puntaje_{n}": SCORE_TE[n] for n in ORDEN}}).to_csv(TAB_DIR / "predicciones_prueba.csv", index=False)

# ## 5b. Resultados por familia: validación anidada frente a prueba
# 
# **Qué hace.** Para cada familia calcula el **AUC-ROC** y el **AP** de cada modelo en la prueba usando solo los pigmentos de esa familia, con un intervalo del 95 % por remuestreo de **grupos de similitud dentro de la familia** (solo si hay al menos 3 pigmentos de cada clase; si no, se indica «n insuficiente» y solo se da la cifra puntual). Al lado muestra el AUC de la validación anidada de la Parte 1 en la misma familia (media entre repeticiones). Dibuja el AUC por familia: círculo = validación anidada, rombo con barras = prueba.
# 
# **Qué esperar.** Si el AUC de la prueba dentro de una familia es parecido al de la validación anidada, el desempeño se mantiene; si cae a ≈ 0,5, el modelo no ordena los pigmentos de esa familia fuera del entrenamiento. Los intervalos serán anchos (unos 45 flavonoides y 15 quinonas): **no se puede afirmar que un modelo sea mejor que otro**, solo si cada uno se distingue o no del azar (AUC = 0,5). Los carotenoides (≈6 pigmentos) no admiten intervalo.

# In[8]:


rng_f = np.random.default_rng(SEED + 1)
modelos_fam = [n for n in ORDEN if n != "Azar"]
filas, FIG_FAM = [], {}
def _auc_ap(y, s):
    return roc_auc_score(y, s), average_precision_score(y, s)
for fam in FAMS:
    idx = np.where(fte == fam)[0]; yf = yte[idx]
    if len(idx) == 0 or len(set(yf)) < 2:
        continue
    suficiente = min(int(yf.sum()), int((1 - yf).sum())) >= 3
    gf = np.unique(gte[idx]); por_g = {k: idx[gte[idx] == k] for k in gf}
    boots = {n: ([], []) for n in modelos_fam}
    if suficiente:
        v = 0; intentos = 0
        while v < N_BOOT_FAM and intentos < 20 * N_BOOT_FAM:
            intentos += 1
            ii = np.concatenate([por_g[k] for k in rng_f.choice(gf, size=len(gf), replace=True)])
            if len(set(yte[ii])) < 2: continue
            v += 1
            for n in modelos_fam:
                a, p = _auc_ap(yte[ii], SCORE_TE[n][ii]); boots[n][0].append(a); boots[n][1].append(p)
    for n in modelos_fam:
        a, p = _auc_ap(yf, SCORE_TE[n][idx])
        if suficiente:
            lo_a, hi_a = np.percentile(boots[n][0], [2.5, 97.5]); lo_p, hi_p = np.percentile(boots[n][1], [2.5, 97.5])
            ic_a, ic_p = f"[{lo_a:.2f}, {hi_a:.2f}]", f"[{lo_p:.2f}, {hi_p:.2f}]"
        else:
            lo_a = hi_a = np.nan; ic_a = ic_p = "n insuficiente"
        # validación anidada de la Parte 1 en la misma familia (media entre repeticiones)
        mf = (ftr == fam)
        if n in NEST_OOF and len(set(ytr[mf])) == 2:
            auc_n = float(np.mean([roc_auc_score(ytr[mf], NEST_OOF[n][r][mf]) for r in range(NEST_OOF[n].shape[0])]))
        else:
            auc_n = np.nan
        filas.append({"Familia": fam, "pigmentos prueba": len(idx), "solubles": int(yf.sum()), "AP azar": round(float(yf.mean()), 3), "Modelo": ETIQ[n],
                      "AUC validación anidada": round(auc_n, 3) if auc_n == auc_n else "—", "AUC prueba": round(a, 3), "IC95 % AUC prueba": ic_a,
                      "AP prueba": round(p, 3), "IC95 % AP prueba": ic_p, "_n": n, "_auc_n": auc_n, "_auc": a, "_lo": lo_a, "_hi": hi_a})
TAB_FAMT = pd.DataFrame(filas)
TAB_FAMT.drop(columns=["_n", "_auc_n", "_auc", "_lo", "_hi"]).to_csv(TAB_DIR / "resultados_por_familia.csv", index=False)
with pd.option_context("display.max_rows", None, "display.width", 250): display(TAB_FAMT.drop(columns=["_n", "_auc_n", "_auc", "_lo", "_hi"]))

fams_ok = [f for f in FAMS if (TAB_FAMT.Familia == f).any()]
fig, axs = plt.subplots(1, len(fams_ok), figsize=(5.2 * len(fams_ok), 4.2), sharey=True); axs = np.atleast_1d(axs)
for ax, fam in zip(axs, fams_ok):
    t = TAB_FAMT[TAB_FAMT.Familia == fam].reset_index(drop=True); x = np.arange(len(t))
    ax.scatter(x - 0.12, t["_auc_n"], s=40, marker="o", color="#444444", label="validación anidada (entrenamiento)", zorder=3)
    lo, hi = t["_lo"].to_numpy(float), t["_hi"].to_numpy(float); ok = ~np.isnan(lo)
    ax.errorbar(x[ok] + 0.12, t["_auc"][ok], yerr=[(t["_auc"][ok] - lo[ok]), (hi[ok] - t["_auc"][ok])], fmt="none", ecolor="#D55E00", capsize=3, zorder=2)
    ax.scatter(x + 0.12, t["_auc"], s=45, marker="D", color="#D55E00", label="prueba (IC95 % si n suficiente)", zorder=3)
    ax.axhline(0.5, color="gray", ls=":", lw=1.2); ax.set_xticks(x); ax.set_xticklabels([ETIQ[n].replace(" (ref.)", "").replace(" (ecuación original, ref.)", "") for n in t["_n"]], rotation=60, ha="right", fontsize=8)
    ax.set(title=f"{fam} (prueba: n={int(t['pigmentos prueba'][0])}, {int(t['solubles'][0])} sol.)", ylim=(0, 1.05))
axs[0].set_ylabel("AUC-ROC"); axs[0].legend(fontsize=7, loc="lower left")
fig.suptitle("AUC por familia: validación anidada vs. prueba (línea punteada = azar)", y=1.02); fig.tight_layout(); guardar(fig, "06_AUC_por_familia_validacion_vs_prueba")

# ## 6. Curvas precisión–recall
# 
# **Qué hace.** Dos figuras. **(a)** Curvas precisión–recall en el conjunto de prueba de los cinco algoritmos, las regresiones logísticas, ESOL, con la línea del azar (prevalencia de la prueba). **(b)** Para cada algoritmo propio, tres curvas: entrenamiento (reajuste, discontinua), validación anidada del entrenamiento (punteada; puntaje fuera de pliegue de cada pigmento promediado entre las repeticiones, con el AP de la tabla anterior) y prueba (continua).
# 
# **Qué esperar.** En (a), curvas en escalones (con 15 solubles, cada escalón es un pigmento). En (b), la curva de reajuste muy por encima de las otras en los modelos de árboles (esperable); lo que importa es la distancia entre la curva anidada y la de prueba.

# In[9]:


fig, ax = plt.subplots(figsize=(7.4, 5.6))
estilo = {"LR": ("--", 1.3), "LR_logP": ("--", 1.3), "ESOL": ("-", 2.2)}
for nom in ORDEN:
    if nom == "Azar": continue
    pre, rec, _ = precision_recall_curve(yte, SCORE_TE[nom])
    ls, lw = estilo.get(nom, ("-", 1.8))
    ax.step(rec, pre, where="post", color=COL_MOD[nom], ls=ls, lw=lw, label=f"{ETIQ[nom]} (AP {PRUEBA[nom]['ap']:.2f})")
ax.axhline(PREV_TE, color="gray", ls=":", lw=1.2, label=f"Azar ({PREV_TE:.2f})")
ax.set(xlabel="Recall", ylabel="Precisión", xlim=(0, 1), ylim=(0, 1.02),
       title=f"Curvas precisión–recall en el conjunto de prueba (n={len(yte)}, {int(yte.sum())} solubles)")
ax.legend(fontsize=7.5, loc="lower left"); fig.tight_layout(); guardar(fig, "03_curvas_PR_prueba")

fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True, sharey=True); axs = axs.ravel()
for a, nom in zip(axs, MODELOS):
    ap_an = PO_ANID[PO_ANID.modelo == nom]["ap"].mean()
    s_an = NEST_OOF[nom].mean(axis=0)
    for (lab, y_, s_, ls, col, ap_) in (("entrenamiento (reajuste)", ytr, SCORE_TR[nom], "--", "#444444", average_precision_score(ytr, SCORE_TR[nom])),
                                        ("validación anidada (entrenamiento)", ytr, s_an, ":", "#E69F00", ap_an),
                                        ("prueba", yte, SCORE_TE[nom], "-", COL_MOD[nom], PRUEBA[nom]["ap"])):
        pre, rec, _ = precision_recall_curve(y_, s_)
        a.step(rec, pre, where="post", ls=ls, color=col, lw=1.8, label=f"{lab} (AP {ap_:.2f})")
    a.axhline(PREV_TE, color="gray", ls=":", lw=1)
    a.set(title=ETIQ[nom], xlim=(0, 1), ylim=(0, 1.02)); a.legend(fontsize=7.5, loc="lower left")
axs[-1].axis("off")
for a in axs[3:5]: a.set_xlabel("Recall")
for a in (axs[0], axs[3]): a.set_ylabel("Precisión")
fig.suptitle("Reajuste vs. validación anidada vs. prueba (la línea gris es el azar de la prueba)", y=1.0)
fig.tight_layout(); guardar(fig, "04_curvas_PR_train_vs_test")

# ## 7. Incertidumbre: intervalos de confianza por remuestreo de grupos
# 
# **Qué hace.** Con la prueba tan pequeña, una sola cifra de AP engaña. Se repite `N_BOOT` veces el siguiente procedimiento: se remuestrean **grupos de similitud** de la prueba con reemplazo (así los pigmentos parecidos se mueven juntos), se descartan los remuestreos con una sola clase y se recalculan AP, AUC-ROC y F1 de cada modelo **sobre los mismos remuestreos**. Se reportan el intervalo percentil del 95 % de cada métrica y, para comparar modelos, la **diferencia de AP** de cada algoritmo propio frente a ESOL y a las regresiones logísticas (con los 7 descriptores y solo con MolLogP), con su intervalo y la proporción de remuestreos en los que la diferencia es positiva.
# 
# **Qué esperar.** Intervalos anchos. **Regla de lectura:** si el intervalo de una diferencia incluye el 0, los datos no permiten afirmar que un modelo sea mejor que otro. El remuestreo captura la variación de la prueba, **no** la debida a haber elegido una sola partición ni la debida al azar de los algoritmos (ver sección 8). Las diferencias se calculan solo con fines descriptivos: no se aplica corrección por comparaciones múltiples.

# In[10]:


rng_b = np.random.default_rng(SEED)
grupos_te = np.unique(gte); idx_por_grupo = {k: np.where(gte == k)[0] for k in grupos_te}
BOOT = {nom: dict(ap=[], auc=[], f1=[]) for nom in ORDEN if nom != "Azar"}
validas = 0
pred_te = {nom: (SCORE_TE[nom] >= (FIT[nom]["thr"] if nom in FIT else UMBRAL_LOGS)).astype(int) for nom in ORDEN if nom != "Azar"}
while validas < N_BOOT:
    sel = rng_b.choice(grupos_te, size=len(grupos_te), replace=True)
    ii = np.concatenate([idx_por_grupo[k] for k in sel])
    if len(set(yte[ii])) < 2: continue
    validas += 1
    for nom in BOOT:
        BOOT[nom]["ap"].append(average_precision_score(yte[ii], SCORE_TE[nom][ii]))
        BOOT[nom]["auc"].append(roc_auc_score(yte[ii], SCORE_TE[nom][ii]))
        BOOT[nom]["f1"].append(f1_score(yte[ii], pred_te[nom][ii], zero_division=0))
BOOT = {n: {k: np.array(v) for k, v in d.items()} for n, d in BOOT.items()}

filas = []
for nom in ORDEN:
    if nom == "Azar": continue
    fila = {"Modelo": ETIQ[nom]}
    for k, lab in (("ap", "AP"), ("auc", "AUC-ROC"), ("f1", "F1")):
        lo, hi = np.percentile(BOOT[nom][k], [2.5, 97.5]); obs = {"ap": PRUEBA[nom]["ap"], "auc": PRUEBA[nom]["auc"], "f1": PRUEBA[nom]["f1"]}[k]
        fila[lab] = round(obs, 3); fila[f"{lab} IC95 %"] = f"[{lo:.2f}, {hi:.2f}]"
    filas.append(fila)
TAB_IC = pd.DataFrame(filas); TAB_IC.to_csv(TAB_DIR / "intervalos_bootstrap.csv", index=False); display(TAB_IC)

filas = []
for nom in MODELOS:
    for ref in ("ESOL", "LR", "LR_logP"):
        d = BOOT[nom]["ap"] - BOOT[ref]["ap"]; lo, hi = np.percentile(d, [2.5, 97.5])
        filas.append({"Modelo propio": ETIQ[nom], "Referencia": ETIQ[ref], "ΔAP observado": round(PRUEBA[nom]["ap"] - PRUEBA[ref]["ap"], 3),
                      "IC95 % de ΔAP": f"[{lo:.2f}, {hi:.2f}]", "% remuestreos con Δ>0": round(100 * float((d > 0).mean()), 1),
                      "el IC incluye 0": bool(lo <= 0 <= hi)})
TAB_DELTA = pd.DataFrame(filas); TAB_DELTA.to_csv(TAB_DIR / "diferencias_AP_bootstrap.csv", index=False); display(TAB_DELTA)
print(f"Remuestreos válidos: {validas} (grupos de la prueba: {len(grupos_te)})")

# ### Figura de intervalos
# 
# **Qué hace.** Dibuja el AP observado de cada modelo con su intervalo del 95 % y la línea del azar.
# 
# **Qué esperar.** Intervalos que se solapan ampliamente entre modelos. Esa superposición es el mensaje principal: con esta prueba no se pueden ordenar los modelos con confianza.

# In[11]:


orden_f = [n for n in ORDEN if n != "Azar"][::-1]
fig, ax = plt.subplots(figsize=(7.4, 5.0))
for i, nom in enumerate(orden_f):
    lo, hi = np.percentile(BOOT[nom]["ap"], [2.5, 97.5]); ap_ = PRUEBA[nom]["ap"]
    ax.plot([lo, hi], [i, i], color=COL_MOD[nom], lw=3, solid_capstyle="round"); ax.plot(ap_, i, "o", color="white", mec=COL_MOD[nom], mew=2, ms=8)
    ax.text(1.0, i, f"{ap_:.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=8)
ax.axvline(PREV_TE, color="gray", ls=":", lw=1.2, label=f"Azar ({PREV_TE:.2f})")
ax.set_yticks(range(len(orden_f))); ax.set_yticklabels([ETIQ[n] for n in orden_f]); ax.set_xlim(0, 1.0)
ax.set(xlabel="AP en la prueba (punto) e IC95 % por remuestreo de grupos", title="Incertidumbre del AP en el conjunto de prueba"); ax.legend(loc="lower left", fontsize=8)
fig.tight_layout(); guardar(fig, "05_AP_con_intervalos")

# ## 8. Sensibilidad a la semilla de los algoritmos
# 
# **Qué hace.** Los algoritmos de árboles tienen un componente aleatorio. Con los **mismos hiperparámetros congelados**, se reajusta cada algoritmo con `N_SEEDS` semillas distintas y se calcula el AP de prueba de cada una. **No se usa para elegir nada** (solo para saber cuánto del resultado se debe al azar del algoritmo).
# 
# **Qué esperar.** Una tabla con el mínimo, la mediana y el máximo del AP de prueba por algoritmo. El SVC y el Elastic Net son deterministas (rango cero). Si el rango de un algoritmo es comparable con las diferencias entre algoritmos, esas diferencias no son interpretables.

# In[12]:


def _un_ajuste(nom, sem):
    r = FIT[nom]; m = construir(nom, r["params"], sem=sem); m.fit(Xtr[:, r["cols"]], ytr)
    return average_precision_score(yte, puntaje(nom, m, Xte[:, r["cols"]]))

filas = []
for nom in MODELOS:
    aps = np.array(Parallel(n_jobs=N_JOBS)(delayed(_un_ajuste)(nom, SEED + 1000 + k) for k in range(N_SEEDS)))
    filas.append({"Modelo": ETIQ[nom], "AP prueba (semilla principal)": round(PRUEBA[nom]["ap"], 3), "mínimo": round(aps.min(), 3),
                  "mediana": round(float(np.median(aps)), 3), "máximo": round(aps.max(), 3), "rango": round(aps.max() - aps.min(), 3)})
TAB_SEM = pd.DataFrame(filas); TAB_SEM.to_csv(TAB_DIR / "sensibilidad_semilla.csv", index=False); display(TAB_SEM)

# ## 9. Resumen y registro del entorno
# 
# **Qué hace.** Imprime las tablas principales, guarda `entorno.txt` (versiones, huellas de los datos y de los modelos, semillas) y lista los archivos generados.
# 
# **Qué esperar.** Las cifras clave en un solo lugar. Para el informe: `comparacion_prueba_todos_los_modelos.csv` con `intervalos_bootstrap.csv` y `diferencias_AP_bootstrap.csv`, `resultados_por_familia.csv`, `diagnostico_sobreajuste.csv`, `registro_evaluaciones_test.csv` y las figuras 03–06; declara siempre las limitaciones de la introducción. **Cualquier cambio de modelo o de configuración después de este punto invalida la evaluación única de la prueba.**

# In[13]:


print("RESUMEN — conjunto de prueba (n=%d, %d solubles; AP de azar = %.3f)" % (len(yte), yte.sum(), PREV_TE))
display(TAB_PRUEBA[["Modelo", "AP", "AUC-ROC", "Precisión", "Recall", "F1", "MCC"]].set_index("Modelo").round(3))
print("\nDiferencias de AP cuyo IC95 % NO incluye 0:")
_sig = TAB_DELTA[~TAB_DELTA["el IC incluye 0"]]
display(_sig if len(_sig) else pd.DataFrame({"resultado": ["Ninguna: con esta prueba no se puede afirmar que un modelo supere a otro."]}))

with open(OUT_DIR / "entorno.txt", "w") as fh:
    fh.write(f"MODO PILOTO: {PILOT}\nSEED: {SEED}\nUMBRAL_SIM: {UMBRAL_SIM}\nN_BOOT={N_BOOT} N_BOOT_FAM={N_BOOT_FAM} N_SEEDS={N_SEEDS}\n")
    fh.write(f"pigmentos entrenamiento={len(ytr)} prueba={len(yte)} solubles_prueba={int(yte.sum())}\nhash_entrenamiento={_hash_tr}\nhash_prueba={_hash_te}\nhash_modelos={_hash_mod}\n")
    for k, v in VERSIONES.items(): fh.write(f"{k}: {v}\n")
print("\nArchivos en", OUT_DIR.resolve())
for p in sorted(OUT_DIR.rglob("*")):
    if p.is_file(): print("  ", p.relative_to(OUT_DIR))

# In[15]:


# Curvas precisión–recall en la prueba, sin ESOL (misma figura 6a, sin la referencia ESOL)
ORDEN_SIN_ESOL = [n for n in ORDEN if n not in ("Azar", "ESOL")]
assert "ESOL" not in ORDEN_SIN_ESOL and set(ORDEN_SIN_ESOL) <= set(SCORE_TE), "Falta algún modelo en SCORE_TE"

fig, ax = plt.subplots(figsize=(7.4, 5.6))
estilo = {"LR": ("--", 1.3), "LR_logP": ("--", 1.3)}
for nom in ORDEN_SIN_ESOL:
    pre, rec, _ = precision_recall_curve(yte, SCORE_TE[nom])
    ls, lw = estilo.get(nom, ("-", 1.8))
    ax.step(rec, pre, where="post", color=COL_MOD[nom], ls=ls, lw=lw, label=f"{ETIQ[nom]} (AP {PRUEBA[nom]['ap']:.2f})")
ax.axhline(PREV_TE, color="gray", ls=":", lw=1.2, label=f"Azar ({PREV_TE:.2f})")
ax.set(xlabel="Recall", ylabel="Precisión", xlim=(0, 1), ylim=(0, 1.02),
       title=f"Curvas precisión–recall en el conjunto de prueba (n={len(yte)}, {int(yte.sum())} solubles)")
ax.legend(fontsize=7.5, loc="lower left"); fig.tight_layout()

# Guardado solo en SVG (vectorial: se amplía sin perder nitidez)
nombre = "03b_curvas_PR_prueba_sin_ESOL"
plt.rcParams["svg.fonttype"] = "path"      # las letras se guardan como trazos: se ven igual en cualquier computador
fig.savefig(FIG_DIR / f"{nombre}.svg", bbox_inches="tight", facecolor="white")
plt.show()
print(f"Guardado: {(FIG_DIR / f'{nombre}.svg').resolve()}")

# In[ ]:



