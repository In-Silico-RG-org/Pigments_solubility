#!/usr/bin/env python
# coding: utf-8

# # Notebook 4b — Predicción de solubilidad sobre el consolidado depurado (una fila por estructura plana)
# 
# ## Propósito
# Aplicar el modelo **CatBoost** ya entrenado y aceptado (`modelos_congelados.pkl`, el mismo del Notebook 4) a los pigmentos del archivo `Pigmentos_Consolidado_por_conectividad_con_descriptores.csv`, que sale del cuaderno de depuración (`Depuracion_Consolidado_Estereoquimica.ipynb`, secciones 1 a 14). Para cada estructura guarda la probabilidad de ser soluble, la clase predicha y dos avisos de confianza.
# 
# ## Qué cambia respecto al Notebook 4
# - **La entrada es otra.** Cada fila es una estructura plana (misma conectividad y misma carga, sin estereoquímica) y no un SMILES de la base unificada. Los estereoisómeros ya vienen juntos en una sola fila, porque los 7 descriptores son iguales para todos ellos.
# - **Se recupera la estereoquímica.** La sección 11 devuelve, para cada compuesto del top, los SMILES con estereoquímica de todos sus estereoisómeros, listos para buscarlos en PubChem, COCONUT o ChEBI.
# - **Se excluyen dos grupos de la entrada y se anota en un registro:** los que ya tienen logS en `Pigmentos_curados.csv` (no tiene sentido predecirlos) y las familias con las que el modelo nunca se validó (clorofilas y betalaínas), salvo que lo cambies en la configuración.
# 
# ## Qué hace este cuaderno
# 1. Carga el modelo congelado y comprueba que es el correcto.
# 2. **Verifica que reproduce el resultado del informe** (AP 0,715 y AUC 0,775 en el conjunto de prueba). Si no coincide, se detiene.
# 3. Carga los candidatos y comprueba que están completos.
# 4. Predice: probabilidad de ser soluble y clase (soluble si `probabilidad >= umbral`).
# 5. Añade dos avisos de confianza: si los descriptores caen dentro del rango del entrenamiento y qué tan parecido es cada compuesto a los 154 pigmentos de entrenamiento.
# 6. Resume por familia, dibuja las figuras, saca el top por familia con sus estereoisómeros y guarda todo.
# 
# ## Qué NO hace
# - **No reentrena ni modifica el modelo.**
# - **No usa `Familia` como entrada**: el modelo recibe solo los 7 descriptores.
# - **No modifica ningún archivo de entrada.** Escribe solo en la carpeta nueva `resultados_prediccion_consolidado/`.
# 
# ## Carpetas y archivos
# Este cuaderno debe estar en la carpeta `V3/`, junto a los demás. Lee:
# 
# | Archivo | Para qué |
# | --- | --- |
# | `Depuracion_Pigmentos/resultados_depuracion_estereo/Pigmentos_Consolidado_por_conectividad_con_descriptores.csv` | Las estructuras a clasificar |
# | `Depuracion_Pigmentos/resultados_depuracion_estereo/Pigmentos_Consolidado_depurado.csv` | Los SMILES con estereoquímica de cada estereoisómero (sección 11) |
# | `Depuracion_Pigmentos/resultados_depuracion_estereo/descriptores_variantes_distintas.csv` | Opcional: lista de estructuras con variantes de descriptores distintos |
# | `resultados_clasificacion_parte1/modelos_congelados.pkl` | El modelo CatBoost entrenado |
# | `Pigmentos_train.csv` | Los 154 pigmentos de entrenamiento |
# | `Pigmentos_test.csv` | Los 66 pigmentos de prueba (solo para verificar el modelo) |
# | `Pigmentos_curados.csv` | Los 220 pigmentos con logS |

# ## 0. Preparación del entorno
# 
# **Qué hace.** Importa las bibliotecas y muestra sus versiones. El modelo se entrenó con *scikit-learn 1.7.2* y *CatBoost 1.2.10*.
# 
# **Qué esperar.** Una lista de versiones. Si CatBoost es de otra versión, aparece un aviso (no es un error, pero conviene usar la misma).

# In[3]:


import os, sys, platform, pickle, warnings, hashlib, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn, catboost
from sklearn.metrics import average_precision_score, roc_auc_score
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
import rdkit
from IPython.display import display

RDLogger.DisableLog('rdApp.*')
# Los avisos de versión de scikit-learn al abrir el .pkl se silencian: las versiones se comprueban a mano en la sección 2.
warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)

print('Python      ', platform.python_version())
print('numpy       ', np.__version__)
print('pandas      ', pd.__version__)
print('scikit-learn', sklearn.__version__, '(entrenamiento: 1.7.2)')
print('catboost    ', catboost.__version__, '(entrenamiento: 1.2.10)')
print('rdkit       ', rdkit.__version__)
print('Carpeta de trabajo:', Path.cwd())

# ## 1. Configuración (única celda que conviene editar)
# 
# **Qué hace.** Define las rutas y los parámetros. Las rutas son relativas a `V3/`, y el cuaderno la busca solo: prueba la carpeta actual, sus carpetas superiores y `V3_ABSOLUTA`, y se queda con la primera donde estén los seis archivos de entrada.
# 
# **Interruptores**
# - `INCLUIR_OTRAS_FAMILIAS = False`: solo se predicen flavonoides, quinonas y carotenoides, las tres familias con las que se entrenó y validó el modelo. Si lo pones en `True`, también se predicen las demás (clorofilas, betalaínas), pero esas predicciones no tienen ninguna validación.
# - `N_TOP = 5`: cuántos compuestos mostrar por familia en la sección 11.
# 
# **Parámetros de los avisos de confianza**
# - `PERCENTIL_SIM = 5`: la similitud mínima (`SIM_MINIMA`) **no se fija a mano, se calcula con los datos** en la sección 6.2. Es el percentil 5 de la similitud que cada pigmento de entrenamiento tiene con su vecino más cercano dentro del propio entrenamiento. La lógica es la del método de percentil de Sahigara *et al.* (2012, *Molecules* 17:4791-4810), adaptada a similitud con el vecino más cercano.
# - El **rango** de cada descriptor es el mínimo y el máximo observados en los 154 pigmentos de entrenamiento.

# In[4]:


V3_ABSOLUTA = Path('/home/jose-angel-hernandez/Tesis/JAHM/clasificacion/V3')   # se usa si el cuaderno no está en V3/

CARPETA_DEP   = Path('Depuracion_Pigmentos/resultados_depuracion_estereo')
RUTA_ENTRADA_REL = CARPETA_DEP / 'Pigmentos_Consolidado_por_conectividad_con_descriptores.csv'
RUTA_MAESTRO_REL = CARPETA_DEP / 'Pigmentos_Consolidado_depurado.csv'
RUTA_AVISO_REL   = CARPETA_DEP / 'descriptores_variantes_distintas.csv'      # opcional
RUTA_MODELO_REL  = Path('resultados_clasificacion_parte1/modelos_congelados.pkl')
RUTA_TRAIN_REL   = Path('Pigmentos_train.csv')
RUTA_TEST_REL    = Path('Pigmentos_test.csv')
RUTA_CURADOS_REL = Path('Pigmentos_curados.csv')
OUT_NOMBRE       = 'resultados_prediccion_consolidado'

NOMBRE_MODELO = 'CatBoost'
FEATS = ['MolLogP', 'MolWt', 'TPSA', 'NumHDonors', 'NumRotatableBonds', 'AromaticProportion', 'FractionCSP3']
FAMS  = ['Flavonoides', 'Quinonas', 'Carotenoides']      # familias con las que se entrenó y validó el modelo
INCLUIR_OTRAS_FAMILIAS = False
N_TOP = 15
UMBRAL_LOGS = -4.0          # logS >= -4 -> soluble (clase positiva = 1)
PERCENTIL_SIM = 5           # percentil de la similitud entre los pigmentos de entrenamiento que define SIM_MINIMA (sección 6.2)
AP_ESPERADO, AUC_ESPERADO = 0.715, 0.775   # valores del informe en el conjunto de prueba

requeridos = [RUTA_ENTRADA_REL, RUTA_MAESTRO_REL, RUTA_MODELO_REL, RUTA_TRAIN_REL, RUTA_TEST_REL, RUTA_CURADOS_REL]
def faltan_en(carpeta): return [str(r) for r in requeridos if not (carpeta / r).exists()]

candidatas = [Path.cwd(), *Path.cwd().parents, V3_ABSOLUTA]
V3 = next((c for c in candidatas if not faltan_en(c)), None)
if V3 is None:
    parcial = next((c for c in candidatas if (c / RUTA_MODELO_REL).exists()), V3_ABSOLUTA)
    raise AssertionError('No se encontraron los seis archivos de entrada en una misma carpeta. Carpetas probadas: '
                         + ', '.join(str(c) for c in candidatas) + '. En ' + str(parcial) + ' faltan: ' + '; '.join(faltan_en(parcial)))

RUTA_ENTRADA, RUTA_MAESTRO, RUTA_AVISO = V3 / RUTA_ENTRADA_REL, V3 / RUTA_MAESTRO_REL, V3 / RUTA_AVISO_REL
RUTA_MODELO, RUTA_TRAIN, RUTA_TEST, RUTA_CURADOS = V3 / RUTA_MODELO_REL, V3 / RUTA_TRAIN_REL, V3 / RUTA_TEST_REL, V3 / RUTA_CURADOS_REL
OUT_DIR = V3 / OUT_NOMBRE
OUT_DIR.mkdir(exist_ok=True)
print('OK: están los 6 archivos de entrada en', V3)
print('Resultados en:', OUT_DIR)

# ## 2. Cargar el modelo congelado y comprobar que es el correcto
# 
# **Qué hace.** Abre `modelos_congelados.pkl`, toma el CatBoost y comprueba por código que:
# - usa exactamente los 7 descriptores esperados y en el mismo orden;
# - se entrenó con los mismos pigmentos que hay en `Pigmentos_train.csv`.
# 
# Muestra además los hiperparámetros y el umbral de clasificación.
# 
# **Qué esperar.** `OK` en cada comprobación y el umbral **0,298**.

# In[5]:


with open(RUTA_MODELO, 'rb') as f:
    PKL = pickle.load(f)

assert NOMBRE_MODELO in PKL['modelos'], f"No hay '{NOMBRE_MODELO}' en el archivo del modelo"
M = PKL['modelos'][NOMBRE_MODELO]
modelo, UMBRAL, COLS = M['modelo'], float(M['thr']), list(M['cols'])

assert list(PKL['features']) == FEATS, f"El orden de descriptores del modelo es {PKL['features']}"
assert COLS == list(range(len(FEATS))), f'El modelo usa columnas distintas a las 7 esperadas: {COLS}'
print('OK: el modelo usa los 7 descriptores, en este orden:', FEATS)

train = pd.read_csv(RUTA_TRAIN); test = pd.read_csv(RUTA_TEST); curados = pd.read_csv(RUTA_CURADOS)
assert set(train['ID']) == set(PKL['ids_entrenamiento']), 'Pigmentos_train.csv no coincide con los pigmentos con que se entrenó el modelo'
print(f'OK: los {len(train)} pigmentos de Pigmentos_train.csv son exactamente los del entrenamiento del modelo.')
assert not set(train['ID']) & set(test['ID']), 'Hay pigmentos en entrenamiento y prueba a la vez'
print('OK: ningún pigmento está a la vez en entrenamiento y prueba.')

v = PKL['versiones']
if catboost.__version__ != v['catboost']:
    print(f"AVISO: CatBoost {catboost.__version__} (entrenamiento {v['catboost']}). Conviene usar la misma versión.")

print('\nHiperparámetros del CatBoost final:')
for k, x in M['params'].items():
    print('  ', k, '=', round(x, 5) if isinstance(x, float) else x)
print(f'Umbral de clasificación: {UMBRAL:.4f}  (soluble si probabilidad >= umbral; logS >= {UMBRAL_LOGS})')

# ## 3. Verificación: ¿el modelo reproduce el resultado del informe?
# 
# **Qué hace.** Aplica el modelo a los 66 pigmentos de `Pigmentos_test.csv` y compara el AP y el AUC con los del informe (AP 0,715; AUC 0,775). **Si no coinciden, el cuaderno se detiene**, porque significaría que el modelo o el entorno no son los mismos.
# 
# **Qué esperar.** `OK` y los mismos valores del informe.

# In[6]:


assert test[FEATS].notna().all().all(), 'Hay descriptores sin valor en Pigmentos_test.csv'
p_test = modelo.predict_proba(test[FEATS].to_numpy(float))[:, 1]
y_test = test['soluble'].to_numpy(int)
ap, auc = average_precision_score(y_test, p_test), roc_auc_score(y_test, p_test)
exac = ((p_test >= UMBRAL).astype(int) == y_test).mean()
print(f'Conjunto de prueba (n={len(y_test)}, {y_test.sum()} solubles):  AP = {ap:.3f}   AUC = {auc:.3f}   exactitud con el umbral = {exac:.3f}')
assert round(ap, 3) == AP_ESPERADO and round(auc, 3) == AUC_ESPERADO, (
    f'NO coincide con el informe (AP {AP_ESPERADO}, AUC {AUC_ESPERADO}). Revisa versiones y archivos antes de continuar.')
print(f'OK: coincide con el informe (AP {AP_ESPERADO}, AUC {AUC_ESPERADO}). El modelo es el correcto.')

# ## 4. Cargar los candidatos
# 
# **Qué hace.** Lee `Pigmentos_Consolidado_por_conectividad_con_descriptores.csv` y comprueba que:
# - están las columnas de identificación y los 7 descriptores;
# - no hay valores nulos ni infinitos;
# - no hay estructuras repetidas (`InChIKey_plano` + `Familia`).
# 
# Después separa lo que **no se va a predecir** y lo guarda en `candidatos_excluidos_registro.csv`:
# - **`tiene_logS_en_pigmentos_curados`**: estructuras cuya conectividad (primeros 14 caracteres del InChIKey) coincide con alguno de los 220 pigmentos curados. Ya tienen logS medido, y las del entrenamiento además harían trampa al predecirlas.
# - **`familia_fuera_del_modelo`**: familias que no son flavonoides, quinonas ni carotenoides (salvo que actives `INCLUIR_OTRAS_FAMILIAS`).
# 
# **Qué esperar.** Un conteo de lo que entra y de lo que se excluye por cada motivo. En la prueba con el archivo real, el consolidado trae 58.703 estructuras: 48.292 flavonoides, 6.522 quinonas, 1.214 carotenoides, 2.617 clorofilas y 58 betalaínas.

# In[7]:


cand0 = pd.read_csv(RUTA_ENTRADA)
cols_necesarias = ['conn', 'Familia', 'InChIKey_plano', 'SMILES_plano', 'n_variantes', 'n_con_estereo', 'InChIKeys_variantes'] + FEATS
assert not [c for c in cols_necesarias if c not in cand0.columns], f'Faltan columnas: {[c for c in cols_necesarias if c not in cand0.columns]}'
assert cand0[cols_necesarias].notna().all().all(), 'Hay valores nulos'
assert np.isfinite(cand0[FEATS].to_numpy(float)).all(), 'Hay valores infinitos en los descriptores'
assert not cand0.duplicated(['InChIKey_plano', 'Familia']).any(), 'Hay estructuras repetidas (InChIKey_plano + Familia)'
assert (cand0['conn'] == cand0['InChIKey_plano'].str[:14]).all(), 'La columna conn no coincide con InChIKey_plano'
print(f'Se leyeron {len(cand0):,} estructuras planas.')
display(cand0['Familia'].value_counts().rename('estructuras').to_frame())

otras = sorted(set(cand0['Familia']) - set(FAMS))
FAMS_USADAS = FAMS + otras if INCLUIR_OTRAS_FAMILIAS else list(FAMS)

conn_curados = set(curados['InChIKey'].str[:14])
ya_curado   = cand0['conn'].isin(conn_curados)
fuera_fam   = ~cand0['Familia'].isin(FAMS_USADAS)
motivo = np.select([ya_curado, fuera_fam], ['tiene_logS_en_pigmentos_curados', 'familia_fuera_del_modelo'], default='')

excluidos = cand0[motivo != ''].assign(motivo_exclusion=motivo[motivo != ''])
cand = cand0[motivo == ''].reset_index(drop=True)
excluidos.drop(columns=['conn']).to_csv(OUT_DIR / 'candidatos_excluidos_registro.csv', index=False)

assert len(cand) + len(excluidos) == len(cand0), 'No cuadran las filas incluidas y excluidas'
assert set(FAMS) <= set(cand['Familia']), 'Falta alguna de las tres familias entre los candidatos'
print(f'\nEntran a la predicción: {len(cand):,} | excluidos: {len(excluidos):,}')
if len(excluidos):
    display(excluidos.groupby(['motivo_exclusion', 'Familia']).size().rename('estructuras').to_frame())
print(f"SMILES_plano repetidos entre estructuras distintas (solo informativo): {int(cand['SMILES_plano'].duplicated().sum())}")
print('Guardado el registro de excluidos en', OUT_DIR / 'candidatos_excluidos_registro.csv')

# ## 5. Predicción
# 
# **Qué hace.** Aplica el modelo a los 7 descriptores de cada estructura (en el orden del entrenamiento). Para cada una guarda:
# - `prob_soluble`: probabilidad de ser soluble que da el modelo (entre 0 y 1);
# - `clase_predicha`: 1 si `prob_soluble >= umbral`, 0 si no;
# - `prediccion`: la misma clase en texto (`soluble` / `insoluble`).
# 
# **Importante.** La probabilidad sirve para **ordenar** los compuestos. No se calibró, así que no debe leerse como una probabilidad real de que el compuesto sea soluble.
# 
# Como los 7 descriptores no cambian con la estereoquímica, todos los estereoisómeros de una estructura reciben la misma predicción. Por eso hay una sola fila por estructura.

# In[8]:


X = cand[FEATS].to_numpy(float)
prob = modelo.predict_proba(X)[:, 1]
res = cand.copy()
res['prob_soluble']   = prob.round(4)
res['clase_predicha'] = (prob >= UMBRAL).astype(int)
res['prediccion']     = np.where(res['clase_predicha'] == 1, 'soluble', 'insoluble')

# Estructuras cuyos estereoisómeros/tautómeros no comparten los 7 descriptores (lista opcional del cuaderno de depuración)
res['descriptores_variantes_distintas'] = False
if RUTA_AVISO.exists():
    t = pd.read_csv(RUTA_AVISO)
    llave_aviso = res['conn'] + '-' + res['InChIKey_plano'].str[-1] + '|' + res['Familia']
    res['descriptores_variantes_distintas'] = llave_aviso.isin(set(t['estructura_plana']))
    print(f"Estructuras con variantes de descriptores distintos (solo aviso): {int(res['descriptores_variantes_distintas'].sum())}")
else:
    print('No se encontró descriptores_variantes_distintas.csv: la columna descriptores_variantes_distintas queda en False.')

print(f'Predicciones: {len(res):,} | solubles: {int(res.clase_predicha.sum()):,} ({100 * res.clase_predicha.mean():.1f} %) | insolubles: {int((1 - res.clase_predicha).sum()):,}')
print(f'Probabilidad: mínima {prob.min():.3f} | mediana {np.median(prob):.3f} | máxima {prob.max():.3f}')

# ## 6. Avisos de confianza
# 
# El modelo aprendió de solo 154 pigmentos. Para cualquier molécula devuelve una probabilidad, pero será menos fiable si la molécula se parece poco a lo que el modelo conoció. Se añaden dos avisos, ambos calculados **contra los 154 pigmentos de entrenamiento** (los de prueba no entran, porque el modelo no aprendió de ellos).
# 
# **Aviso 1 — rango de los descriptores.** Para cada descriptor se cuenta si el valor del compuesto cae fuera del mínimo–máximo de los 154. Resultado: `n_descriptores_fuera_rango` (0 a 7) y `dentro_rango_descriptores` (`True` si ninguno cae fuera).
# 
# **Aviso 2 — similitud estructural.** Similitud de Tanimoto máxima (huella de Morgan, radio 2, 2048 bits) entre el compuesto y los 154 de entrenamiento: `sim_max_entrenamiento` (0 a 1) y `ID_mas_similar` (el pigmento de entrenamiento más parecido). La huella se calcula desde `SMILES_plano`, igual que los SMILES planos del entrenamiento.
# 
# **Resultado combinado — `dominio_aplicabilidad`:** `dentro` si el compuesto cumple las dos condiciones (descriptores en rango y similitud ≥ `SIM_MINIMA`); `fuera` en otro caso. El umbral `SIM_MINIMA` se calcula con los datos en la sección 6.2. Una predicción `dentro` no es necesariamente correcta, solo está más cerca de lo que el modelo conoció.
# 
# ### 6.1 Comprobación del cálculo de similitud
# Antes de usarlo, se recalcula la similitud de los 66 pigmentos de prueba con el entrenamiento y se compara con la columna `max_sim_a_entrenamiento` que ya traía `Pigmentos_test.csv`. Deben coincidir.

# In[9]:


gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def huellas(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        assert m is not None, f'SMILES no válido: {s}'
        out.append(gen.GetFingerprint(m))
    return out

fp_train = huellas(train['SMILES'])
sim_test = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fp_train)) for f in huellas(test['SMILES'])])
dif = np.abs(sim_test - test['max_sim_a_entrenamiento'].to_numpy()).max()
print(f'Diferencia máxima con la columna max_sim_a_entrenamiento de Pigmentos_test.csv: {dif:.4f}')
assert dif < 1e-3, 'El cálculo de similitud no coincide con el del proyecto'
print('OK: el cálculo de similitud reproduce el del proyecto.')

# ### 6.2 Umbral de similitud calculado con los datos de entrenamiento
# Para cada uno de los 154 pigmentos de entrenamiento se calcula su similitud con el vecino más cercano **dentro del entrenamiento** (sin contarse a sí mismo). `SIM_MINIMA` es el percentil `PERCENTIL_SIM` de esa distribución. Después se muestra, solo como información, cómo se ve ese umbral frente a los 66 pigmentos de prueba (que no participan en el cálculo).
# 
# **Qué esperar.** Una tabla de percentiles y el valor de `SIM_MINIMA` (alrededor de 0,25).

# In[10]:


nn_train = np.array([sorted(DataStructs.BulkTanimotoSimilarity(f, fp_train), reverse=True)[1] for f in fp_train])  # [0] es él mismo (similitud 1)
SIM_MINIMA = float(np.percentile(nn_train, PERCENTIL_SIM))
pct = pd.DataFrame({'percentil': [5, 10, 25, 50, 75], 'similitud_vecino_mas_cercano': np.percentile(nn_train, [5, 10, 25, 50, 75]).round(3)})
display(pct.set_index('percentil'))
print(f'SIM_MINIMA = percentil {PERCENTIL_SIM} = {SIM_MINIMA:.3f}')
print(f'Información: pigmentos de PRUEBA con similitud < SIM_MINIMA respecto al entrenamiento: {int((sim_test < SIM_MINIMA).sum())} de {len(sim_test)} '
      f'(similitud mínima en la prueba: {sim_test.min():.3f}). El comportamiento del modelo con similitudes por debajo de la mínima observada en la prueba no se ha evaluado.')

# ### 6.3 Aviso 1: rango de los descriptores

# In[11]:


rng = pd.DataFrame({'min_entrenamiento': train[FEATS].min(), 'max_entrenamiento': train[FEATS].max()})
fuera = pd.DataFrame({f: (cand[f] < rng.loc[f, 'min_entrenamiento']) | (cand[f] > rng.loc[f, 'max_entrenamiento']) for f in FEATS})
res['n_descriptores_fuera_rango'] = fuera.sum(axis=1).astype(int)
res['dentro_rango_descriptores']  = res['n_descriptores_fuera_rango'] == 0
rng['compuestos_fuera'] = fuera.sum(); rng['% fuera'] = (100 * fuera.mean()).round(1)
display(rng.round(3))
print(f"Dentro del rango en los 7 descriptores: {int(res['dentro_rango_descriptores'].sum()):,} de {len(res):,} ({100 * res['dentro_rango_descriptores'].mean():.1f} %)")

# ### 6.4 Aviso 2: similitud con el entrenamiento
# Este paso calcula la huella de cada estructura y la compara con los 154 de entrenamiento. Con unas 56.000 estructuras tarda uno o dos minutos.

# In[12]:


fp_cand = huellas(cand['SMILES_plano'])
ids_train = train['ID'].to_numpy()
sim_max, mas_parecido = np.empty(len(fp_cand)), np.empty(len(fp_cand), dtype=object)
for i, f in enumerate(fp_cand):
    s = np.array(DataStructs.BulkTanimotoSimilarity(f, fp_train))
    j = int(s.argmax()); sim_max[i], mas_parecido[i] = s[j], ids_train[j]
res['sim_max_entrenamiento'] = sim_max.round(3)
res['ID_mas_similar'] = mas_parecido
print(f'Similitud máxima con el entrenamiento: mediana {np.median(sim_max):.3f} | mínima {sim_max.min():.3f} | máxima {sim_max.max():.3f}')
print(f'Compuestos con similitud < {SIM_MINIMA:.3f}: {int((sim_max < SIM_MINIMA).sum()):,} ({100 * (sim_max < SIM_MINIMA).mean():.1f} %)')

# ### 6.5 Resultado combinado

# In[13]:


res['dominio_aplicabilidad'] = np.where(res['dentro_rango_descriptores'] & (res['sim_max_entrenamiento'] >= SIM_MINIMA), 'dentro', 'fuera')
print(res['dominio_aplicabilidad'].value_counts().to_string())
print(f"\n% dentro del dominio: {100 * (res['dominio_aplicabilidad'] == 'dentro').mean():.1f} %")

# ## 7. Resumen por familia
# 
# **Qué hace.** Cuenta cuántas estructuras de cada familia se predicen solubles e insolubles, y cuántas están dentro del dominio de aplicabilidad.
# 
# **Cómo leerlo.** Las predicciones de flavonoides (la familia más numerosa) son las menos fiables: en la validación anidada el modelo estuvo cerca del azar en esa familia (AUC 0,547), mientras que en quinonas fue mucho mejor (AUC 0,82). Esas cifras vienen de la Parte 1 y no se recalculan aquí.

# In[14]:


def resumen(d):
    g = d.groupby('Familia')
    t = pd.DataFrame({
        'estructuras': g.size(),
        'solubles': g['clase_predicha'].sum().astype(int),
        '% solubles': (100 * g['clase_predicha'].mean()).round(1),
        'prob_mediana': g['prob_soluble'].median().round(3),
        'dentro_dominio': g['dominio_aplicabilidad'].apply(lambda s: int((s == 'dentro').sum())),
        '% dentro_dominio': g['dominio_aplicabilidad'].apply(lambda s: round(100 * (s == 'dentro').mean(), 1)),
        'sim_mediana': g['sim_max_entrenamiento'].median().round(3)}).reindex(FAMS_USADAS)
    t.loc['Total'] = [len(d), int(d['clase_predicha'].sum()), round(100 * d['clase_predicha'].mean(), 1), round(d['prob_soluble'].median(), 3),
                      int((d['dominio_aplicabilidad'] == 'dentro').sum()), round(100 * (d['dominio_aplicabilidad'] == 'dentro').mean(), 1),
                      round(d['sim_max_entrenamiento'].median(), 3)]
    t = t.dropna(how='all')
    for c in ['estructuras', 'solubles', 'dentro_dominio']: t[c] = t[c].astype(int)
    return t
RES_FAM = resumen(res)
print('Todas las estructuras:'); display(RES_FAM)
print('Solo las que están dentro del dominio de aplicabilidad:'); display(resumen(res[res['dominio_aplicabilidad'] == 'dentro']))

# ## 8. Figuras
# 
# **Qué hace.** (a) Distribución de la probabilidad de ser soluble en cada familia, con el umbral marcado. (b) Distribución de la similitud con el entrenamiento, con la línea de `SIM_MINIMA`. Se guardan en PNG.

# In[15]:


paleta = ['#4C78A8', '#E45756', '#54A24B', '#F58518', '#B279A2']
colores = {fam: paleta[i % len(paleta)] for i, fam in enumerate(FAMS_USADAS)}
fig, axs = plt.subplots(1, len(FAMS_USADAS), figsize=(3.7 * len(FAMS_USADAS), 3.4), squeeze=False)
axs = axs[0]
for ax, fam in zip(axs, FAMS_USADAS):
    d = res.loc[res.Familia == fam, 'prob_soluble']
    ax.hist(d, bins=40, range=(0, 1), color=colores[fam], alpha=.85)
    ax.axvline(UMBRAL, color='k', ls='--', lw=1.2, label=f'umbral {UMBRAL:.3f}')
    ax.set_title(f'{fam} (n={len(d):,})', fontsize=10); ax.set_xlabel('Probabilidad de ser soluble')
axs[0].set_ylabel('Estructuras'); axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT_DIR / 'figura_probabilidad_por_familia.png', dpi=200, bbox_inches='tight'); plt.show()

fig, ax = plt.subplots(figsize=(6.2, 3.6))
for fam in FAMS_USADAS:
    ax.hist(res.loc[res.Familia == fam, 'sim_max_entrenamiento'], bins=40, range=(0, 1), alpha=.6, color=colores[fam], label=fam)
ax.axvline(SIM_MINIMA, color='k', ls='--', lw=1.2, label=f'SIM_MINIMA = {SIM_MINIMA:.3f}')
ax.set_xlabel('Similitud de Tanimoto máxima con los 154 de entrenamiento'); ax.set_ylabel('Estructuras'); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT_DIR / 'figura_similitud_entrenamiento.png', dpi=200, bbox_inches='tight'); plt.show()

# ## 9. Comprobaciones finales y guardado
# 
# **Qué hace.** Antes de guardar comprueba que: el número de filas no cambió, los identificadores (`InChIKey_plano`, `SMILES_plano`, `Familia`) y los descriptores son idénticos a los de la entrada, las probabilidades están entre 0 y 1 y no hay nulos. Después guarda:
# 
# - `Pigmentos_predicciones_CatBoost_consolidado.csv`: una fila por estructura plana, con todas las columnas;
# - `resumen_prediccion_por_familia.csv`;
# - `candidatos_excluidos_registro.csv` (ya guardado en la sección 4);
# - `entorno.txt`: versiones, umbral y huellas de los archivos, para poder reproducir la corrida.

# In[16]:


assert len(res) == len(cand), 'Cambió el número de filas'
for c in ['InChIKey_plano', 'SMILES_plano', 'Familia', 'InChIKeys_variantes'] + FEATS:
    assert (res[c].to_numpy() == cand[c].to_numpy()).all(), f'La columna {c} cambió respecto a la entrada'
assert res['prob_soluble'].between(0, 1).all(), 'Hay probabilidades fuera de [0, 1]'
assert set(res['clase_predicha'].unique()) <= {0, 1}
assert ((res['prob_soluble'] >= UMBRAL).astype(int) == res['clase_predicha']).mean() > 0.999, 'La clase no es coherente con el umbral'

orden = ['InChIKey_plano', 'SMILES_plano', 'Familia', 'n_variantes', 'n_con_estereo', 'InChIKeys_variantes'] + FEATS + [
         'prob_soluble', 'clase_predicha', 'prediccion', 'n_descriptores_fuera_rango', 'dentro_rango_descriptores',
         'sim_max_entrenamiento', 'ID_mas_similar', 'dominio_aplicabilidad', 'descriptores_variantes_distintas']
assert res[orden].isna().sum().sum() == 0, 'Hay valores nulos'
print('OK: filas, identificadores y descriptores intactos; probabilidades válidas; sin nulos.')

res[orden].to_csv(OUT_DIR / 'Pigmentos_predicciones_CatBoost_consolidado.csv', index=False)
RES_FAM.to_csv(OUT_DIR / 'resumen_prediccion_por_familia.csv')

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
with open(OUT_DIR / 'entorno.txt', 'w', encoding='utf-8') as f:
    f.write(f'Fecha: {datetime.datetime.now():%Y-%m-%d %H:%M}\n')
    f.write(f'python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | scikit-learn {sklearn.__version__} | catboost {catboost.__version__} | rdkit {rdkit.__version__}\n')
    f.write(f'Modelo: {NOMBRE_MODELO} | umbral {UMBRAL:.4f} | hiperparámetros {M["params"]}\n')
    f.write(f'Verificación en prueba: AP {ap:.3f} | AUC {auc:.3f}\n')
    f.write(f'SIM_MINIMA {SIM_MINIMA:.3f} (percentil {PERCENTIL_SIM} de la similitud entre pigmentos de entrenamiento) | huella Morgan radio 2, 2048 bits | referencia: {len(train)} pigmentos de entrenamiento\n')
    f.write(f'Familias predichas: {FAMS_USADAS} | entran {len(cand)} estructuras | excluidas {len(excluidos)}\n')
    for p in (RUTA_ENTRADA, RUTA_MAESTRO, RUTA_MODELO, RUTA_TRAIN, RUTA_TEST, RUTA_CURADOS):
        f.write(f'{p}: sha256 {sha(p)}\n')
print('Guardado en', OUT_DIR); print(*sorted(p.name for p in OUT_DIR.iterdir()), sep='\n  ')

# ## 10. Cómo usar y cómo leer el resultado
# 
# **Para filtrar candidatos** con el archivo `Pigmentos_predicciones_CatBoost_consolidado.csv`, por ejemplo:
# ```python
# r = pd.read_csv('resultados_prediccion_consolidado/Pigmentos_predicciones_CatBoost_consolidado.csv')
# top = r[(r.dominio_aplicabilidad == 'dentro') & (r.Familia == 'Quinonas')].sort_values('prob_soluble', ascending=False)
# ```
# 
# **Para buscar una molécula en una base de datos** (PubChem, COCONUT, ChEBI), no uses `SMILES_plano`: usa el archivo de la sección 11, que trae los SMILES con estereoquímica de todos sus estereoisómeros.
# 
# **Cómo interpretar las columnas**
# | Columna | Significado |
# | --- | --- |
# | `InChIKey_plano` / `SMILES_plano` | La estructura sin estereoquímica (con su carga). Una fila agrupa a todos sus estereoisómeros. |
# | `n_variantes` / `n_con_estereo` | Cuántos compuestos del consolidado depurado se agrupan en esa fila, y cuántos tienen estereoquímica definida. |
# | `InChIKeys_variantes` | Los InChIKey completos de esos compuestos, separados por `;`. |
# | `prob_soluble` | Probabilidad que da el modelo de que logS ≥ −4. Sirve para ordenar; no está calibrada. |
# | `clase_predicha` / `prediccion` | 1 / `soluble` si `prob_soluble` ≥ 0,298. |
# | `n_descriptores_fuera_rango` | Cuántos de los 7 descriptores caen fuera del rango del entrenamiento. |
# | `sim_max_entrenamiento` | Parecido (Tanimoto, 0 a 1) con el pigmento de entrenamiento más cercano. |
# | `dominio_aplicabilidad` | `dentro` si los descriptores están en rango y la similitud ≥ `SIM_MINIMA`; `fuera` si no. |
# | `descriptores_variantes_distintas` | `True` si las variantes de esa estructura no comparten los 7 descriptores (tautómeros dibujados distinto). La predicción usa los de una sola variante. |
# 
# **Limitaciones que deben acompañar cualquier uso de estos resultados**
# - Es un **cribado computacional**: las predicciones no están validadas experimentalmente fuera de los 66 pigmentos de prueba.
# - El modelo se entrenó con **solo 154 pigmentos**. Muchos candidatos son estructuralmente lejanos a ellos; en esos casos la predicción es una extrapolación.
# - En **flavonoides** (la familia más numerosa) el rendimiento en validación anidada fue cercano al azar (AUC 0,547).
# - El umbral (0,298) es bajo, por lo que el modelo tiende a clasificar muchos compuestos como solubles. Conviene ordenar por `prob_soluble` en vez de apoyarse solo en la clase.
# - Los avisos de confianza indican cercanía a lo conocido, no que la predicción sea correcta.
# - Los 7 descriptores no distinguen estereoisómeros: el modelo no puede decir cuál de ellos es más soluble.

# ## 11. Los mejores clasificados por familia
# 
# **Qué hace.** Toma las estructuras que el modelo predice **solubles** y que están **dentro del dominio de aplicabilidad**, y en cada familia las ordena de mayor a menor `prob_soluble`. Muestra las primeras `N_TOP` y guarda el ranking completo.
# 
# **Qué significa "mejor clasificado".** Es la estructura con la probabilidad más alta de ser soluble según el modelo. Mide qué tan segura está la predicción, **no si es correcta**.
# 
# **Cómo leer las columnas.**
# - `posicion_en_familia`: lugar dentro de su familia (1 es la probabilidad más alta; si hay empate, va primero el más parecido al entrenamiento).
# - `prob_soluble`: probabilidad del modelo. Sirve para ordenar; no está calibrada. No se debe comparar entre familias.
# - `n_variantes`: cuántos estereoisómeros del consolidado tiene esa estructura (se listan en la sección 11.1).
# - `sim_max_entrenamiento` e `ID_mas_similar`: parecido con el pigmento de entrenamiento más cercano y cuál es.
# - `logS_vecino_entrenamiento`: logS experimental de ese pigmento de entrenamiento. Es solo una referencia.
# 
# **Qué esperar.** Tres tablas de 5 estructuras y dos archivos nuevos: `top_por_familia.csv` y `ranking_solubles_dentro_dominio.csv`.
# 
# **Límites.** Las cifras de validación vienen de 154 y 66 pigmentos, así que son orientativas. La etiqueta de familia viene de la base original y no se verificó químicamente: conviene revisar a mano los compuestos del ranking antes de usarlos.

# In[17]:


ref = train.set_index('ID')

# 1) solo los predichos solubles que están dentro del dominio de aplicabilidad
solubles = res[(res['prediccion'] == 'soluble') & (res['dominio_aplicabilidad'] == 'dentro')].copy()

# 2) logS del pigmento de entrenamiento más parecido (referencia)
solubles['logS_vecino_entrenamiento'] = solubles['ID_mas_similar'].map(ref['logS']).round(2)

# 3) posición dentro de cada familia, de mayor a menor probabilidad (empate: primero el más parecido al entrenamiento; luego InChIKey)
solubles = solubles.sort_values(['Familia', 'prob_soluble', 'sim_max_entrenamiento', 'InChIKey_plano'], ascending=[True, False, False, True])
solubles['posicion_en_familia'] = solubles.groupby('Familia').cumcount() + 1

columnas = ['Familia', 'posicion_en_familia', 'InChIKey_plano', 'SMILES_plano', 'n_variantes', 'n_con_estereo', 'InChIKeys_variantes',
            'prob_soluble', 'sim_max_entrenamiento', 'ID_mas_similar', 'logS_vecino_entrenamiento', 'descriptores_variantes_distintas'] + FEATS
ranking = solubles[columnas]
top = ranking[ranking['posicion_en_familia'] <= N_TOP].copy()
top['Familia'] = pd.Categorical(top['Familia'], categories=FAMS_USADAS, ordered=True)
top = top.sort_values(['Familia', 'posicion_en_familia']).reset_index(drop=True)

# 4) comprobaciones
cuenta = top.groupby('Familia', observed=True).size()
for fam in FAMS_USADAS:
    if cuenta.get(fam, 0) < N_TOP:
        print(f'AVISO: {fam} tiene solo {int(cuenta.get(fam, 0))} compuestos que cumplen las condiciones (se pedían {N_TOP}).')
assert (top['prob_soluble'] >= UMBRAL).all(), 'Hay compuestos por debajo del umbral'

# 5) guardar y mostrar
top.to_csv(OUT_DIR / 'top_por_familia.csv', index=False)
ranking.to_csv(OUT_DIR / 'ranking_solubles_dentro_dominio.csv', index=False)
print('Estructuras predichas solubles y dentro del dominio, por familia:')
print(solubles['Familia'].value_counts().reindex(FAMS_USADAS).to_string(), '\n')
cols_vista = ['posicion_en_familia', 'InChIKey_plano', 'SMILES_plano', 'n_variantes', 'prob_soluble', 'sim_max_entrenamiento',
              'ID_mas_similar', 'logS_vecino_entrenamiento', 'MolLogP', 'MolWt', 'TPSA']
for fam in FAMS_USADAS:
    print(f'--- {fam}: las {N_TOP} con mayor probabilidad de ser solubles ---')
    with pd.option_context('display.max_colwidth', None, 'display.width', 300):   # que no corte los SMILES largos
        display(top[top['Familia'] == fam][cols_vista].reset_index(drop=True))
print('Guardado en', OUT_DIR); print('  top_por_familia.csv  |  ranking_solubles_dentro_dominio.csv')

# ### 11.1 Los estereoisómeros de cada compuesto del top (para buscarlos en bases de datos)
# 
# **Qué hace.** Cada estructura del top agrupa varios compuestos del consolidado depurado que se diferencian en la estereoquímica. Esta celda los lista uno por uno, con su **InChIKey completo y su SMILES con estereoquímica**, tomados de `Pigmentos_Consolidado_depurado.csv`. Guarda `top_por_familia_estereoisomeros.csv`, con una fila por estereoisómero.
# 
# **Cómo usarlo.** Busca el `InChIKey_variante` (o el `SMILES_estereo`) en PubChem, COCONUT o ChEBI. Una estructura con muchas variantes (por ejemplo, un glucósido con decenas de estereoisómeros) tiene una sola predicción, porque los 7 descriptores no distinguen entre ellas.
# 
# **Qué esperar.** `OK` en las comprobaciones: todos los InChIKey de `InChIKeys_variantes` se encuentran en el consolidado depurado.

# In[16]:


cols_maestro = ['InChIKey', 'SMILES', 'Familia', 'Nombre', 'Fuente']
maestro = pd.read_csv(RUTA_MAESTRO, usecols=lambda c: c in cols_maestro + ['estereo_definida'])
assert not maestro.duplicated(['InChIKey', 'Familia']).any(), 'Hay InChIKey repetidos dentro de una familia en el consolidado depurado'

lista = top[['Familia', 'posicion_en_familia', 'InChIKey_plano', 'prob_soluble', 'n_variantes', 'InChIKeys_variantes']].copy()
lista['Familia'] = lista['Familia'].astype(str)
lista['InChIKey_variante'] = lista['InChIKeys_variantes'].str.split(';')
lista = lista.explode('InChIKey_variante').drop(columns='InChIKeys_variantes')
lista['InChIKey_variante'] = lista['InChIKey_variante'].str.strip()

est = lista.merge(maestro.rename(columns={'InChIKey': 'InChIKey_variante', 'SMILES': 'SMILES_estereo'}),
                  on=['InChIKey_variante', 'Familia'], how='left', validate='many_to_one')
assert len(est) == len(lista), 'El cruce cambió el número de filas'
assert est['SMILES_estereo'].notna().all(), 'Hay estereoisómeros del top que no se encontraron en el consolidado depurado'
cuenta_est = est.groupby(['Familia', 'posicion_en_familia']).size().rename('n_listados').reset_index()
chk = top.assign(Familia=top['Familia'].astype(str)).merge(cuenta_est, on=['Familia', 'posicion_en_familia'], how='left')
assert (chk['n_listados'] == chk['n_variantes']).all(), 'El número de estereoisómeros listados no coincide con n_variantes'
print('OK: todos los estereoisómeros del top se encontraron en el consolidado depurado.')

est['Familia'] = pd.Categorical(est['Familia'], categories=FAMS_USADAS, ordered=True)
est = est.sort_values(['Familia', 'posicion_en_familia', 'InChIKey_variante']).reset_index(drop=True)
est.to_csv(OUT_DIR / 'top_por_familia_estereoisomeros.csv', index=False)
print('Estereoisómeros por compuesto del top:')
display(est.groupby(['Familia', 'posicion_en_familia'], observed=True).size().rename('estereoisomeros').to_frame())
print('Guardado en', OUT_DIR / 'top_por_familia_estereoisomeros.csv')

# ## 12. Estructuras de los mejores clasificados por familia
# 
# **Qué hace.** Dibuja las moléculas de la tabla `top` de la sección 11 y guarda **una imagen por familia**, para que las familias no se mezclen: `moleculas_top_flavonoides.png`, `moleculas_top_quinonas.png` y `moleculas_top_carotenoides.png`, en `resultados_prediccion_consolidado/`. Cada imagen es una cuadrícula con 3 moléculas por fila.
# 
# **Leyenda de cada molécula.** `#` es la posición en la familia; `prob` es la probabilidad de ser soluble; `sim` es la similitud con el pigmento de entrenamiento más parecido; debajo va el SMILES plano.
# 
# **Cómo leerlas.** Conviene mirar cada estructura con ojo crítico: el modelo solo ve 7 descriptores globales, no la estructura, así que puede dar una probabilidad alta a moléculas con estructuras poco habituales o con errores en la base de datos de origen. Las estructuras se dibujan desde el SMILES plano, sin estereoquímica.

# In[17]:


import math, textwrap
from rdkit.Chem.Draw import rdMolDraw2D
from IPython.display import Image

MOLS_POR_FILA = 3          # moléculas por fila en cada imagen
TAM_MOL = (460, 400)       # tamaño (ancho, alto) en píxeles de cada molécula
ANCHO_SMILES = 44          # caracteres por línea al escribir el SMILES en la leyenda

for fam in FAMS_USADAS:
    t = top[top['Familia'] == fam].sort_values('posicion_en_familia')
    if t.empty:
        print(f'{fam}: no hay compuestos en el top.'); continue
    mols, leyendas = [], []
    for _, f in t.iterrows():
        m = Chem.MolFromSmiles(f['SMILES_plano'])
        assert m is not None, f"SMILES no válido: {f['SMILES_plano']}"
        mols.append(m)
        smi = '\n'.join(textwrap.wrap(f['SMILES_plano'], ANCHO_SMILES, break_long_words=True, break_on_hyphens=False))
        leyendas.append('#' + str(int(f['posicion_en_familia'])) + '  prob=' + format(f['prob_soluble'], '.3f') + '  sim=' + format(f['sim_max_entrenamiento'], '.2f') + '\n' + smi)
    filas = math.ceil(len(mols) / MOLS_POR_FILA)
    dibujo = rdMolDraw2D.MolDraw2DCairo(TAM_MOL[0] * MOLS_POR_FILA, TAM_MOL[1] * filas, TAM_MOL[0], TAM_MOL[1])
    dibujo.drawOptions().legendFontSize = 15
    dibujo.DrawMolecules(mols, legends=leyendas)
    dibujo.FinishDrawing()
    png = dibujo.GetDrawingText()
    ruta = OUT_DIR / ('moleculas_top_' + fam.lower() + '.png')
    ruta.write_bytes(png)
    print(fam + ': ' + str(len(mols)) + ' moléculas -> ' + ruta.name)
    display(Image(data=png))
print('\nLeyenda de cada molécula: posición en la familia | prob = probabilidad de ser soluble | sim = similitud con el entrenamiento | SMILES plano.')
print('Las estructuras se dibujan desde el SMILES plano (sin estereoquímica).')

# In[ ]:



