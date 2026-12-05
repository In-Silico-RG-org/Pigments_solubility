# Pigments_solubility

Modelos QSPR de clasificación de la **solubilidad acuosa de pigmentos naturales** (flavonoides, quinonas y carotenoides) a partir de descriptores moleculares calculados con RDKit, y aplicación del mejor modelo a un consolidado de más de 79 000 estructuras de pigmentos.


## Contenido del repositorio

| Archivo | Qué hace |
| --- | --- |
| `Depuracion_Pigmentos.py` | Depura el consolidado de pigmentos con logS experimental (851 filas de AqSolDB, ChEMBL y COCONUT) hasta obtener **220 pigmentos** únicos (150 flavonoides, 50 quinonas y 20 carotenoides) con logS y 7 descriptores. Salida: `Pigmentos_curados.csv`. |
| `QSPR_01_division_train_test.py` | Divide los 220 pigmentos, **una sola vez**, en entrenamiento (70 %) y prueba (30 %) por grupos de similitud, para que no haya estructuras casi idénticas a ambos lados. Salida: `Pigmentos_train.csv` y `Pigmentos_test.csv`. |
| `QSPR_02_parte1_entrenamiento_validacion_anidada.py` | Optimiza y valida con **validación anidada** cinco algoritmos usando solo el entrenamiento, y guarda un modelo final congelado por algoritmo. No toca el conjunto de prueba. |
| `QSPR_03_parte2_evaluacion_test.py` | Evalúa **una sola vez** los modelos congelados en el conjunto de prueba y los compara con ESOL, dos regresiones logísticas simples y el azar. Resultados globales y por familia. |
| `QSPR_04b_prediccion_CatBoost_consolidado.py` | Aplica el modelo CatBoost congelado al consolidado depurado: probabilidad de ser soluble, clase predicha y avisos de confianza. Recupera los estereoisómeros de los mejores candidatos. |
| `Pigmentos_Consolidado_depurado.csv` | Consolidado depurado de pigmentos (≈ 80 000 filas, 35 MB). Lo usa el script 04b para recuperar los SMILES con estereoquímica. Ver la sección de datos. |

---

## Flujo de trabajo

Los scripts se ejecutan en este orden. Cada uno lee lo que produjo el anterior:

```
Depuracion_Pigmentos.py
        │   Pigmentos_curados.csv  (220 pigmentos)
        ▼
QSPR_01_division_train_test.py
        │   Pigmentos_train.csv · Pigmentos_test.csv
        ▼
QSPR_02_parte1_entrenamiento_validacion_anidada.py
        │   resultados_clasificacion_parte1/modelos_congelados.pkl
        ▼
QSPR_03_parte2_evaluacion_test.py
        │   evaluación única en el conjunto de prueba
        ▼
QSPR_04b_prediccion_CatBoost_consolidado.py
            resultados_prediccion_consolidado/
```

