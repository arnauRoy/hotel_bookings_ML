## Regresion_Logistica

- **CV Media (5 folds):** 0.8447 (+/- 0.0028)
- **Accuracy:** 0.7496 (74.96%)
- **ROC-AUC:** 0.8440

**Matriz de confusión:**

| Real \ Predicho | 0 | 1 |
| :---: | :---: | :---: |
| **0** | 9298 | 3377 |
| **1** | 1000 | 3805 |



## Random_Forest

- **CV Media (5 folds):** 0.8488 (+/- 0.0041)
- **Accuracy:** 0.7112 (71.12%)
- **ROC-AUC:** 0.8436

**Matriz de confusión:**

| Real \ Predicho | 0 | 1 |
| :---: | :---: | :---: |
| **0** | 8417 | 4258 |
| **1** | 790 | 4015 |



## XGBoost

- **CV Media (5 folds):** 0.9005 (+/- 0.0025)
- **Accuracy:** 0.8098 (80.98%)
- **ROC-AUC:** 0.9011

**Matriz de confusión:**

| Real \ Predicho | 0 | 1 |
| :---: | :---: | :---: |
| **0** | 10153 | 2522 |
| **1** | 803 | 4002 |



## XGBClassifier - Optimize

- **CV Media (5 folds):** 0.9055 (+/- 0.0029)
- **Accuracy:** 0.8443 (84.43%)
- **ROC-AUC:** 0.9082

**Matriz de confusión:**

| Real \ Predicho | 0 | 1 |
| :---: | :---: | :---: |
| **0** | 11300 | 1375 |
| **1** | 1346 | 3459 |

Cambios respecto al anterior: Optimizacion de XGBClassifier con optuna
