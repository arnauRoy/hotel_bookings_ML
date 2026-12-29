import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import roc_auc_score
from pathlib import Path
import optuna
from xgboost import XGBClassifier
import joblib

URL="data/raw/hotel_bookings.csv"
VERSION=3
#Random forest and XGBClassifier
RANDOM_STATE=42
N_ESTIMATORS=200
MAX_DEPTH=8
CHANGES="Optimizacion de XGBClassifier con optuna"

#Rutas para guardar archivos
#Reporte
ruta_reporte=Path(f"reports/report_v{VERSION}.md")
ruta_reporte.parent.mkdir(parents=True, exist_ok=True)

#Modelo 
ruta_modelo = Path("models/hotel_model.joblib")
ruta_modelo.parent.mkdir(parents=True, exist_ok=True)

df=pd.read_csv(URL)

#Transformamos la columna objetivo es numerico para XGBoost
df["is_canceled"] = df["is_canceled"].str.strip().str.lower().map(
    {"no": 0, "yes": 1})

print("-----------Informacion del dataset-----------")
print("Forma: ",df.shape)
print("Nulos: ",df.isnull().sum())
print("\nTipos de columnas")
print(df.info())
print("\nDuplicados")
print(df.duplicated().sum())
print("Proportion of cancellations: ")
print(df["is_canceled"].value_counts(normalize=True))
print(df)

#Borrado de duplicados
df=df.drop_duplicates()

#Feature engineering
df["Total_guests"]=df["adults"].fillna(0)+ df["children"].fillna(0)+df["babies"].fillna(0)
df["Previous_applience_for_room"]=df["previous_cancellations"].fillna(0)+df["previous_bookings_not_canceled"].fillna(0)

#Columnas a incluir como datos
cols_numericas=["lead_time",
                "arrival_date_day_of_month","stays_in_weekend_nights",
                "stays_in_week_nights","adults","children","babies",
                "is_repeated_guest","previous_cancellations","previous_bookings_not_canceled",
                "booking_changes","days_in_waiting_list","adr",
                "required_car_parking_spaces","total_of_special_requests","Total_guests",
                "Previous_applience_for_room"]

cols_categoricas=["hotel","arrival_date_month","meal","country","market_segment",
                  "distribution_channel","reserved_room_type","assigned_room_type",
                  "deposit_type","customer_type"]

y=df["is_canceled"]
X=df[cols_numericas+cols_categoricas]
print(y.value_counts(normalize=True))
#Train split
#usamos stratify=y por la clasificacion binaria yes or no, i por el desbalanceo de datos
train_X,test_X,train_y,test_y=train_test_split(X,y,test_size=0.2,random_state=RANDOM_STATE, stratify=y)

#Imputer rellena nulos con la mediana
#Scaler standariza los valores para que esten en el mismo rango
pipe_numerico=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])

#Imputer rellena nulos con lo mas frequente
#oneHotEncoder crea columnas binarias separadas para identificar el texto con un numero
pipe_categorico=Pipeline([
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

#juntamos todo el procesado
pre_procesado=ColumnTransformer([
    ("num",pipe_numerico,cols_numericas),
    ("cat",pipe_categorico,cols_categoricas)
])


scale_pos_weight=(train_y==0).sum() / (train_y==1).sum()

print(f"Ratio de desbalanceo: {scale_pos_weight}\n")

modelos={
    "Regresion_Logistica": LogisticRegression(random_state=RANDOM_STATE, class_weight="balanced", max_iter=1000),
    "Random_Forest":RandomForestClassifier(n_estimators=N_ESTIMATORS,random_state=RANDOM_STATE,max_depth=MAX_DEPTH, n_jobs=-1,class_weight="balanced"),
    "XGBoost":XGBClassifier(n_estimators=N_ESTIMATORS,learning_rate=0.1,max_depth=MAX_DEPTH, random_state=RANDOM_STATE, scale_pos_weight=scale_pos_weight)
}

reporte=[]

for nombre,algoritmo in modelos.items():

    #Procesado y algoritmos
    pipeline=Pipeline([
        ("prep",pre_procesado),
        ("modelo", algoritmo)
    ])

    #Predicciones
    scores=cross_val_score(pipeline,train_X,train_y, cv=5, scoring="roc_auc", n_jobs=-1)

    pipeline.fit(train_X,train_y)

    y_pred=pipeline.predict(test_X)

    y_score=pipeline.predict_proba(test_X)[:,1]

    auc=roc_auc_score(test_y,y_score)

    acc=accuracy_score(test_y,y_pred)

    c_matrix=confusion_matrix(test_y,y_pred)


    reporte.append(
        f"\n## {nombre}\n\n"
        f"- **CV Media (5 folds):** {scores.mean():.4f} (+/- {scores.std():.4f})\n"
        f"- **Accuracy:** {acc:.4f} ({acc * 100:.2f}%)\n"
        f"- **ROC-AUC:** {auc:.4f}\n\n"
        f"**Matriz de confusión:**\n\n"
        f"| Real \\ Predicho | 0 | 1 |\n"
        f"| :---: | :---: | :---: |\n"
        f"| **0** | {c_matrix[0, 0]} | {c_matrix[0, 1]} |\n"
        f"| **1** | {c_matrix[1, 0]} | {c_matrix[1, 1]} |\n\n"
    )

#--------------Optimizacion del modelo con optuna--------------
def objective(trial):
    # 1. Optuna elige un valor para cada hiperparámetro dentro de un rango
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "random_state": RANDOM_STATE,
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, scale_pos_weight),
        "n_jobs": 1,
    }

    pipeline = Pipeline([
        ("prep", pre_procesado),
        ("modelo", XGBClassifier(**params))
    ])

    scores = cross_val_score(
        pipeline, train_X, train_y,
        cv=3, # 3 folds para que sea rápido mientras busca
        scoring="roc_auc",
        n_jobs=-1
    )
    

    return scores.mean()


#direction maximize porque queremos el valor mas alto de roc_auc
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )

# Arranca la búsqueda (30 intentos)
study.optimize(objective, n_trials=30)

print("\nMejor ROC_AUC en optuna:", study.best_value)
print("Mejores hiperparámetros:", study.best_params)


#Recuperamos los valores y volvemos a calcular el modelo con los mejores parametros
mejor_pipeline = Pipeline([
    ("prep", pre_procesado),
    ("XGBClassifier - Optimize", XGBClassifier(**study.best_params, random_state=RANDOM_STATE, n_jobs=-1))
])


#Entrenamos el modelo y calculamos la eficacia del modelo 
mejor_pipeline.fit(train_X,train_y)

y_predOptimize=mejor_pipeline.predict(test_X)

y_scoreOptimize=mejor_pipeline.predict_proba(test_X)[:,1]

aucOptimize=roc_auc_score(test_y,y_scoreOptimize)

accOptimize=accuracy_score(test_y,y_predOptimize)

c_matrixOptimize=confusion_matrix(test_y,y_predOptimize)

scores_opt = cross_val_score(
    mejor_pipeline, train_X, train_y,
    cv=5,
    scoring="roc_auc",
)

reporte.append(
    f"\n## XGBClassifier - Optimize\n\n"
    f"- **CV Media (5 folds):** {scores_opt.mean():.4f} (+/- {scores_opt.std():.4f})\n"
    f"- **Accuracy:** {accOptimize:.4f} ({accOptimize * 100:.2f}%)\n"
    f"- **ROC-AUC:** {aucOptimize:.4f}\n\n"
    f"**Matriz de confusión:**\n\n"
    f"| Real \\ Predicho | 0 | 1 |\n"
    f"| :---: | :---: | :---: |\n"
    f"| **0** | {c_matrixOptimize[0, 0]} | {c_matrixOptimize[0, 1]} |\n"
    f"| **1** | {c_matrixOptimize[1, 0]} | {c_matrixOptimize[1, 1]} |\n\n"
    f"Cambios respecto al anterior: {CHANGES}\n"

)
print("Valor de ROC:AUC final del test: ",aucOptimize)
print("Valor de Accuracy final del test: ",accOptimize)
print("Matriz de confusion final del test: \n",c_matrixOptimize)

texto = "\n".join(reporte).lstrip("\n")
ruta_reporte.write_text(texto,encoding="utf-8")

#Guardamos el modelo con los parametros y version final
joblib.dump(mejor_pipeline, ruta_modelo)
joblib.dump((test_X, test_y), "data/processed/test_data.joblib")

print("----------Entrenamiento finalizado----------")
