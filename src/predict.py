import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/hotel_model.joblib")
UMBRAL_MEDIO = 0.4
UMBRAL_ALTO = 0.6

def cargar_modelo():
    return joblib.load(MODEL_PATH)

def clasificar_riesgo(prob:float)->str:
    if prob>=UMBRAL_ALTO:
        return "Alto"
    elif prob >=UMBRAL_MEDIO:
        return "Medio"
    return "Bajo"

def predecir_reserva(modelo, datos:dict)->dict:
    df=pd.DataFrame([datos])
    df["Total_guests"]=df["adults"].fillna(0)+ df["children"].fillna(0)+df["babies"].fillna(0)
    df["Previous_applience_for_room"]=df["previous_cancellations"].fillna(0)+df["previous_bookings_not_canceled"].fillna(0)

    # 0-> Coge la primera fila (la unica reserva que le pasamo)
    # 1-> La segunda columna la probabilidad 1 (que se cancele)
    prob=float(modelo.predict_proba(df)[0,1])

    return {
        "probabilidad_cancelacion": round(prob, 4),
        "riesgo": clasificar_riesgo(prob),
    }


