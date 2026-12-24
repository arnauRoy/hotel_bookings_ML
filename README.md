# Predicción de Cancelaciones de Hotel (End-to-End ML)

Proyecto de Machine Learning completo para predecir si una reserva hotelera será cancelada (`is_canceled = 1`) o no (`0`), permitiendo al hotel anticipar habitaciones vacías y optimizar su política de depósitos y _overbooking_.

## Estructura del proyecto

```text
hotel_bookings/
├── data/
│   ├── processed/          # Datos limpios/procesados (si se guardan intermedios)
│   └── raw/
│       └── hotel_bookings.csv  # Dataset original
├── models/
│   └── hotel_model.joblib  # Pipeline entrenado
├── reports/
│   └── shap_summary.png    # Gráficas de interpretabilidad
├── src/
│   ├── api.py              # API REST con FastAPI
│   └── train.py            # Limpieza, Feature Engineering, CV, Optuna, SHAP y guardado
├── app.py                  # Interfaz interactiva con Streamlit
├── README.md
└── requirements.txt        # Dependencias del proyecto
```
