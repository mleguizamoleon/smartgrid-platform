import os
import mlflow
import pandas as pd
import numpy as np
import logging
import time
import datetime
import holidays
from pydataxm import ReadDB

# --- CONFIGURACIÓN ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
MLFLOW_S3_ENDPOINT_URL = os.getenv('MLFLOW_S3_ENDPOINT_URL', 'http://minio:9000')
AWS_ACCESS_KEY_ID = os.getenv('AWS_ACCESS_KEY_ID', 'minioadmin')
AWS_SECRET_ACCESS_KEY = os.getenv('AWS_SECRET_ACCESS_KEY', 'minioadmin')

# Variables globales para almacenar los modelos cargados en memoria
FORECAST_MODEL = None
PRICE_ANOMALY_MODEL = None
PRICE_ANOMALY_SCALER = None

# --- CLASE AUXILIAR PARA INFERENCIA ---
class FeatureEngineerInference:
    """ Replica la ingeniería de características del pipeline de entrenamiento para la inferencia."""
    def transform(self, df: pd.DataFrame, target_variable: str) -> pd.DataFrame:
        df_featured = df.copy()
        df_featured['hour'] = df_featured.index.hour
        df_featured['dayofweek'] = df_featured.index.dayofweek
        df_featured['quarter'] = df_featured.index.quarter
        df_featured['month'] = df_featured.index.month
        df_featured['year'] = df_featured.index.year
        df_featured['dayofyear'] = df_featured.index.dayofyear
        df_featured['is_weekend'] = (df_featured.index.dayofweek >= 5).astype(int)
        
        co_holidays = holidays.Colombia(years=df_featured.index.year.unique())
        df_featured['is_holiday'] = df_featured.index.to_series().apply(lambda x: x.date() in co_holidays).astype(int)
        
        # CORRECCIÓN: Bucle 'for' vacío (SyntaxError). Se puebla con los lags
        # que el modelo de pronóstico espera recibir.
        for lag in [24, 48, 168]:
            df_featured[f'lag_{target_variable}_{lag}h'] = df_featured[target_variable].shift(lag)
            
        shifted_target = df_featured[target_variable].shift(24)
        df_featured[f'rolling_mean_{target_variable}_24h'] = shifted_target.rolling(window=24).mean()
        df_featured[f'rolling_std_{target_variable}_24h'] = shifted_target.rolling(window=24).std()
        
        return df_featured

# --- FUNCIONES PRINCIPALES DEL SERVICIO ---
def setup_mlflow_env():
    """Configura las variables de entorno para MLflow."""
    # CORRECCIÓN: La asignación a os.environ era incorrecta. Debe usar la sintaxis de diccionario.
    os.environ['MLFLOW_S3_ENDPOINT_URL'] = MLFLOW_S3_ENDPOINT_URL
    os.environ['AWS_ACCESS_KEY_ID'] = AWS_ACCESS_KEY_ID
    os.environ['AWS_SECRET_ACCESS_KEY'] = AWS_SECRET_ACCESS_KEY
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    logging.info(f"MLflow configurado para comunicarse con {MLFLOW_TRACKING_URI}")

def load_models_with_retries(retries=10, delay=30) -> bool:
    """Carga los modelos desde el registro de MLflow con reintentos y devuelve un estado."""
    global FORECAST_MODEL, PRICE_ANOMALY_MODEL, PRICE_ANOMALY_SCALER
    setup_mlflow_env()
    
    for i in range(retries):
        try:
            uri_forecast = "models:/SmartGrid_Demand_Forecast_XGB/Production"
            FORECAST_MODEL = mlflow.xgboost.load_model(uri_forecast)
            logging.info(f"✅ Modelo de Pronóstico cargado desde {uri_forecast}")
            
            uri_anomaly_model = "models:/SmartGrid_Price_Anomaly_Detector_GBC/Production"
            PRICE_ANOMALY_MODEL = mlflow.sklearn.load_model(uri_anomaly_model)
            logging.info(f"✅ Modelo de Detección de Anomalías cargado desde {uri_anomaly_model}")
            
            uri_anomaly_scaler = "models:/SmartGrid_Price_Anomaly_Scaler/Production"
            PRICE_ANOMALY_SCALER = mlflow.sklearn.load_model(uri_anomaly_scaler)
            logging.info(f"✅ Scaler de anomalías cargado desde {uri_anomaly_scaler}")
            
            return True
            
        except Exception as e:
            logging.error(f"❌ Intento {i+1}/{retries}: No se pudieron cargar los modelos. Error: {e}")
            if i < retries - 1:
                logging.info(f"Reintentando en {delay} segundos...")
                time.sleep(delay)
            else:
                logging.critical("⚠️ No se pudieron cargar los modelos después de múltiples intentos.")
    return False

def predict_forecast() -> list:
    """Genera un pronóstico de demanda para las próximas 24 horas."""
    if FORECAST_MODEL is None:
        raise ValueError("Modelo de Pronóstico no está disponible.")
    
    logging.info("Generando pronóstico de 24 horas...")
    try:
        xm_client = ReadDB()
        end_date = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=8) # Necesario para los lags
        
        df_hist = xm_client.get_collections("DmanSIN", "Hora", start_date, end_date)
        df_hist.rename(columns={'Value': 'DemandaSIN'}, inplace=True)
        df_hist.index.name = 'datetime'
        
        last_timestamp = df_hist.index.max()
        future_dates = pd.date_range(start=last_timestamp + pd.Timedelta(hours=1), periods=24, freq='h')
        
        future_df = pd.DataFrame(index=future_dates)
        future_df['DemandaSIN'] = np.nan
        
        combined_df = pd.concat([df_hist, future_df])
        
        feature_engineer = FeatureEngineerInference()
        df_featured = feature_engineer.transform(combined_df, 'DemandaSIN')
        
        features_model = FORECAST_MODEL.get_booster().feature_names
        X_future = df_featured.loc[future_dates][features_model]
        
        predictions = FORECAST_MODEL.predict(X_future)
        
        result_df = pd.DataFrame({'timestamp': future_dates, 'predicted_load': predictions})
        return result_df.to_dict('records')
        
    except Exception as e:
        logging.error(f"Error durante la generación del pronóstico: {e}", exc_info=True)
        raise ValueError("No se pudo generar el pronóstico debido a un error interno.")

def check_price_anomaly(data: dict) -> float:
    """Evalúa un punto de telemetría y devuelve la probabilidad de anomalía de precio."""
    if PRICE_ANOMALY_MODEL is None or PRICE_ANOMALY_SCALER is None:
        raise ValueError("Modelo o Scaler de Anomalías no están disponibles.")
    
    try:
        features_order = PRICE_ANOMALY_MODEL.feature_names_in_
        
        df_input = pd.DataFrame([data])
        df_input = df_input[features_order]
        
        input_scaled = PRICE_ANOMALY_SCALER.transform(df_input)
        
        prob_anomaly_array = PRICE_ANOMALY_MODEL.predict_proba(input_scaled)
        
        # CORRECCIÓN: El slicing `[:, 1]` devolvía un array. Se debe acceder
        # al elemento específico en `[fila][columna]` para obtener un valor escalar.
        # La probabilidad de la clase positiva (anomalía) es la segunda columna.
        prob_anomaly = prob_anomaly_array[0][1]
        return prob_anomaly
        
    except Exception as e:
        logging.error(f"Error durante la detección de anomalías: {e}", exc_info=True)
        raise ValueError("Entrada inválida para el modelo de anomalías.")
