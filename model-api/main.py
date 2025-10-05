from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List, Dict, Any
import logging
import model_service as ms
import time
import datetime
import sys
from prometheus_client import start_http_server, Counter, Histogram

# --- CONFIGURACIÓN ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
app = FastAPI(
    title="SmartGrid Model API (v2 - Real Data)",
    description="API REST para Pronóstico de Demanda y Detección de Anomalías de Mercado.",
    version="2.0.0"
)

# --- MÉTRICAS DE PROMETHEUS ---
REQUEST_TIME = Histogram('api_request_latency_seconds', 'Latencia de las peticiones a la API', ['endpoint'])
FORECAST_COUNTER = Counter('api_forecast_predictions_total', 'Contador de predicciones de pronóstico realizadas')
ANOMALY_COUNTER = Counter('api_anomaly_checks_total', 'Contador de verificaciones de anomalías realizadas')

# --- MIDDLEWARE PARA MEDIR LA LATENCIA ---
@app.middleware("http")
async def add_prometheus_metrics(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    REQUEST_TIME.labels(endpoint=request.url.path).observe(process_time)
    return response

# --- EVENTOS DE LA APP ---
@app.on_event("startup")
def startup_event():
    logging.info("Iniciando carga de modelos XGBoost y GBC desde MLflow...")
    models_loaded_successfully = ms.load_models_with_retries()
    if not models_loaded_successfully:
        logging.critical("FATAL: No se pudieron cargar los modelos. La aplicación se cerrará.")
        sys.exit(1)
        
    start_http_server(port=8001)
    logging.info("✅ Servidor de métricas de Prometheus iniciado en el puerto 8001.")
    logging.info("✅ Servidor de API listo para recibir peticiones.")

# --- MODELOS DE DATOS (PYDANTIC) ---
class TelemetryData(BaseModel):
    DemandaSIN: float
    temperature: float
    humidity: float
    hour: int
    dayofweek: int
    is_weekend: int
    is_holiday: int
    lag_DemandaSIN_24h: float
    PrecioBolsa: float

class ForecastResponse(BaseModel):
    timestamp: datetime.datetime
    predicted_load: float

class AnomalyResponse(BaseModel):
    input_data: Dict[str, Any]
    probability_of_anomaly: float
    alert_status: str

# --- ENDPOINTS ---
@app.get("/", tags=["Health Check"])
def health_check():
    """Verifica si la API está viva y si los modelos están cargados."""
    models_loaded = ms.FORECAST_MODEL is not None and ms.PRICE_ANOMALY_MODEL is not None and ms.PRICE_ANOMALY_SCALER is not None
    status = "OK" if models_loaded else "CRITICAL: Modelos no cargados"
    return {"status": status, "models_loaded": models_loaded}

@app.post("/predict_forecast", response_model=List, tags=["Pronóstico"])
def predict_forecast_endpoint():
    """Genera y devuelve el pronóstico de demanda para las próximas 24 horas."""
    try:
        forecast = ms.predict_forecast()
        FORECAST_COUNTER.inc()
        return forecast
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e)) # 503 Service Unavailable
    except Exception as e:
        logging.error(f"Error fatal en /predict_forecast: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Error interno del servidor.")

@app.post("/check_anomaly", response_model=AnomalyResponse, tags=["Anomalías"])
def check_anomaly_endpoint(data: TelemetryData):
    """Recibe datos de telemetría y devuelve la probabilidad de una anomalía de precio."""
    try:
        input_dict = data.model_dump()
        prob_anomaly = ms.check_price_anomaly(input_dict)
        ANOMALY_COUNTER.inc()
        
        if prob_anomaly >= 0.75:
            alert_status = "CRITICAL_ALERT"
        elif prob_anomaly >= 0.40:
            alert_status = "WARNING"
        else:
            alert_status = "NORMAL"
        
        return {
            "input_data": input_dict,
            "probability_of_anomaly": prob_anomaly,
            "alert_status": alert_status
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) # 400 Bad Request
    except Exception as e:
        logging.error(f"Error fatal en /check_anomaly: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Error interno del servidor.")