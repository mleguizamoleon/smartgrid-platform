import os
import json
import logging
import time
import datetime
import requests
import pandas as pd
from pydataxm import ReadDB
from kafka import KafkaProducer
from prometheus_client import start_http_server, Counter, Histogram

# --- CONFIGURACIÓN ---
KAFKA_BROKER = os.getenv('KAFKA_BROKER', 'kafka:29092')
KAFKA_TOPIC = 'raw_telemetry'
FETCH_INTERVAL_SECONDS = 3600  # 1 hora

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)

# --- MÉTRICAS DE PROMETHEUS ---
MESSAGES_PRODUCED = Counter(
    'ingestor_messages_produced_total',
    'Total de mensajes producidos en Kafka'
)
FETCH_DURATION = Histogram(
    'ingestor_fetch_duration_seconds',
    'Duración de la obtención de datos de la fuente externa'
)
ERRORS_COUNTER = Counter(
    'ingestor_errors_total',
    'Total de errores durante la ingesta',
    ['type'] # 'kafka', 'api', 'weather', 'general'
)

# --- LÓGICA DE INGESTA ---

def initialize_kafka_producer():
    """Inicializa el productor de Kafka con reintentos."""
    producer = None
    while not producer:
        try:
            producer = KafkaProducer(
                bootstrap_servers=[KAFKA_BROKER],
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                retries=5,
                linger_ms=100
            )
            logging.info("✅ Productor de Kafka conectado exitosamente.")
            return producer
        except Exception as e:
            logging.error(f"❌ No se pudo conectar a Kafka: {e}. Reintentando en 15 segundos...")
            ERRORS_COUNTER.labels(type='kafka').inc()
            time.sleep(15)

def get_weather_data(timestamp: pd.Timestamp) -> dict:
    """Obtiene datos de clima para Bogotá para un timestamp específico."""
    try:
        WEATHER_API_URL = "https://archive-api.open-meteo.com/v1/archive"
        date_str = timestamp.strftime('%Y-%m-%d')
        params = {
            "latitude": 4.6097, "longitude": -74.0817,
            "start_date": date_str,
            "end_date": date_str,
            "hourly": "temperature_2m,relative_humidity_2m"
        }
        response = requests.get(WEATHER_API_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()['hourly']
        
        # Encuentra el índice horario correspondiente
        hour_index = timestamp.hour
        if hour_index < len(data['temperature_2m']):
            return {
                "temperature": data['temperature_2m'][hour_index],
                "humidity": data['relative_humidity_2m'][hour_index]
            }
    except Exception as e:
        logging.warning(f"No se pudo obtener el clima para {timestamp}: {e}")
        ERRORS_COUNTER.labels(type='weather').inc()
    return {"temperature": None, "humidity": None}


@FETCH_DURATION.time()
def get_and_send_data(producer, last_timestamp_sent):
    """
    Obtiene los últimos datos de Demanda y Precio de XM, los enriquece
    y los envía a Kafka si son nuevos.
    """
    try:
        logging.info("Iniciando ciclo de ingesta de datos...")
        xm_client = ReadDB()
        today = datetime.date.today()
        yesterday = today - datetime.timedelta(days=1)
        
        df_demand = xm_client.get_collections("DmanSIN", "Hora", yesterday, today)
        df_demand.rename(columns={'Value': 'DemandaSIN'}, inplace=True)
        
        df_price = xm_client.get_collections("PrecioBolsaNacional", "Hora", yesterday, today)
        df_price.rename(columns={'Value': 'PrecioBolsa'}, inplace=True)

        if df_demand.empty or df_price.empty:
            logging.warning("No se obtuvieron datos de demanda o precio de XM.")
            return last_timestamp_sent

        df_merged = df_demand.join(df_price, how='inner')
        df_merged.index.name = 'datetime'
        df_merged.dropna(inplace=True)

        new_data_count = 0
        for timestamp, row in df_merged.iterrows():
            if last_timestamp_sent is None or timestamp > last_timestamp_sent:
                
                weather_data = get_weather_data(timestamp)

                message = {
                    "timestamp": int(timestamp.timestamp() * 1000), # Milliseconds
                    "device_id": "XM_Colombia_SIN",
                    "DemandaSIN": row['DemandaSIN'],
                    "PrecioBolsa": row['PrecioBolsa'],
                    "temperature": weather_data.get('temperature'),
                    "humidity": weather_data.get('humidity')
                }
                
                producer.send(KAFKA_TOPIC, value=message)
                MESSAGES_PRODUCED.inc()
                last_timestamp_sent = timestamp
                new_data_count += 1

        if new_data_count > 0:
            producer.flush()
            logging.info(f"✅ {new_data_count} nuevos mensajes enviados a Kafka. Último timestamp: {last_timestamp_sent}")
        else:
            logging.info("No se encontraron nuevos datos para enviar.")

        return last_timestamp_sent

    except Exception as e:
        logging.error(f"❌ Error durante el ciclo de ingesta: {e}", exc_info=True)
        ERRORS_COUNTER.labels(type='api').inc()
        return last_timestamp_sent


def run_ingestor():
    """Función principal que ejecuta el servicio de ingesta."""
    start_http_server(8001)
    logging.info("✅ Servidor de métricas de Prometheus iniciado en el puerto 8001.")
    
    producer = initialize_kafka_producer()
    last_timestamp = None 

    while True:
        last_timestamp = get_and_send_data(producer, last_timestamp)
        logging.info(f"Ciclo completado. Esperando {FETCH_INTERVAL_SECONDS} segundos para el próximo ciclo.")
        time.sleep(FETCH_INTERVAL_SECONDS)

if __name__ == "__main__":
    run_ingestor()
