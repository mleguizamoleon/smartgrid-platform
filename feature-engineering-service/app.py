import os
import json
import logging
import time
import pandas as pd
import requests
import holidays
from kafka import KafkaConsumer, KafkaProducer
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
from prometheus_client import start_http_server, Counter, Histogram

# --- CONFIGURACIÓN ---
KAFKA_BROKER = os.getenv('KAFKA_BROKER', 'kafka:29092')
KAFKA_CONSUMER_TOPIC = 'raw_telemetry'
KAFKA_PRODUCER_TOPIC = 'anomaly_alerts'
INFLUXDB_URL = os.getenv('INFLUXDB_URL', 'http://influxdb:8086')
INFLUXDB_TOKEN = os.getenv('INFLUXDB_TOKEN', 'SuperSecureToken')
INFLUXDB_ORG = 'SmartGridOrg'
INFLUXDB_BUCKET = 'smartgrid_bucket'
MODEL_API_URL = os.getenv('MODEL_API_URL', 'http://model-api:8000')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

# --- MÉTRICAS ---
MESSAGES_CONSUMED = Counter('feature_eng_messages_consumed_total', 'Total de mensajes consumidos de Kafka')
POINTS_WRITTEN = Counter('feature_eng_points_written_influxdb_total', 'Total de puntos escritos en InfluxDB')
ANOMALY_CHECKS = Counter('feature_eng_anomaly_checks_total', 'Total de chequeos de anomalias realizados a la API', ['status'])
PROCESSING_TIME = Histogram('feature_eng_processing_latency_seconds', 'Tiempo para procesar un mensaje')

# --- INICIALIZACIÓN DE CLIENTES ---
def initialize_kafka_consumer():
    consumer = None
    while not consumer:
        try:
            consumer = KafkaConsumer(
                KAFKA_CONSUMER_TOPIC,
                bootstrap_servers=[KAFKA_BROKER],
                auto_offset_reset='latest',
                group_id='feature-engineering-group',
                value_deserializer=lambda x: json.loads(x.decode('utf-8'))
            )
            logging.info(f"✅ Consumidor de Kafka conectado al topic '{KAFKA_CONSUMER_TOPIC}'.")
            return consumer
        except Exception as e:
            logging.error(f"❌ No se pudo conectar a Kafka como consumidor: {e}. Reintentando en 10s...")
            time.sleep(10)

def initialize_kafka_producer():
    producer = None
    while not producer:
        try:
            producer = KafkaProducer(
                bootstrap_servers=[KAFKA_BROKER],
                value_serializer=lambda v: json.dumps(v).encode('utf-8')
            )
            logging.info("✅ Productor de Kafka conectado.")
            return producer
        except Exception as e:
            logging.error(f"❌ No se pudo conectar a Kafka como productor: {e}. Reintentando en 10s...")
            time.sleep(10)

def initialize_influx_client():
    client = None
    while not client:
        try:
            client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
            if client.health().status == "pass":
                logging.info("✅ Conexión a InfluxDB establecida.")
                return client
        except Exception as e:
            logging.error(f"❌ Error al conectar con InfluxDB: {e}. Reintentando en 10s...")
            time.sleep(10)

# --- LÓGICA PRINCIPAL ---
@PROCESSING_TIME.time()
def process_message(message_value, write_api, query_api, producer):
    try:
        MESSAGES_CONSUMED.inc()
        logging.info(f"Mensaje recibido: {message_value}")
        timestamp = pd.to_datetime(message_value['timestamp'], unit='ms')
        demanda_actual = message_value['DemandaSIN']
        precio_actual = message_value['PrecioBolsa']

        # --- Chequeo de Anomalía (si hay datos históricos) ---
        query_timestamp = timestamp - pd.Timedelta(hours=24)
        query = f'''
        from(bucket: "{INFLUXDB_BUCKET}")
          |> range(start: {query_timestamp.isoformat()}Z, stop: {(query_timestamp + pd.Timedelta(minutes=59)).isoformat()}Z)
          |> filter(fn: (r) => r["_measurement"] == "telemetry" and r["_field"] == "DemandaSIN")
          |> last()
        '''
        tables = query_api.query(query=query)
        lag_demanda_24h = None
        if tables:
            for table in tables:
                if table.records:
                    lag_demanda_24h = table.records[0].get_value()
                    break
        
        if lag_demanda_24h is None:
            logging.warning(f"No se encontró el lag de 24h para el timestamp {timestamp}. Se omitirá el chequeo de anomalía.")
        else:
            co_holidays = holidays.Colombia(years=[timestamp.year])
            features = {
                "DemandaSIN": demanda_actual,
                "temperature": message_value.get('temperature'),
                "humidity": message_value.get('humidity'),
                "hour": timestamp.hour,
                "dayofweek": timestamp.dayofweek,
                "is_weekend": 1 if timestamp.dayofweek >= 5 else 0,
                "is_holiday": 1 if timestamp.date() in co_holidays else 0,
                "lag_DemandaSIN_24h": lag_demanda_24h,
                "PrecioBolsa": precio_actual
            }
            try:
                response = requests.post(f"{MODEL_API_URL}/check_anomaly", json=features, timeout=10)
                response.raise_for_status()
                anomaly_result = response.json()
                ANOMALY_CHECKS.labels(status='success').inc()
                logging.info(f"Respuesta de la API de modelos: {anomaly_result}")
                if anomaly_result['alert_status'] in ["WARNING", "CRITICAL_ALERT"]:
                    producer.send(KAFKA_PRODUCER_TOPIC, value=anomaly_result)
                    logging.info(f"¡Alerta de anomalía enviada al topic '{KAFKA_PRODUCER_TOPIC}'!")
            except requests.exceptions.RequestException as e:
                ANOMALY_CHECKS.labels(status='failed').inc()
                logging.error(f"Error al llamar a la Model API: {e}")

        # --- Escritura en InfluxDB ---
        point = Point("telemetry") \
            .tag("device_id", message_value['device_id']) \
            .field("DemandaSIN", float(demanda_actual)) \
            .field("PrecioBolsa", float(precio_actual)) \
            .time(timestamp, WritePrecision.NS)
        
        # CORRECCIÓN: Añadir campos solo si no son nulos para evitar errores.
        if message_value.get('temperature') is not None:
            point = point.field("temperature", float(message_value['temperature']))
        if message_value.get('humidity') is not None:
            point = point.field("humidity", float(message_value['humidity']))
            
        write_api.write(bucket=INFLUXDB_BUCKET, record=point)
        POINTS_WRITTEN.inc()
        logging.info(f"Punto escrito en InfluxDB: {point.to_line_protocol()}")
    except Exception as e:
        logging.error(f"Error inesperado procesando mensaje: {e}", exc_info=True)

def run_feature_engineer():
    start_http_server(port=8001)
    logging.info("✅ Servidor de métricas de Prometheus iniciado en el puerto 8001.")
    
    consumer = initialize_kafka_consumer()
    producer = initialize_kafka_producer()
    influx_client = initialize_influx_client()
    write_api = influx_client.write_api(write_options=SYNCHRONOUS)
    query_api = influx_client.query_api()
    
    logging.info("Iniciando el procesamiento de mensajes...")
    for message in consumer:
        process_message(message.value, write_api, query_api, producer)

if __name__ == "__main__":
    run_feature_engineer()
