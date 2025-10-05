import os
import json
import logging
import time
import requests
from kafka import KafkaConsumer
from prometheus_client import start_http_server, Counter, Histogram

# --- CONFIGURACIÓN ---
KAFKA_BROKER = os.getenv('KAFKA_BROKER', 'kafka:29092')
KAFKA_TOPIC = 'anomaly_alerts'
SLACK_WEBHOOK_URL = os.getenv('SLACK_WEBHOOK_URL')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s')

# --- MÉTRICAS DE PROMETHEUS ---
ALERTS_RECEIVED = Counter(
    'alerter_alerts_received_total',
    'Total de alertas recibidas desde Kafka')
ALERTS_SENT_SUCCESS = Counter(
    'alerter_alerts_sent_total',
    'Total de alertas enviadas a Slack exitosamente',
    ['status'])  # 'success' o 'failed'
MESSAGE_PROCESSING_TIME = Histogram(
    'alerter_processing_latency_seconds',
    'Tiempo para procesar y enviar una alerta')


def format_slack_message(alert_data: dict) -> dict:
    """
    CORRECCIÓN: Formatea los datos de la alerta usando el "Block Kit" de Slack
    para un mensaje más moderno, robusto y legible.
    """
    try:
        prob_anomaly = alert_data.get('probability_of_anomaly', 0)
        status = alert_data.get('alert_status', 'INFO')
        input_data = alert_data.get('input_data', {})
        
        precio_bolsa = input_data.get('PrecioBolsa')
        precio_texto = f"{precio_bolsa:.2f} COP/kWh" if isinstance(precio_bolsa, (int, float)) else "N/A"
        
        demanda_sin = input_data.get('DemandaSIN')
        demanda_texto = f"{demanda_sin:,.0f} kW" if isinstance(demanda_sin, (int, float)) else "N/A"
        
        lag_demanda = input_data.get('lag_DemandaSIN_24h')
        lag_demanda_texto = f"{lag_demanda:,.0f} kW" if isinstance(lag_demanda, (int, float)) else "N/A"

        title_prefix = "Anomalía de Mercado Eléctrico Detectada"
        
        if status == "CRITICAL_ALERT":
            color = "#ff0000"  # Rojo
            emoji = ":rotating_light:"
            title = f"{emoji} *Alerta Crítica - {title_prefix}*"
        else:  # WARNING
            color = "#ffa500"  # Naranja
            emoji = ":warning:"
            title = f"{emoji} *Aviso de Anomalía - {title_prefix}*"

        slack_payload = {
            "attachments": [
                {
                    "color": color,
                    "blocks": [
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": title
                            }
                        },
                        {
                            "type": "section",
                            "fields": [
                                {"type": "mrkdwn", "text": f"*Probabilidad de Anomalía:*\n`{prob_anomaly:.2%}`"},
                                {"type": "mrkdwn", "text": f"*Estado:*\n`{status}`"},
                                {"type": "mrkdwn", "text": f"*Precio de Bolsa Actual:*\n`{precio_texto}`"},
                                {"type": "mrkdwn", "text": f"*Demanda Actual (SIN):*\n`{demanda_texto}`"},
                                {"type": "mrkdwn", "text": f"*Demanda hace 24h (Lag):*\n`{lag_demanda_texto}`"}
                            ]
                        },
                        {
                            "type": "divider"
                        },
                        {
                            "type": "context",
                            "elements": [
                                {
                                    "type": "mrkdwn",
                                    "text": f"Plataforma SmartGrid | {time.strftime('%Y-%m-%d %H:%M:%S Z')}"
                                }
                            ]
                        }
                    ]
                }
            ]
        }
        return slack_payload
    except Exception as e:
        logging.error(f"Error al formatear el mensaje de Slack: {e}")
        return {"text": f"Alerta con formato inválido recibida: {json.dumps(alert_data)}"}


@MESSAGE_PROCESSING_TIME.time()
def process_message(message):
    """
    Procesa un solo mensaje de Kafka: lo formatea y lo envía a Slack.
    """
    try:
        ALERTS_RECEIVED.inc()
        alert_data = message.value
        logging.info(f"Alerta recibida: {alert_data}")

        if not SLACK_WEBHOOK_URL or "hooks.slack.com" not in SLACK_WEBHOOK_URL:
            logging.warning("SLACK_WEBHOOK_URL no está configurada o es inválida. No se enviará la alerta.")
            ALERTS_SENT_SUCCESS.labels(status='failed').inc()
            return

        slack_message = format_slack_message(alert_data)
        
        response = requests.post(SLACK_WEBHOOK_URL, json=slack_message, timeout=10)
        
        # Slack devuelve 'ok' en el cuerpo del texto si el mensaje es válido
        if response.status_code == 200 and response.text == "ok":
            ALERTS_SENT_SUCCESS.labels(status='success').inc()
            logging.info("✅ Alerta enviada a Slack exitosamente.")
        else:
            raise requests.exceptions.RequestException(
                f"Slack API devolvió un error. Status: {response.status_code}, Body: {response.text}"
            )
    except json.JSONDecodeError as e:
        logging.error(f"Error al decodificar el mensaje JSON de Kafka: {e}")
    except requests.exceptions.RequestException as e:
        ALERTS_SENT_SUCCESS.labels(status='failed').inc()
        logging.error(f"❌ Error al enviar la notificación a Slack: {e}")
    except Exception as e:
        ALERTS_SENT_SUCCESS.labels(status='failed').inc()
        logging.error(f"❌ Error inesperado procesando el mensaje: {e}", exc_info=True)


def run_alerter():
    """
    Inicializa el consumidor de Kafka y comienza el bucle de procesamiento de alertas.
    """
    if not SLACK_WEBHOOK_URL:
        logging.warning("La variable de entorno SLACK_WEBHOOK_URL no está configurada. El servicio funcionará pero no enviará alertas.")

    start_http_server(8001)
    logging.info("✅ Servidor de métricas de Prometheus iniciado en el puerto 8001.")

    logging.info(f"Intentando conectar al broker de Kafka en: {KAFKA_BROKER}")
    consumer = None
    while not consumer:
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC,
                bootstrap_servers=[KAFKA_BROKER],
                auto_offset_reset='latest',
                group_id='smartgrid-alerts-group',
                value_deserializer=lambda x: json.loads(x.decode('utf-8'))
            )
        except Exception as e:
            logging.error(f"❌ No se pudo conectar a Kafka: {e}. Reintentando en 15 segundos...")
            time.sleep(15)

    logging.info(f"✅ Consumidor de Kafka conectado al topic '{KAFKA_TOPIC}'. Esperando alertas...")
    for message in consumer:
        process_message(message)


if __name__ == "__main__":
    run_alerter()
