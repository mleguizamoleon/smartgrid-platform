Proyecto SmartGrid
Este proyecto implementa una plataforma autónoma para la gestión de red inteligente (Smart Grid) utilizando una arquitectura de microservicios y tecnologías de código abierto.

Arquitectura
Microservicios:

data-ingestor: Ingesta de datos en tiempo real.

feature-engineering-service: Prepara y enriquece los datos.

model-api: Expone modelos de Machine Learning.

optimization-engine: Lógica de optimización.

dashboard-app: Aplicación web para visualización.

alerts-notifications: Manejo de alertas.

Tecnologías:

Contenedores: Docker

Orquestación: Docker Compose

Base de Datos de Series de Tiempo: InfluxDB

Data Lake: MinIO

MLOps: MLflow

Bus de Mensajes: Kafka

Visualización: Dash

Monitoreo: Prometheus y Grafana