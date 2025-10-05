# Usamos una imagen base de Python oficial y ligera.
FROM python:3.11-slim

# Establecemos el directorio de trabajo.
WORKDIR /app

# Instalamos las dependencias necesarias para MLflow y su conexión con MinIO (S3).
RUN pip install --no-cache-dir mlflow==2.12.2 boto3==1.34.119

# Exponemos el puerto estándar en el que MLflow escuchará.
EXPOSE 5000

# Comando para iniciar el servidor de MLflow.
# - El backend-store-uri le dice a MLflow que guarde los metadatos de los experimentos en el volumen /mlruns.
# - El default-artifact-root le dice que guarde los artefactos (modelos, archivos) en el bucket de MinIO.
CMD ["mlflow", "server", \
     "--backend-store-uri", "file:/mlruns", \
     "--default-artifact-root", "s3://mlflow-artifacts/", \
     "--host", "0.0.0.0"]