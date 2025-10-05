# Usamos una imagen base de Python oficial y ligera
FROM python:3.11-slim

# Establecemos el directorio de trabajo dentro del contenedor
WORKDIR /app

# Instalar dependencias del sistema operativo necesarias para compilar algunas librerías
RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

# Copiamos primero el archivo de requerimientos para aprovechar el cache de Docker
COPY requirements.txt .

# Instalamos las dependencias de Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el script del pipeline de entrenamiento
COPY train_pipeline.py .

# El comando se pasará desde docker-compose, por lo que no es necesario un CMD aquí.