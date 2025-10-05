# Usamos una imagen base de Python oficial y ligera, lo cual es óptimo para microservicios.
FROM python:3.11-slim

# Establecemos el directorio de trabajo dentro del contenedor.
WORKDIR /app

# Copiamos primero el archivo de requerimientos para aprovechar el cache de Docker.
# La capa de dependencias solo se reconstruirá si este archivo cambia.
COPY requirements.txt .

# Instalamos las dependencias de Python.
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el resto del código de la aplicación.
COPY app.py .

# Exponemos el puerto para las métricas de Prometheus.
EXPOSE 8001

# Comando que se ejecutará cuando el contenedor inicie.
CMD ["python", "app.py"]