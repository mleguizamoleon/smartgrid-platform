# Usamos una imagen base de Python oficial y ligera
FROM python:3.11-slim

# Establecemos el directorio de trabajo dentro del contenedor
WORKDIR /app

# Copiamos primero el archivo de requerimientos
COPY requirements.txt .

# Instalamos las dependencias de Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el resto del código de la aplicación
COPY app.py .

# Exponemos el puerto para las métricas de Prometheus
EXPOSE 8001

# Comando que se ejecutará cuando el contenedor inicie
CMD ["python", "app.py"]
