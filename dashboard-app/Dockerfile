# Usamos una imagen base de Python oficial y ligera.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el código de la aplicación.
COPY app.py .

# Exponemos el puerto 8050, donde Gunicorn escuchará las peticiones.
EXPOSE 8050

# Usamos Gunicorn para un despliegue de nivel de producción.
# -w 4: Inicia 4 "workers" o procesos para manejar peticiones en paralelo.
# -b 0.0.0.0:8050: Escucha en el puerto 8050 en todas las interfaces de red.
# app:server: Le dice a Gunicorn que busque la variable 'server' en el archivo 'app.py'.
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:8050", "app:server"]
