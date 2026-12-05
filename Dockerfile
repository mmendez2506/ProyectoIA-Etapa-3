# Entorno del proyecto: Python 3.11 con las mismas librerías de requirements.txt.
# El código y los datos no se copian a la imagen: docker-compose monta la carpeta del proyecto.
FROM python:3.11-slim

# LightGBM y XGBoost necesitan OpenMP; el cliente de MariaDB sirve para revisar la base desde dentro
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 mariadb-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /proyecto
COPY requirements.txt .
# PyTorch desde su índice de CPU: la versión normal para Linux trae CUDA y pesa varios GB
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install --no-cache-dir -r requirements.txt

ENV PYTHONIOENCODING=utf-8 \
    PYTHONPATH=/proyecto/src \
    TABPFN_DISABLE_TELEMETRY=1
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--IdentityProvider.token=", "--ServerApp.root_dir=/proyecto"]
