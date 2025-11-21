FROM python:3.10-slim

# Establecer directorio de trabajo
WORKDIR /app

# Copiar archivos de requisitos
COPY requirements.txt .

# Instalar dependencias
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el demo
COPY demo_simple.py .

# Comando por defecto
CMD ["python", "demo_simple.py"]
