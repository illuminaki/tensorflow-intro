# TensorFlow - Introducción Teórica

Este repositorio contiene material teórico sobre TensorFlow, la biblioteca de aprendizaje automático de código abierto desarrollada por Google.

## Contenido del Repositorio

### Documentación
- **README.md**: Este archivo con instrucciones de uso
- **tensorflow-teoria.md**: Documento teórico completo sobre TensorFlow (19KB)
- **output/README.md**: Guía para interpretar los resultados del demo

### Código y Demo
- **demo_simple.py**: Demo práctico con ejemplos de TensorFlow
- **requirements.txt**: Dependencias necesarias (TensorFlow, NumPy, Matplotlib, Scikit-learn)

### Docker
- **Dockerfile**: Configuración para contenedor Docker
- **docker-compose.yml**: Orquestación simplificada con Docker Compose

### Resultados
- **output/**: Directorio donde se guardan las visualizaciones generadas
  - `demo_tensorflow_resultados.png`: Gráficos de los modelos entrenados

## Cómo Usar Este Repositorio

### Requisitos Previos

Este es un repositorio teórico que no requiere instalación de software. Solo necesitas:

- Un navegador web o lector de Markdown
- Editor de texto (VS Code, Sublime Text, etc.) para visualizar los archivos `.md`

### Visualización de los Archivos

#### Opción 1: Desde tu Editor de Código

1. Abre el repositorio en tu editor favorito:
   ```bash
   cd /home/sebastian-agudelo/Documentos/code/tensorflow-intro
   code .  # Si usas VS Code
   ```

2. Abre el archivo `tensorflow-teoria.md` para leer el contenido teórico

3. La mayoría de editores modernos tienen vista previa de Markdown:
   - **VS Code**: `Ctrl+Shift+V` o clic en el ícono de vista previa
   - **Atom**: `Ctrl+Shift+M`
   - **Sublime Text**: Instala el plugin "Markdown Preview"

#### Opción 2: Desde GitHub (si subes el repo)

1. Sube el repositorio a GitHub:
   ```bash
   git add .
   git commit -m "Agregar documentación teórica de TensorFlow"
   git push origin main
   ```

2. Los archivos `.md` se renderizarán automáticamente en la interfaz web

#### Opción 3: Convertir a PDF

Si prefieres leer en formato PDF:

```bash
# Instalar pandoc (si no lo tienes)
sudo apt-get install pandoc  # Linux
brew install pandoc          # macOS

# Convertir a PDF
pandoc tensorflow-teoria.md -o tensorflow-teoria.pdf
```

## Estructura de Aprendizaje Recomendada

1. **Comienza con la teoría**: Lee `tensorflow-teoria.md` de principio a fin
2. **Toma notas**: Anota conceptos clave y dudas
3. **Investiga ejemplos**: Busca ejemplos prácticos en línea para complementar
4. **Experimenta**: Una vez comprendida la teoría, instala TensorFlow y prueba ejemplos

## Recursos Adicionales

- [Documentación Oficial de TensorFlow](https://www.tensorflow.org/)
- [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)
- [TensorFlow en GitHub](https://github.com/tensorflow/tensorflow)
- [Curso de TensorFlow en Coursera](https://www.coursera.org/specializations/tensorflow-in-practice)

## Ejecutar el Demo Práctico

Este repositorio incluye un demo simple que demuestra los conceptos básicos de TensorFlow.

### Opción 1: Usando Docker Compose (Recomendado)

```bash
# Construir y ejecutar el demo
docker compose up --build

# O si tienes la versión antigua de docker-compose
docker-compose up --build

# Para ejecutar en segundo plano
docker compose up -d

# Ver logs
docker compose logs -f

# Detener y limpiar
docker compose down
```

**Ventajas:**
- No necesitas instalar Python ni dependencias localmente
- Los gráficos generados se guardan automáticamente en `./output/` de tu máquina
- Entorno reproducible y aislado

### Opción 2: Usando Docker directamente

```bash
# Construir la imagen
docker build -t tensorflow-demo .

# Ejecutar el demo con volumen para guardar resultados
docker run --rm -v $(pwd)/output:/app/output tensorflow-demo
```

### Opción 3: Instalación Local

```bash
# Crear un entorno virtual (recomendado)
python3 -m venv venv
source venv/bin/activate  # En Linux/Mac
# venv\Scripts\activate   # En Windows

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar el demo
python demo_simple.py
```

### Qué incluye el demo:

1. **Operaciones con Tensores**: Ejemplos de tensores 0D, 1D, 2D y 3D
2. **Regresión Lineal**: Modelo simple que aprende la relación y = 2x + 1
3. **Clasificación Binaria**: Red neuronal para clasificar datos no lineales
4. **Visualizaciones**: Gráficos de resultados guardados en `output/demo_tensorflow_resultados.png`

### Resultados

Después de ejecutar el demo, encontrarás:
- **Salida en consola**: Métricas, arquitectura del modelo y resultados
- **Gráficos**: Archivo `output/demo_tensorflow_resultados.png` con 4 visualizaciones:
  - Datos y línea de regresión aprendida
  - Historial de loss durante entrenamiento
  - Distribución de datos de clasificación
  - Historial de accuracy durante entrenamiento

Para una explicación detallada de cómo interpretar los resultados, consulta [`output/README.md`](output/README.md).

## Próximos Pasos

Después de estudiar la teoría y ejecutar el demo, considera:

1. **Experimentar con el demo**: Modifica parámetros y observa los cambios

2. **Probar datasets reales**: MNIST, CIFAR-10, Fashion-MNIST

3. **Explorar TensorFlow Playground**: Herramienta visual interactiva para entender redes neuronales

4. **Construir tu primer proyecto**: Aplica lo aprendido en un problema real

## Contribuciones

Si encuentras errores o quieres mejorar el contenido teórico:

1. Haz un fork del repositorio
2. Crea una rama con tus cambios
3. Envía un pull request

## Licencia

Este material es de uso educativo y libre distribución.

## Autor

Creado como recurso educativo para aprender TensorFlow desde cero.

---

**¡Feliz aprendizaje!**
