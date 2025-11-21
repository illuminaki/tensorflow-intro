# Resultados del Demo de TensorFlow

Este directorio contiene las visualizaciones generadas por el script `demo_simple.py`.

## Archivos Generados

### demo_tensorflow_resultados.png

Imagen con 4 gráficos que muestran:

#### 1. Regresión Lineal (Superior Izquierda)
- **Puntos azules**: Datos de entrenamiento con ruido
- **Línea roja**: Modelo aprendido (y = wx + b)
- **Objetivo**: El modelo aprende la relación y = 2x + 1

**Interpretación**: Si la línea roja pasa cerca de los puntos, el modelo aprendió correctamente.

#### 2. Historial de Entrenamiento - Regresión (Superior Derecha)
- **Eje X**: Número de épocas (iteraciones)
- **Eje Y**: Loss (error del modelo)
- **Línea azul**: Loss en datos de entrenamiento
- **Línea naranja**: Loss en datos de validación

**Interpretación**: 
- El loss debe disminuir con el tiempo
- Si ambas líneas convergen, el modelo está aprendiendo bien
- Si la línea de validación sube mientras la de entrenamiento baja, hay overfitting

#### 3. Datos de Clasificación (Inferior Izquierda)
- **Puntos amarillos y morados**: Dos clases diferentes
- **Patrón**: Círculos concéntricos (no linealmente separables)

**Interpretación**: Este patrón requiere una red neuronal con capas ocultas para ser clasificado correctamente.

#### 4. Historial de Entrenamiento - Clasificación (Inferior Derecha)
- **Eje X**: Número de épocas
- **Eje Y**: Accuracy (precisión del modelo)
- **Línea azul**: Accuracy en entrenamiento
- **Línea naranja**: Accuracy en validación

**Interpretación**:
- El accuracy debe aumentar con el tiempo
- Valores cercanos a 1.0 (100%) indican buen rendimiento
- La diferencia entre entrenamiento y validación indica generalización

## Métricas Esperadas

Después de ejecutar el demo, deberías ver:

### Regresión Lineal
- **Peso (w)**: ~2.0 (valor real)
- **Sesgo (b)**: ~1.0 (valor real)
- **Loss final**: < 1.5

### Clasificación Binaria
- **Accuracy**: > 95%
- **Loss**: < 0.15

## Cómo Interpretar los Resultados

### Buenos Resultados
- Loss disminuye consistentemente
- Accuracy aumenta y se estabiliza
- Poca diferencia entre entrenamiento y validación

### Señales de Problemas

**Overfitting (Sobreajuste)**:
- Loss de entrenamiento muy bajo, validación alto
- Gran diferencia entre accuracy de entrenamiento y validación

**Underfitting (Subajuste)**:
- Loss alto en ambos conjuntos
- Accuracy bajo en ambos conjuntos
- El modelo no aprende los patrones

**Inestabilidad**:
- Métricas fluctúan mucho
- No hay convergencia
- Puede requerir ajustar learning rate

## Experimentación

Para modificar el comportamiento del demo, puedes ajustar en `demo_simple.py`:

### Regresión Lineal
```python
# Cambiar learning rate
optimizer=tf.keras.optimizers.SGD(learning_rate=0.01)  # Probar 0.001, 0.1

# Cambiar épocas
epochs=50  # Probar 20, 100, 200
```

### Clasificación
```python
# Cambiar arquitectura
tf.keras.layers.Dense(16, activation='relu')  # Probar 8, 32, 64

# Cambiar optimizador
optimizer='adam'  # Probar 'sgd', 'rmsprop'
```

## Notas

- Las imágenes PNG no se suben al repositorio (están en `.gitignore`)
- Cada ejecución genera nuevos resultados con ligeras variaciones debido a la inicialización aleatoria
- Los gráficos se regeneran automáticamente cada vez que ejecutas el demo

---

**Generado por**: demo_simple.py  
**Formato**: PNG (544 KB aprox.)  
**Resolución**: 1800x1500 pixels (150 DPI)
