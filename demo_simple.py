"""
Demo Simple de TensorFlow
==========================

Este script demuestra los conceptos básicos de TensorFlow:
1. Operaciones con tensores
2. Creación de un modelo simple de regresión lineal
3. Entrenamiento y predicción

Requisitos:
    pip install tensorflow numpy matplotlib
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

# Crear directorio de salida si no existe
output_dir = 'output'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("=" * 60)
print("DEMO SIMPLE DE TENSORFLOW")
print("=" * 60)
print(f"Versión de TensorFlow: {tf.__version__}\n")


# ============================================================================
# PARTE 1: OPERACIONES BÁSICAS CON TENSORES
# ============================================================================
print("\n" + "=" * 60)
print("PARTE 1: OPERACIONES BÁSICAS CON TENSORES")
print("=" * 60)

# Crear tensores
escalar = tf.constant(5)
vector = tf.constant([1, 2, 3, 4])
matriz = tf.constant([[1, 2], [3, 4]])
tensor_3d = tf.constant([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])

print("\n1. Tipos de tensores:")
print(f"   Escalar (0D): {escalar.numpy()}")
print(f"   Vector (1D): {vector.numpy()}")
print(f"   Matriz (2D):\n{matriz.numpy()}")
print(f"   Tensor 3D shape: {tensor_3d.shape}")

# Operaciones matemáticas
a = tf.constant([1, 2, 3])
b = tf.constant([4, 5, 6])

suma = tf.add(a, b)
multiplicacion = tf.multiply(a, b)
producto_punto = tf.reduce_sum(tf.multiply(a, b))

print("\n2. Operaciones matemáticas:")
print(f"   a = {a.numpy()}")
print(f"   b = {b.numpy()}")
print(f"   a + b = {suma.numpy()}")
print(f"   a * b = {multiplicacion.numpy()}")
print(f"   a · b (producto punto) = {producto_punto.numpy()}")


# ============================================================================
# PARTE 2: MODELO DE REGRESIÓN LINEAL SIMPLE
# ============================================================================
print("\n" + "=" * 60)
print("PARTE 2: MODELO DE REGRESIÓN LINEAL")
print("=" * 60)

# Generar datos sintéticos: y = 2x + 1 + ruido
np.random.seed(42)
X_train = np.linspace(0, 10, 100).astype(np.float32)
y_train = 2 * X_train + 1 + np.random.normal(0, 1, 100).astype(np.float32)

print(f"\n1. Datos generados:")
print(f"   Número de muestras: {len(X_train)}")
print(f"   Relación real: y = 2x + 1 + ruido")

# Crear modelo usando Keras Sequential API
modelo = tf.keras.Sequential([
    tf.keras.layers.Dense(units=1, input_shape=[1], name='capa_densa')
])

# Compilar el modelo
modelo.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='mean_squared_error',
    metrics=['mae']
)

print("\n2. Arquitectura del modelo:")
modelo.summary()

# Entrenar el modelo
print("\n3. Entrenando el modelo...")
historia = modelo.fit(
    X_train, 
    y_train, 
    epochs=50, 
    verbose=0,
    validation_split=0.2
)

print(f"   Entrenamiento completado!")
print(f"   Loss final: {historia.history['loss'][-1]:.4f}")
print(f"   MAE final: {historia.history['mae'][-1]:.4f}")

# Obtener los parámetros aprendidos
pesos = modelo.layers[0].get_weights()
w = pesos[0][0][0]
b = pesos[1][0]

print(f"\n4. Parámetros aprendidos:")
print(f"   Peso (w): {w:.4f} (esperado: ~2.0)")
print(f"   Sesgo (b): {b:.4f} (esperado: ~1.0)")

# Hacer predicciones
X_test = np.array([0, 5, 10], dtype=np.float32)
predicciones = modelo.predict(X_test, verbose=0)

print(f"\n5. Predicciones:")
for x, y_pred in zip(X_test, predicciones):
    y_real = 2 * x + 1
    print(f"   x={x:.1f} -> predicción={y_pred[0]:.2f}, real={y_real:.2f}")


# ============================================================================
# PARTE 3: CLASIFICACIÓN CON RED NEURONAL SIMPLE
# ============================================================================
print("\n" + "=" * 60)
print("PARTE 3: CLASIFICACIÓN BINARIA")
print("=" * 60)

# Generar datos para clasificación (círculos concéntricos)
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

X, y = make_circles(n_samples=1000, noise=0.1, factor=0.5, random_state=42)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n1. Datos generados:")
print(f"   Muestras de entrenamiento: {len(X_train_clf)}")
print(f"   Muestras de prueba: {len(X_test_clf)}")
print(f"   Clases: {np.unique(y)}")

# Crear red neuronal
modelo_clf = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=[2], name='capa_oculta_1'),
    tf.keras.layers.Dense(8, activation='relu', name='capa_oculta_2'),
    tf.keras.layers.Dense(1, activation='sigmoid', name='capa_salida')
])

# Compilar
modelo_clf.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n2. Arquitectura del modelo:")
modelo_clf.summary()

# Entrenar
print("\n3. Entrenando el modelo...")
historia_clf = modelo_clf.fit(
    X_train_clf, 
    y_train_clf,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

# Evaluar
loss, accuracy = modelo_clf.evaluate(X_test_clf, y_test_clf, verbose=0)

print(f"\n4. Resultados en conjunto de prueba:")
print(f"   Loss: {loss:.4f}")
print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")


# ============================================================================
# PARTE 4: VISUALIZACIÓN
# ============================================================================
print("\n" + "=" * 60)
print("PARTE 4: GENERANDO VISUALIZACIONES")
print("=" * 60)

# Crear figura con subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Demo de TensorFlow - Visualizaciones', fontsize=16, fontweight='bold')

# 1. Datos y predicción de regresión lineal
ax1 = axes[0, 0]
ax1.scatter(X_train, y_train, alpha=0.5, label='Datos de entrenamiento')
X_line = np.linspace(0, 10, 100)
y_line = modelo.predict(X_line, verbose=0)
ax1.plot(X_line, y_line, 'r-', linewidth=2, label=f'Modelo: y={w:.2f}x+{b:.2f}')
ax1.set_xlabel('X')
ax1.set_ylabel('y')
ax1.set_title('Regresión Lineal')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Historial de entrenamiento (regresión)
ax2 = axes[0, 1]
ax2.plot(historia.history['loss'], label='Loss (entrenamiento)')
ax2.plot(historia.history['val_loss'], label='Loss (validación)')
ax2.set_xlabel('Época')
ax2.set_ylabel('Loss')
ax2.set_title('Historial de Entrenamiento - Regresión')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Datos de clasificación
ax3 = axes[1, 0]
scatter = ax3.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.6, edgecolors='k')
ax3.set_xlabel('Feature 1')
ax3.set_ylabel('Feature 2')
ax3.set_title('Datos de Clasificación')
plt.colorbar(scatter, ax=ax3, label='Clase')
ax3.grid(True, alpha=0.3)

# 4. Historial de entrenamiento (clasificación)
ax4 = axes[1, 1]
ax4.plot(historia_clf.history['accuracy'], label='Accuracy (entrenamiento)')
ax4.plot(historia_clf.history['val_accuracy'], label='Accuracy (validación)')
ax4.set_xlabel('Época')
ax4.set_ylabel('Accuracy')
ax4.set_title('Historial de Entrenamiento - Clasificación')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
output_path = os.path.join(output_dir, 'demo_tensorflow_resultados.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n   Gráficos guardados en: {output_path}")


# ============================================================================
# RESUMEN FINAL
# ============================================================================
print("\n" + "=" * 60)
print("RESUMEN DEL DEMO")
print("=" * 60)
print("""
Este demo ha cubierto:

1. TENSORES: Operaciones básicas con tensores de diferentes dimensiones
   - Escalares, vectores, matrices y tensores n-dimensionales
   - Operaciones matemáticas fundamentales

2. REGRESIÓN LINEAL: Modelo simple para predecir valores continuos
   - Generación de datos sintéticos
   - Creación y entrenamiento de modelo
   - Evaluación de parámetros aprendidos

3. CLASIFICACIÓN: Red neuronal para clasificación binaria
   - Datos con patrones no lineales
   - Red neuronal con capas ocultas
   - Funciones de activación (ReLU, Sigmoid)

4. VISUALIZACIÓN: Gráficos de resultados y métricas
   - Datos y predicciones
   - Historial de entrenamiento
   - Evaluación de rendimiento

Próximos pasos sugeridos:
- Experimentar con diferentes arquitecturas de red
- Probar con datasets reales (MNIST, CIFAR-10)
- Explorar redes convolucionales (CNN) para imágenes
- Implementar redes recurrentes (RNN) para secuencias
""")

print("=" * 60)
print("DEMO COMPLETADO")
print("=" * 60)
