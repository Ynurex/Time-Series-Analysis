# Time Series Analysis — Portafolio de Prácticas

Este repositorio recopila varios scripts y experimentos personales realizados para aprender y practicar análisis de series temporales, redes neuronales y técnicas de procesamiento temporal en Python, usando **PyTorch**, **PyTorch Lightning** y herramientas de análisis frecuencial como la **Transformada de Fourier** y **Wavelets**.

## Estructura del repositorio

- **DOT.py**  
  Implementación manual de un decodificador tipo Transformer con atención e incrustaciones posicionales para modelado de secuencias.

- **FED.py**  
  Experimentos y utilidades relacionadas con PyTorch Lightning y entrenamiento de modelos (estructura base para pruebas rápidas).

- **LST_Siguiente_día.py**  
  Modelo LSTM con PyTorch Lightning para predecir el dato del siguiente día a partir de una ventana de tiempo. Incluye manejo de checkpoints, *early stopping* y búsqueda de tasa de aprendizaje.

- **LSTM-prueba_a_mano.py**  
  Implementación manual de una celda LSTM, sin usar capas de alto nivel, escrita como ejercicio didáctico sobre cómo funcionan internamente las LSTM.

- **LTSM_nn.py**  
  Ejemplo práctico de LSTM básico con PyTorch Lightning, preparado para entrenamiento y predicción sobre datos simulados.

- **NN_practica 2.py**  
  Red neuronal muy sencilla (feedforward), entrenada sobre datos simulados, incluye ajuste del *learning rate*.

- **Pruebas.py**  
  Demostración de correlación en el dominio de Fourier mediante FFT en una serie temporal sintética.

- **PyTorch tutorial.py**  
  Implementación y entrenamiento manual (sin Lightning) de una red neuronal pequeña usando PyTorch puro.

- **Transformaciones.py**  
  Análisis de señales (ej. precios) usando FFT y Wavelet (continua y discreta), incluye visualización detallada de los resultados.

- **wavelet.py**  
  (Archivo preparado para futuras implementaciones).

## Requisitos

Los scripts usan principalmente:

- `torch`
- `lightning`
- `numpy`, `pandas`
- `matplotlib`
- `pywt` (PyWavelets)

> Nota: Algunos scripts cargan un archivo de datos llamado `market_data_final.csv`. Si no está incluido en el repo, deberás proveerlo localmente o adaptar la ruta/entrada de datos.

## Cómo ejecutar

Ejecuta los scripts individualmente, por ejemplo:

```bash
python Transformaciones.py
```

## Motivación

Este repositorio forma parte de mi portafolio abierto, mostrando experimentos y aprendizajes durante mi camino en series temporales y deep learning, total o parcialmente hechos “desde cero” para comprender los conceptos fundamentales.
