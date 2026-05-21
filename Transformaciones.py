import pandas as pd
import numpy as np
import pywt
import matplotlib.pyplot as plt

def wavelet_analysis(x, fs):

    # Asegurar que x es numpy array
    x = np.asarray(x)
    N = len(x)
    t = np.arange(N) / fs  # Eje de tiempo

    # ----------------------------------------------------------------------
    # 1. rFFT
    # ----------------------------------------------------------------------
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    X_mag = np.abs(X)

    # ----------------------------------------------------------------------
    # 2. Transformada Wavelet Continua (Morlet)
    # ----------------------------------------------------------------------
    num_scales = 64
    scales = np.arange(1, num_scales)
    coef_cwt, freqs_cwt = pywt.cwt(x, scales, 'morl', sampling_period=1.0 / fs)

    # ----------------------------------------------------------------------
    # 3. Transformada Wavelet Discreta (DWT) con niveles calculados automáticamente
    # ----------------------------------------------------------------------
    # Elegir el wavelet
    wavelet = 'db4'
    # Calcular el número máximo de niveles posible dada la longitud de la señal
    max_level = pywt.dwt_max_level(data_len=N, filter_len=pywt.Wavelet(wavelet).dec_len)

    # Descomponer la señal en coeficientes wavelet
    coeffs = pywt.wavedec(x, wavelet, level=max_level)

    # Reconstruir la aproximación en el último nivel (coeficiente de aproximación)
    # - El primer elemento de 'coeffs' corresponde a la aproximación de más alto nivel
    approx_coeffs = [coeffs[0]] + [None]*max_level
    approx_signal = pywt.waverec(approx_coeffs, wavelet)
    # Reconstruir cada detalle por separado
    details = []
    detail_coeffs = [None] * (max_level + 1)
    for i in range(1, max_level + 1):

        # Solo asignamos si el coeficiente no está vacío
        if coeffs[i] is not None and len(coeffs[i]) > 0:
            detail_coeffs[i] = coeffs[i]
            print(f'Dentro del loop {i}', detail_coeffs)
            print(f"Reconstruyendo detalle de nivel {i}")  # Depuración
            # Reconstruimos solo si hay coeficientes válidos
            detail_signal = pywt.waverec(detail_coeffs, wavelet)
            details.append(detail_signal)
        else:
            print(f"Saltando nivel {i}, coeficiente vacío")

    # ----------------------------------------------------------------------
    # 4. Graficar resultados
    # ----------------------------------------------------------------------
    plt.figure(figsize=(12, 10))

    # (a) Señal original vs. tiempo
    plt.subplot(max_level + 2, 1, 1)
    plt.plot(t, x, label='Señal original')
    plt.xlabel('Tiempo [s]')
    plt.ylabel('Amplitud')
    plt.title('Señal en el dominio del tiempo')
    plt.legend()
    plt.grid(True)

    # (b) rFFT (magnitud)
    plt.subplot(max_level + 2, 1, 2)
    plt.plot(freqs, X_mag, color='orange', label='Espectro (rFFT)')
    plt.xlabel('Frecuencia [Hz]')
    plt.ylabel('|X(f)|')
    plt.title('Transformada de Fourier Real (magnitud)')
    plt.legend()
    plt.grid(True)

    # (c) Detalles (uno por nivel)
    for i, det_sig in enumerate(details, start=1):
        det_sig = det_sig[:len(t)]
        plt.subplot(max_level + 2, 1, 2 + i)
        plt.plot(t, det_sig, label=f'Detalle nivel {i}')
        plt.ylabel('Amplitud')
        plt.legend()
        plt.grid(True)

    # (d) Aproximación en el último nivel
    index = min(max_level + 3, max_level + 2)
    plt.subplot(max_level + 2, 1, index)
    approx_signal = approx_signal[:len(t)]
    plt.plot(t, approx_signal, label=f'Aproximación nivel {max_level}')
    plt.xlabel('Tiempo [s]')
    plt.ylabel('Amplitud')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.imshow(np.abs(coef_cwt), aspect='auto', extent=[0, N, freqs_cwt[-1], freqs_cwt[0]], cmap='jet')
    plt.colorbar(label="Magnitud de la CWT")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Frecuencia (Hz)")
    plt.title("Mapa Tiempo-Frecuencia - Transformada Wavelet Continua (CWT)")

    plt.show()
# --------------------------------------------------------------------------
# EJEMPLO DE USO (con señal simulada o datos reales):
# --------------------------------------------------------------------------
if __name__ == "__main__":
    # Cargar los datos
    data = pd.read_csv("market_data_final.csv")

    # Convertir a numérico (forzando errores a NaN)
    data["AAPL_Price"] = pd.to_numeric(data["AAPL_Price"], errors='coerce')

    # Eliminar NaN y convertir a numpy array de tipo float
    data = data["AAPL_Price"].dropna().to_numpy(dtype=np.float64)

    # Tomar un segmento de la señal para ejemplo (si quieres ~600 datos)
    data = data[6050:6100]  # Ajusta según lo necesites

    # Frecuencia de muestreo (en este caso 1 dato/día, por ejemplo)
    fs = 1

    # Llamar a la función de análisis
    wavelet_analysis(data, fs)
