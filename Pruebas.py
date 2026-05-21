import torch
import numpy as np
import matplotlib.pyplot as plt

L = 32  # Longitud de la serie temporal
B, H, C = 1, 1, 1  # Batch size, número de cabezas, número de canales

# Generamos una serie temporal con dos frecuencias distintas
t = np.linspace(0, 2 * np.pi, L)
series = np.sin(2 * t) + 0.5 * np.cos(4 * t)  # Suma de dos ondas sinusoidales

# Expandimos para que tenga la forma de queries y keys en el modelo (B, H, C, L)
queries = torch.tensor(series).float().unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (B, H, C, L)
keys = queries.clone()

# Aplicamos la Transformada de Fourier (FFT) a queries y keys
q_fft = torch.fft.rfft(queries, dim=-1)
k_fft = torch.fft.rfft(keys, dim=-1)

# Producto punto en el dominio de Fourier
res = q_fft * torch.conj(k_fft)

# Aplicamos la Transformada Inversa de Fourier (IFFT) para volver al dominio del tiempo
corr = torch.fft.irfft(res, dim=-1)

# Visualizamos la serie original y la correlación obtenida
fig, ax = plt.subplots(2, 1, figsize=(10, 6))

# Gráfico de la serie original
ax[0].plot(series, label="Serie Temporal (Seno + Coseno)", marker="o")
ax[0].set_title("Serie Temporal Original")
ax[0].legend()

# Gráfico de la correlación obtenida con FFT
ax[1].plot(corr[0, 0, 0].numpy(), label="Correlación (corr)", marker="o", color='red')
ax[1].set_title("Correlación Temporal obtenida con FFT")
ax[1].legend()

plt.tight_layout()
plt.show()
