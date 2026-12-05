"""Transformada Discreta de Fourier (DFT/IDFT) por definicion y analisis espectral."""

from numbers import Integral

import numpy as np

from psi_lab.lab1.muestreo import _validar_fs


def dft(x):
    """DFT por definicion, O(N^2): X[k] = sum_n x[n] exp(-2j pi k n / N)."""
    return _transformada_por_definicion(x, inversa=False)


def idft(X):
    """DFT inversa por definicion."""
    return _transformada_por_definicion(X, inversa=True)


def _transformada_por_definicion(valores, inversa):
    valores = np.asarray(valores, dtype=complex)
    if valores.ndim != 1:
        raise ValueError("La transformada requiere un arreglo unidimensional.")
    n_total = valores.size
    if n_total == 0:
        return np.array([], dtype=complex)

    indices = np.arange(n_total, dtype=float)
    signo = 2j if inversa else -2j
    fase = (signo * np.pi / n_total) * indices
    salida = np.empty(n_total, dtype=complex)
    # Evalúa las mismas sumas O(N²) por bloques de filas para acotar la memoria.
    filas_por_bloque = max(1, 2**20 // n_total)
    for inicio in range(0, n_total, filas_por_bloque):
        fin = min(inicio + filas_por_bloque, n_total)
        matriz = np.exp(fase[inicio:fin, None] * indices)
        salida[inicio:fin] = matriz @ valores
    if inversa:
        salida /= n_total
    return salida


def _obtener_ventana(n, nombre):
    """Genera los coeficientes de la ventana temporal de largo n a mano."""
    if not isinstance(nombre, str) or nombre.strip().lower() not in ("rect", "hann", "hamming"):
        raise ValueError("ventana debe ser 'rect', 'hann' o 'hamming'.")
    nombre_limpio = nombre.strip().lower()
    if n <= 1:
        return np.ones(n, dtype=float)

    # Indice temporal normalizado sobre N - 1 para que la ventana sea simetrica
    # extremo a extremo
    idx = np.arange(n, dtype=float)
    fase = 2.0 * np.pi * idx / (n - 1)

    if nombre_limpio == "rect":
        # Ventana rectangular: truncamiento abrupto, lobulo principal mas angosto
        # pero lobulos laterales altos (-13 dB) que producen fuerte fuga espectral.
        return np.ones(n, dtype=float)
    if nombre_limpio == "hann":
        # Ventana de Hann: llega suavemente a cero en los bordes, reduciendo
        # los lobulos laterales
        return 0.5 - 0.5 * np.cos(fase)
    return 0.54 - 0.46 * np.cos(fase)


def espectro(x, fs, ventana="rect", nfft=None):
    """Espectro unilateral de amplitud de una señal real, calibrado por sum(w)."""
    fs = _validar_fs(fs)
    x = np.asarray(x)
    if x.ndim != 1 or np.iscomplexobj(x):
        raise ValueError("x debe ser un arreglo real unidimensional.")
    x = x.astype(float)
    if not np.all(np.isfinite(x)):
        raise ValueError("x debe contener muestras finitas.")

    if nfft is None:
        m_fft = x.size
    else:
        if isinstance(nfft, bool) or not isinstance(nfft, Integral) or nfft <= 0:
            raise ValueError("nfft debe ser un entero positivo.")
        m_fft = int(nfft)
        if m_fft < x.size:
            raise ValueError("nfft debe ser mayor o igual que len(x).")

    w = _obtener_ventana(x.size, ventana)
    if x.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    suma_ventana = w.sum()
    if suma_ventana == 0:
        raise ValueError("La ventana tiene ganancia coherente nula para este largo.")

    x_proc = np.pad(x * w, (0, m_fft - x.size))
    n_un_lado = m_fft // 2 + 1
    freqs = np.arange(n_un_lado, dtype=float) * (fs / m_fft)
    amp = np.abs(dft(x_proc)[:n_un_lado]) / suma_ventana
    # Duplica la amplitud de pares conjugados. DC y el Nyquist par no tienen par.
    amp[1 : (m_fft + 1) // 2] *= 2.0
    return freqs, amp
