"""Convolucion lineal discreta por definicion directa y mediante FFT."""

import numpy as np


def _fft_radix2(x, inversa=False):
    """Algoritmo de Cooley-Tukey radix-2 iterativo implementado solo con NumPy.

    Requiere que el largo M de x sea una potencia de 2 (M = 2^p).
    Reduce la complejidad de O(M^2) a O(M log2 M) explotando la simetria y
    periodicidad de los factores de giro W_M^k = exp(-2j * pi * k / M).
    """
    x_arr = np.asarray(x, dtype=complex)
    m = x_arr.size
    if m <= 1:
        return x_arr.copy()

    # Invertimos el orden de los ejes binarios para agrupar las muestras
    # que van juntas en la primera etapa de mariposas
    p = round(float(np.log2(m)))
    if (1 << p) != m:
        raise ValueError("El largo para _fft_radix2 debe ser potencia de 2.")

    x_work = x_arr.reshape((2,) * p).T.copy().ravel()

    # Unimos dos transformadas chicas por etapa hasta completar el largo original
    signo = 2j if inversa else -2j
    m_etapa = 2
    while m_etapa <= m:
        mitad = m_etapa // 2
        k = np.arange(mitad, dtype=float)
        giro = np.exp(signo * np.pi * k / m_etapa)

        bloques = x_work.reshape((-1, m_etapa))
        u = bloques[:, :mitad]
        v = bloques[:, mitad:] * giro
        x_work = np.hstack([u + v, u - v]).ravel()
        m_etapa *= 2

    if inversa:
        x_work /= m
    return x_work


def convolucion_directa(x, h):
    """Convolucion lineal completa (largo len(x) + len(h) - 1), por definicion."""
    # Pensamos la suma como copias desplazadas de la entrada
    # para multiplicar cada copia entera por un solo coeficiente
    x_arr = np.asarray(x, dtype=float)
    h_arr = np.asarray(h, dtype=float)
    n_x = x_arr.size
    n_h = h_arr.size

    if n_x == 0 or n_h == 0:
        return np.array([], dtype=float)

    largo_salida = n_x + n_h - 1
    y = np.zeros(largo_salida, dtype=float)

    for k in range(n_h):
        y[k : k + n_x] += h_arr[k] * x_arr

    return y


def convolucion_fft(x, h):
    """Misma convolucion lineal, via el teorema de la convolucion."""
    # Rellenamos ambos arreglos hasta cubrir el largo lineal
    # para evitar que la cola vuelva al inicio por la periodicidad de la DFT
    x_arr = np.asarray(x, dtype=float)
    h_arr = np.asarray(h, dtype=float)
    n_x = x_arr.size
    n_h = h_arr.size

    if n_x == 0 or n_h == 0:
        return np.array([], dtype=float)

    largo_lineal = n_x + n_h - 1
    return _convolucion_por_periodo(x_arr, h_arr, largo_lineal)[:largo_lineal]


def convolucion_circular_fft(x, h):
    """Devuelve un período completo de la convolución circular mediante FFT propia.

    El período es la menor potencia de 2 que admite ambos operandos. Si es menor
    que el largo lineal, la cola se suma al comienzo módulo ese período.
    Con un operando vacío, devuelve un arreglo vacío.
    """
    x_arr = np.asarray(x, dtype=float)
    h_arr = np.asarray(h, dtype=float)
    if x_arr.ndim != 1 or h_arr.ndim != 1:
        raise ValueError("x y h deben ser arreglos unidimensionales.")
    if x_arr.size == 0 or h_arr.size == 0:
        return np.array([], dtype=float)
    return _convolucion_por_periodo(x_arr, h_arr, max(x_arr.size, h_arr.size))


def _convolucion_por_periodo(x, h, largo_minimo):
    # Compartimos el calculo FFT porque el plegado solo depende del periodo elegido
    periodo = 1 << (largo_minimo - 1).bit_length()
    x_pad = np.pad(x, (0, periodo - x.size))
    h_pad = np.pad(h, (0, periodo - h.size))
    producto = _fft_radix2(x_pad) * _fft_radix2(h_pad)
    return np.real(_fft_radix2(producto, inversa=True))
