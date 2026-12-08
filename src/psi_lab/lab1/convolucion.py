"""Convolucion lineal discreta por definicion directa y mediante FFT."""

import numpy as np

""" Algoritmo de Cooley-Tukey radix-2 iterativo implementado solo con NumPy
    Requiere que el largo M de x sea una potencia de 2 (M = 2^p).
    Reduce la complejidad de O(M^2) a O(M log2 M) explotando la simetria y
    periodicidad de los factores de giro W_M^k = exp(-2j * pi * k / M).

    Entradas:
        x: arreglo 1D de largo M, potencia de 2
        inversa: True para la FFT inversa (cambia el signo del giro y divide por M)
    Salidas:
        arreglo complejo de largo M
"""
def _fft_radix2(x, inversa=False):
    x_arr = np.asarray(x, dtype=complex)
    m = x_arr.size
    if m <= 1:
        return x_arr.copy()

    p = round(float(np.log2(m)))
    if (1 << p) != m:
        raise ValueError("El largo para _fft_radix2 debe ser potencia de 2.")
    
    # Invertimos el orden de los ejes binarios para agrupar las muestras
    # que van juntas en la primera etapa de mariposas
    x_work = x_arr.reshape((2,) * p).T.copy().ravel()

    # Unimos dos transformadas chicas por etapa hasta completar el largo original
    if inversa:
        signo = 2j
    else:
        signo = -2j
    m_etapa = 2
    while m_etapa <= m:
        mitad = m_etapa // 2
        k = np.arange(mitad, dtype=float)
        giro = np.exp(signo * np.pi * k / m_etapa)

        bloques = x_work.reshape((-1, m_etapa))
        # Mariposa: la mitad par mas y menos la mitad impar rotada por el factor de giro
        u = bloques[:, :mitad]
        v = bloques[:, mitad:] * giro
        x_work = np.hstack([u + v, u - v]).ravel()
        m_etapa *= 2

    if inversa:
        x_work /= m
    return x_work

""" Convolucion lineal completa (largo len(x) + len(h) - 1), por definicion
    Entradas:
        x: señal 1D
        h: respuesta al impulso 1D
    Salidas:
        arreglo float de largo len(x) + len(h) - 1 (vacio si x o h estan vacios)
"""
def convolucion_directa(x, h):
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

""" Misma convolucion lineal, via el teorema de la convolucion
    Entradas:
        x: señal 1D
        h: respuesta al impulso 1D
    Salidas:
        arreglo float de largo len(x) + len(h) - 1, igual al de convolucion_directa
"""
def convolucion_fft(x, h):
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

""" Devuelve un periodo completo de la convolucion circular mediante FFT propia
    El período es la menor potencia de 2 que admite ambos operandos. Si es menor
    que el largo lineal, la cola se suma al comienzo módulo ese período.
    Con un operando vacío, devuelve un arreglo vacío.

    Entradas:
        x: señal 1D
        h: respuesta al impulso 1D
    Salidas:
        arreglo float con un periodo, de largo la menor potencia de 2 >= max(len(x), len(h))
"""
def convolucion_circular_fft(x, h):
    x_arr = np.asarray(x, dtype=float)
    h_arr = np.asarray(h, dtype=float)
    if x_arr.ndim != 1 or h_arr.ndim != 1:
        raise ValueError("x y h deben ser arreglos unidimensionales.")
    if x_arr.size == 0 or h_arr.size == 0:
        return np.array([], dtype=float)
    # El periodo cabe cada operando, pero puede no cubrir el largo lineal y plegar la cola
    return _convolucion_por_periodo(x_arr, h_arr, max(x_arr.size, h_arr.size))

""" Convoluciona en un periodo potencia de 2 multiplicando las FFT de x y h
    Entradas:
        x: señal 1D float
        h: respuesta al impulso 1D float
        largo_minimo: el periodo es la menor potencia de 2 que lo cubre
    Salidas:
        arreglo float de largo igual al periodo
"""
def _convolucion_por_periodo(x, h, largo_minimo):
    # bit_length entrega la menor potencia de 2 mayor o igual que largo_minimo
    periodo = 1 << (largo_minimo - 1).bit_length()
    x_pad = np.pad(x, (0, periodo - x.size))
    h_pad = np.pad(h, (0, periodo - h.size))
    producto = _fft_radix2(x_pad) * _fft_radix2(h_pad)
    return np.real(_fft_radix2(producto, inversa=True))
