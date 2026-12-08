"""Transformada Discreta de Fourier (DFT/IDFT) por definicion y analisis espectral."""

from numbers import Integral

import numpy as np

from psi_lab.lab1.muestreo import _validar_fs

""" DFT por definicion, O(N^2): X[k] = sum_n x[n] exp(-2j pi k n / N).
    Entradas:
        x: señal 1D real o compleja de largo N
    Salidas:
        arreglo complejo X de largo N
"""
def dft(x):
    return _transformada_por_definicion(x, inversa=False)

""" DFT inversa por definicion
    Entradas:
        X: espectro 1D de largo N
    Salidas:
        arreglo complejo x de largo N
"""
def idft(X):
    return _transformada_por_definicion(X, inversa=True)

"""Calcula la DFT o la IDFT por definicion; las dos comparten la misma suma.
    Entradas:
        valores: arreglo 1D de largo N
        inversa: True para la IDFT (cambia el signo del exponente y divide por N)
    Salidas:
        arreglo complejo de largo N
"""
# Aislamos esta parte de la transformación entre muestras y bins para poder usarla y comprobarla por separado.
def _transformada_por_definicion(valores, inversa):
    valores = np.asarray(valores, dtype=complex)
    # La longitud o dimensión se verifica antes de aplicar índices y fórmulas que dependen de ella.
    if valores.ndim != 1:
        raise ValueError("La transformada requiere un arreglo unidimensional.")
    # El caso vacío se resuelve antes de usar N como denominador de las fases.
    n_total = valores.size
    if n_total == 0:
        # La salida vacía conserva el tipo esperado por quien consume este resultado.
        return np.array([], dtype=complex)

    # La grilla de índices sirve tanto para las muestras n como para los bins k.
    indices = np.arange(n_total, dtype=float)
    if inversa:
        # Este caso usa datos o condiciones distintos a los de la rama anterior.
        signo = 2j
    else:
        # La DFT directa usa una rotación negativa; la inversa la deshace con signo positivo.
        signo = -2j
    # Guardamos la fase base por bin; el índice de muestra se aplica al armar cada bloque.
    fase = (signo * np.pi / n_total) * indices
    salida = np.empty(n_total, dtype=complex)
    # Calculamos las mismas sumas por grupos de filas para acotar la memoria
    filas_por_bloque = max(1, 2**20 // n_total)
    for inicio in range(0, n_total, filas_por_bloque):
        # El último bloque puede tener menos filas y debe seguir usando la misma grilla de muestras.
        fin = min(inicio + filas_por_bloque, n_total)
        matriz = np.exp(fase[inicio:fin, None] * indices)
        # Cada fila de la matriz compleja se suma contra toda la señal y produce un coeficiente.
        salida[inicio:fin] = matriz @ valores
    if inversa:
        # La normalización pertenece a la inversa y recupera la escala original de la señal.
        salida /= n_total
    return salida

""" Genera los coeficientes de la ventana temporal de largo n a mano
    Entradas:
        n: largo de la ventana
        nombre: 'rect', 'hann' o 'hamming' (acepta mayusculas y espacios)
    Salidas:
        arreglo float de largo n con los coeficientes de la ventana
"""
# Aislamos esta parte de la transformación entre muestras y bins para poder usarla y comprobarla por separado.
def _obtener_ventana(n, nombre):
    if not isinstance(nombre, str) or nombre.strip().lower() not in ("rect", "hann", "hamming"):
        # Limitamos el nombre a los tres perfiles que implementa esta función.
        raise ValueError("ventana debe ser 'rect', 'hann' o 'hamming'.")
    # Normalizamos el nombre de la ventana; para una muestra, la fase con N−1 no está definida.
    nombre_limpio = nombre.strip().lower()
    if n <= 1:
        # Devolvemos el resultado en el formato que recibe la siguiente etapa de la transformación entre muestras y bins.
        return np.ones(n, dtype=float)

    # Dividimos por N menos uno para que los dos extremos queden a la misma altura
    idx = np.arange(n, dtype=float)
    fase = 2.0 * np.pi * idx / (n - 1)

    if nombre_limpio == "rect":
        # Dejamos un corte brusco para ver cuanta fuga dejan los lobulos laterales
        return np.ones(n, dtype=float)
    if nombre_limpio == "hann":
        # Bajamos a cero en los bordes para que los lobulos laterales pierdan fuerza
        return 0.5 - 0.5 * np.cos(fase)
    # Hamming deja un valor distinto de cero en los extremos y tiene otro perfil de lóbulos.
    return 0.54 - 0.46 * np.cos(fase)

""" Espectro unilateral de amplitud de una señal real, calibrado por sum(w)
    Entradas:
        x: señal real 1D
        fs: frecuencia de muestreo en Hz
        ventana: 'rect', 'hann' o 'hamming'
        nfft: largo de la DFT; None usa len(x) y un valor mayor rellena con ceros
    Salidas:
        freqs: frecuencias de 0 a fs/2 en Hz (nfft // 2 + 1 valores)
        amp: amplitud de cada frecuencia, en las mismas unidades que x
"""
# La tasa de muestreo fija la escala del eje temporal y de los bins.
def espectro(x, fs, ventana="rect", nfft=None):
    fs = _validar_fs(fs)
    # Esta señal de entrada es la referencia para calcular o comprobar la salida.
    x = np.asarray(x)
    if x.ndim != 1 or np.iscomplexobj(x):
        # Esta señal de entrada es la referencia para calcular o comprobar la salida.
        raise ValueError("x debe ser un arreglo real unidimensional.")
    x = x.astype(float)
    # Comprobamos la propiedad de todas las muestras o del arreglo antes de usarlo en la siguiente etapa.
    if not np.all(np.isfinite(x)):
        raise ValueError("x debe contener muestras finitas.")

    # Por defecto la grilla sale del registro observado. Un tamaño mayor solo agrega ceros.
    if nfft is None:
        m_fft = x.size
    # Este caso usa datos o condiciones distintos a los de la rama anterior.
    else:
        # Rechazamos booleanos y tamaños no enteros porque cada bin requiere un índice discreto.
        if isinstance(nfft, bool) or not isinstance(nfft, Integral) or nfft <= 0:
            raise ValueError("nfft debe ser un entero positivo.")
        # El largo de la transformada fija la grilla de bins y el relleno.
        m_fft = int(nfft)
        # Un tamaño menor descartaría datos del registro y cambiaría el experimento.
        if m_fft < x.size:
            raise ValueError("nfft debe ser mayor o igual que len(x).")

    # La longitud o dimensión se verifica antes de aplicar índices y fórmulas que dependen de ella.
    w = _obtener_ventana(x.size, ventana)
    if x.size == 0:
        # La salida vacía conserva el tipo esperado por quien consume este resultado.
        return np.array([], dtype=float), np.array([], dtype=float)
    # La suma permite corregir la ganancia coherente, incluso cuando hay relleno con ceros.
    suma_ventana = w.sum()
    if suma_ventana == 0:
        # Un tono coherente no se puede recuperar dividiendo por una suma de pesos que vale cero.
        raise ValueError("La ventana tiene ganancia coherente nula para este largo.")

    # La ventana actúa sobre las muestras observadas; el relleno solo refina los puntos evaluados.
    x_proc = np.pad(x * w, (0, m_fft - x.size))
    n_un_lado = m_fft // 2 + 1
    # En una grilla de M bins, dos frecuencias vecinas están separadas por fs/M Hz.
    freqs = np.arange(n_un_lado, dtype=float) * (fs / m_fft)
    return freqs, _amplitud_unilateral(dft(x_proc)[:n_un_lado], m_fft, suma_ventana)

""" Pasa los coeficientes de 0 a Nyquist a la amplitud de cada senoidal
    Entradas:
        coeficientes: DFT de 0 a Nyquist
        largo_fft: largo de la DFT completa
        ganancia: suma de los coeficientes de la ventana usada
    Salidas:
        arreglo float de amplitudes, con los bins entre DC y Nyquist multiplicados por 2
"""
def _amplitud_unilateral(coeficientes, largo_fft, ganancia):
    # Dividir por la suma de la ventana recupera la amplitud de un tono alineado con la grilla.
    amp = np.abs(coeficientes) / ganancia
    # Duplicamos solo los bins con par para no contar DC ni Nyquist dos veces
    amp[1 : (largo_fft + 1) // 2] *= 2.0
    return amp
