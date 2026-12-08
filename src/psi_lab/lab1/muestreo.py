"""Muestreo uniforme en el tiempo y calculo de frecuencia aparente (aliasing)."""
import numpy as np

""" Revisa que fs sea una frecuencia valida y la devuelve como float
    Entradas:
        fs: frecuencia de muestreo
    Salidas:
        fs: frecuencia de muestreo como float
"""
def _validar_fs(fs):
    #Solo se acepta un numero real: entero, entero sin signo o flotante(iuf) 
    if not np.isscalar(fs) or np.asarray(fs).dtype.kind not in "iuf":
        raise ValueError("fs debe ser una frecuencia real, positiva y finita.")
    # Convertimos a una escala común antes de comprobar que el paso es finito y positivo.
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        # Una tasa nula, negativa o infinita no define un paso de muestreo positivo y finito.
        raise ValueError("fs debe ser una frecuencia real, positiva y finita.")
    # Los experimentos reciben una tasa de tipo float, incluso si el usuario la dio como entero.
    return fs


""" Evalua fun en n/fs con N = round(fs * duracion). Retorna (t, x).
    Entradas:
        fun: funcion que recibe el arreglo de tiempo y devuelve las muestras
        fs: frecuencia de muestreo
        duracion: duracion de la señal en segundos
    Salidas:
        t: instantes n/fs en s, arreglo de largo n
        x: muestras reales fun(t), arreglo de largo n
"""
def muestrear(fun, fs, duracion):
    fs = _validar_fs(fs)
    # El número de muestras se calcula a partir de una sola duración real, en segundos.
    if not np.isscalar(duracion) or np.asarray(duracion).dtype.kind not in "iuf":
        raise ValueError("duracion debe ser real, finita y no negativa.")
    # La duración en segundos determina la cantidad de muestras observadas.
    duracion = float(duracion)
    # Este producto representa el número de intervalos de muestreo que caben en el registro.
    muestras = fs * duracion
    if duracion < 0 or not np.isfinite(muestras):
        # La cantidad de muestras debe poder convertirse a un índice y representar un intervalo válido.
        raise ValueError("duracion debe ser no negativa y el producto fs * duracion finito.")
    # *Round redonde al par
    n = round(muestras)
    t = np.arange(n, dtype=float) / fs

    # Evaluamos toda la grilla de una vez. Cada instante debe tener una sola muestra real.
    x = np.asarray(fun(t))
    if x.shape != t.shape or np.iscomplexobj(x):
        # Cada instante debe corresponder a un único valor real para formar pares (t, x).
        raise ValueError("fun(t) debe devolver un arreglo real con la misma forma que t.")
    # Verificamos las muestras en el tipo que usarán las operaciones espectrales.
    x = x.astype(float)
    if not np.all(np.isfinite(x)):
        # Los valores no finitos se propagarían a todos los bins al calcular el espectro.
        raise ValueError("fun(t) debe devolver muestras finitas.")
    # Entregamos el eje temporal junto con sus valores para que ambos se puedan graficar directamente.
    return t, x

""" Frecuencia aparente en [0, fs/2] de una senoidal de f Hz muestreada a fs.
    Entradas:
        f: frecuencia real en Hz
        fs: frecuencia de muestreo en Hz
    Salidas:
        frecuencia aparente en Hz, en el rango [0, fs/2]
"""

# La tasa de muestreo fija la escala del eje temporal y de los bins.
def frecuencia_alias(f, fs):
    fs = _validar_fs(fs)
    # La grilla de frecuencias traduce posiciones del espectro a Hz.
    f = np.asarray(f)
    if f.dtype.kind not in "iuf" or not np.all(np.isfinite(f)):
        # El plegado módulo fs necesita frecuencias reales y finitas.
        raise ValueError("f debe contener frecuencias reales finitas.")
    # Llevamos la frecuencia al primer periodo porque un multiplo de la tasa
    # completa vueltas enteras entre muestras
    r = np.mod(np.abs(f.astype(float)), fs)

    # Reflejamos el residuo sobre Nyquist para recuperar la frecuencia aparente
    # que vemos en el lado positivo del espectro
    f_aparente = np.where(r > fs / 2.0, fs - r, r)

    # Una consulta escalar devuelve un número; las consultas vectoriales conservan su forma.
    if np.ndim(f) == 0:
        return float(f_aparente)
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la grilla temporal y el plegado de frecuencias.
    return np.asarray(f_aparente, dtype=float)
