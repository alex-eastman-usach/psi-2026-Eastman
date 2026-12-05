"""Muestreo uniforme en el tiempo y calculo de frecuencia aparente (aliasing)."""
import numpy as np


def _validar_fs(fs):
    if not np.isscalar(fs) or np.asarray(fs).dtype.kind not in "iuf":
        raise ValueError("fs debe ser una frecuencia real, positiva y finita.")
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs debe ser una frecuencia real, positiva y finita.")
    return fs


def muestrear(fun, fs, duracion):
    """Evalúa fun en n/fs con N = round(fs * duracion). Retorna (t, x)."""
    fs = _validar_fs(fs)
    if not np.isscalar(duracion) or np.asarray(duracion).dtype.kind not in "iuf":
        raise ValueError("duracion debe ser real, finita y no negativa.")
    duracion = float(duracion)
    muestras = fs * duracion
    if duracion < 0 or not np.isfinite(muestras):
        raise ValueError("duracion debe ser no negativa y el producto fs * duracion finito.")
    n = round(muestras)
    t = np.arange(n, dtype=float) / fs

    x = np.asarray(fun(t))
    if x.shape != t.shape or np.iscomplexobj(x):
        raise ValueError("fun(t) debe devolver un arreglo real con la misma forma que t.")
    x = x.astype(float)
    if not np.all(np.isfinite(x)):
        raise ValueError("fun(t) debe devolver muestras finitas.")
    return t, x


def frecuencia_alias(f, fs):
    """Frecuencia aparente en [0, fs/2] de una senoidal de f Hz muestreada a fs."""
    fs = _validar_fs(fs)
    f = np.asarray(f)
    if f.dtype.kind not in "iuf" or not np.all(np.isfinite(f)):
        raise ValueError("f debe contener frecuencias reales finitas.")
    # Al muestrear cos(2*pi*f*t) en t = n/fs se obtiene cos(2*pi*(f/fs)*n).
    # Como la exponencial discreta es periodica cada multiplo entero de fs y
    # el coseno es una funcion par (cos(-x) = cos(x)), cualquier frecuencia f
    # fuera de la banda base [0, fs/2] se pliega sobre dicho intervalo.
    #
    # Paso 1: llevamos |f| al intervalo principal [0, fs) mediante el modulo fs.
    r = np.mod(np.abs(f.astype(float)), fs)

    # Paso 2: si el residuo supera la frecuencia de Nyquist (fs / 2), la componente
    # cae en la mitad superior del periodo espectral y se refleja como fs - r
    # (correspondiente al conjugado de frecuencia negativa).
    f_aparente = np.where(r > fs / 2.0, fs - r, r)

    if np.ndim(f) == 0:
        return float(f_aparente)
    return np.asarray(f_aparente, dtype=float)
