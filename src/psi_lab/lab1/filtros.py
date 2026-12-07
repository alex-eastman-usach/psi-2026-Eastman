"""Diseño de filtros FIR por ventana y aplicación con retardo compensado."""

from numbers import Integral, Real

import numpy as np

from psi_lab.lab1.convolucion import convolucion_directa
from psi_lab.lab1.dft import _obtener_ventana


def _entero_positivo(valor, nombre):
    if isinstance(valor, bool) or not isinstance(valor, Integral) or valor < 1:
        raise ValueError(f"{nombre} debe ser un entero positivo.")
    return int(valor)


def _real_finito(valor, nombre):
    if isinstance(valor, bool) or not isinstance(valor, Real):
        raise TypeError(f"{nombre} debe ser un número real.")
    try:
        valor = float(valor)
    except OverflowError as error:
        raise ValueError(f"{nombre} está fuera del rango representable.") from error
    if not np.isfinite(valor):
        raise ValueError(f"{nombre} debe ser un número real finito.")
    return valor


def _nyquist(fs):
    nyquist = _real_finito(fs, "fs") / 2
    if nyquist <= 0:
        raise ValueError("fs debe ser positiva y su frecuencia de Nyquist debe ser representable.")
    return nyquist


def _vector(valores, nombre, *, complejo=False):
    arreglo = np.asarray(valores)
    if arreglo.ndim != 1:
        raise ValueError(f"{nombre} debe ser un arreglo unidimensional.")
    if not complejo and np.iscomplexobj(arreglo):
        raise ValueError(f"{nombre} debe contener valores reales.")
    arreglo = np.asarray(arreglo, dtype=complex if complejo else float)
    if not np.all(np.isfinite(arreglo)):
        raise ValueError(f"{nombre} debe contener valores finitos.")
    return arreglo


def fir_pasabajos(fc, fs, n_coef, ventana="hamming"):
    """Diseña un FIR simétrico de corte fc (Hz), con ganancia unitaria en DC."""
    nyquist = _nyquist(fs)
    fc = _real_finito(fc, "fc")
    n_coef = _entero_positivo(n_coef, "n_coef")
    if not 0 < fc < nyquist:
        raise ValueError("fc debe estar entre 0 y fs/2, sin incluir los extremos.")
    if not isinstance(ventana, str) or ventana.strip().lower() not in ("rect", "hann", "hamming"):
        raise ValueError("ventana debe ser 'rect', 'hann' o 'hamming'.")

    indice_centrado = np.arange(n_coef) - (n_coef - 1) / 2
    corte_relativo = fc / nyquist
    h = corte_relativo * np.sinc(corte_relativo * indice_centrado)
    h *= _obtener_ventana(n_coef, ventana)
    # Normalizamos con la suma de los coeficientes para dejar ganancia unitaria en DC
    ganancia_dc = h.sum()
    if abs(ganancia_dc) <= np.finfo(float).eps * np.abs(h).sum():
        raise ValueError("El filtro enventanado carece de una ganancia normalizable en DC.")
    return h / ganancia_dc


def _complemento(h):
    # Pedimos un centro entero para que el impulso quede alineado con el filtro
    if h.size % 2 == 0:
        raise ValueError("La inversión espectral por impulso centrado requiere n_coef impar.")
    complemento = -h
    complemento[h.size // 2] += 1.0
    return complemento


def fir_pasaaltos(fc, fs, n_coef, ventana="hamming"):
    """Diseña un FIR pasaaltos por inversión espectral, con n_coef impar."""
    return _complemento(fir_pasabajos(fc, fs, n_coef, ventana))


def fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Diseña un FIR pasabanda entre f1 y f2 (Hz) por diferencia de pasabajos."""
    f1 = _real_finito(f1, "f1")
    f2 = _real_finito(f2, "f2")
    if f1 >= f2:
        raise ValueError("f1 debe ser menor que f2.")
    return fir_pasabajos(f2, fs, n_coef, ventana) - fir_pasabajos(f1, fs, n_coef, ventana)


def fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming"):
    """Diseña un FIR rechazabanda por complemento del pasabanda, con n_coef impar."""
    return _complemento(fir_pasabanda(f1, f2, fs, n_coef, ventana))


def respuesta_frecuencia(h, fs, n=4096):
    """Devuelve n frecuencias de 0 a fs/2 (Hz), inclusive, y la DTFT compleja.

    Con n=1 evalúa solo DC. Todos los coeficientes de h intervienen para cualquier n.
    """
    nyquist = _nyquist(fs)
    n = _entero_positivo(n, "n")
    h = _vector(h, "h", complejo=True)
    if h.size == 0:
        raise ValueError("h debe contener al menos un coeficiente.")

    fraccion = np.linspace(0, 1, n)
    z = np.exp(-1j * np.pi * fraccion)
    # Evaluamos con Horner para usar todos los coeficientes sin guardar una matriz
    respuesta = np.zeros(n, dtype=complex)
    for coeficiente in h[::-1]:
        respuesta *= z
        respuesta += coeficiente
    return nyquist * fraccion, respuesta


def filtrar(x, h):
    """Filtra x y recorta la convolución completa al centro de h, de largo impar.

    Compensa (len(h)-1)/2 muestras para filtros simétricos. Fuera del intervalo
    observado, la convolución supone que x vale cero.
    """
    x = _vector(x, "x")
    h = _vector(h, "h")
    if h.size == 0 or h.size % 2 == 0:
        raise ValueError("h debe tener un largo impar y positivo para compensar el retardo.")
    # Corremos el inicio del recorte para compensar el retardo del FIR simetrico
    retardo = h.size // 2
    y = convolucion_directa(x, h)
    return y[retardo : retardo + x.size]
