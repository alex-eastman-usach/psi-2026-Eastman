"""Mediciones de los experimentos, separadas de los algoritmos del laboratorio."""

from statistics import median
from time import perf_counter

import numpy as np

from psi_lab.lab1.dft import dft


def mediana_tiempo(funcion, *args, llamadas=1):
    """Calienta con un lote y mide la mediana por llamada de cinco lotes."""
    tiempos = []
    for lote in range(6):
        inicio = perf_counter()
        for _ in range(llamadas):
            funcion(*args)
        if lote:
            tiempos.append((perf_counter() - inicio) / llamadas)
    return median(tiempos)


def medir_transformadas(x):
    """Compara la DFT propia con NumPy únicamente como referencia de tiempo."""
    return mediana_tiempo(dft, x), mediana_tiempo(np.fft.fft, x, llamadas=32)
