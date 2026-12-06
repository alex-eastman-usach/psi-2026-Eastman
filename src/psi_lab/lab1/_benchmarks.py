"""Mediciones de los experimentos, separadas de los algoritmos del laboratorio."""

from statistics import median
from time import perf_counter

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


def medir_transformadas(x, fft_referencia):
    """Compara los tiempos de la DFT propia y una FFT sobre la misma entrada."""
    return mediana_tiempo(dft, x), mediana_tiempo(fft_referencia, x, llamadas=32)
