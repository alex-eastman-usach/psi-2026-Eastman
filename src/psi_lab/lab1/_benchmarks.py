"""Mediciones de los experimentos, separadas de los algoritmos del laboratorio."""

from statistics import median
from time import perf_counter

from psi_lab.lab1.dft import dft

""" Calienta con un lote y mide la mediana por llamada de cinco lotes
    Entradas:
        funcion: funcion a medir
        args: argumentos que se le pasan a funcion
        llamadas: llamadas por lote
    Salidas:
        mediana del tiempo por llamada, en s
"""
def mediana_tiempo(funcion, *args, llamadas=1):
    tiempos = []
    for lote in range(6):
        inicio = perf_counter()
        for _ in range(llamadas):
            funcion(*args)
        if lote:
            tiempos.append((perf_counter() - inicio) / llamadas)
    return median(tiempos)

""" Compara los tiempos de la DFT propia y una FFT sobre la misma entrada
    Entradas:
        x: senal de entrada
        fft_referencia: FFT a comparar (la propia o np.fft.fft)
    Salidas:
        tupla (tiempo de la DFT, tiempo de la FFT), en s
"""
def medir_transformadas(x, fft_referencia):
    # La FFT tarda microsegundos, asi que la repetimos 32 veces por lote para medirla
    return mediana_tiempo(dft, x), mediana_tiempo(fft_referencia, x, llamadas=32)
