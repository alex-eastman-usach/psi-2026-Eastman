"""Operaciones compartidas para las tablas y figuras del laboratorio."""

import csv

import numpy as np

"""Escribe una tabla CSV en UTF-8.
    Entradas:
        ruta: archivo de salida (Path)
        columnas: nombres de las columnas
        filas: iterable de filas
    Salidas:
        ninguna
"""
def guardar_csv(ruta, columnas, filas):
    # Fijamos la codificacion y los saltos aca para que todas las tablas salgan iguales
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        writer = csv.writer(archivo)
        # La primera fila identifica las columnas y las demás mantienen el orden del informe.
        writer.writerow(columnas)
        writer.writerows(filas)

""" Pasa una amplitud a dB con 20 log10, con un piso de 1e-12 (-240 dB)
    Entradas:
        amplitud: numero o arreglo de amplitudes
    Salidas:
        amplitud en dB, con la misma forma
"""
def amplitud_db(amplitud):
    # Usamos el mismo piso en los graficos para que los ceros no den infinito
    return 20 * np.log10(np.maximum(amplitud, 1e-12))