"""Operaciones compartidas para las tablas y figuras del laboratorio."""

import csv

import numpy as np


def guardar_csv(ruta, columnas, filas):
    # Fijamos la codificacion y los saltos aca para que todas las tablas salgan iguales
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        writer = csv.writer(archivo)
        writer.writerow(columnas)
        writer.writerows(filas)


def amplitud_db(amplitud):
    # Usamos el mismo piso en los graficos para que los ceros no den infinito
    return 20 * np.log10(np.maximum(amplitud, 1e-12))
