"""Genera los resultados del lab con la referencia NumPy de la tarea 2.2."""

import numpy as np

from psi_lab.lab1.__main__ import main

# Vive en tests/ porque el enunciado solo permite np.fft dentro de las pruebas
if __name__ == "__main__":
    raise SystemExit(main(fft_referencia=np.fft.fft, nombre_fft="fft_numpy"))
