"""Catálogo y consultas reproducibles de audio sintético."""

import numpy as np


def generar_catalogo_sintetico(semilla=2026, cantidad=4):
    """Devuelve {identificador: (audio mono float64, fs en Hz)}."""
    fs = 22050
    rng = np.random.default_rng(semilla)
    catalogo = {}
    for numero in range(1, cantidad + 1):
        audio = np.zeros(12 * fs)
        inicio = 0
        while inicio < audio.size:
            largo = min(round(rng.uniform(0.22, 0.43) * fs), audio.size - inicio)
            nota = int(rng.integers(48, 80))
            f = 440 * 2 ** ((nota - 69) / 12)
            fase = 2 * np.pi * f * np.arange(largo) / fs
            envolvente = np.sin(np.pi * np.arange(largo) / largo) ** 2
            tono = np.cos(fase) + 0.6 * np.cos(fase * rng.choice([1.5, 2.0]))
            audio[inicio : inicio + largo] = 0.5 * tono * envolvente
            inicio += largo + round(rng.uniform(0.025, 0.09) * fs)
        catalogo[f"sintetica_{numero}"] = (audio, fs)
    return catalogo


def extraer_fragmento(x, fs, inicio_s, duracion_s):
    """Retorna una copia del fragmento y su instante real tras redondear a muestra."""
    inicio = round(inicio_s * fs)
    largo = round(duracion_s * fs)
    if inicio_s < 0 or largo <= 0 or inicio + largo > len(x):
        raise ValueError("El fragmento debe estar contenido en la señal y tener largo positivo.")
    return x[inicio : inicio + largo].copy(), inicio / fs


def agregar_ruido_blanco(x, snr_db, semilla):
    """Suma ruido blanco reproducible escalado al SNR indicado en dB."""
    ruido = np.random.default_rng(semilla).standard_normal(x.size)
    escala = np.linalg.norm(x) / (np.linalg.norm(ruido) * 10 ** (snr_db / 20))
    return x + escala * ruido
