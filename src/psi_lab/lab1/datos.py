"""Lectura de música local y generación reproducible de señales de prueba."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

FORMATOS_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def leer_audio(ruta):
    """Lee audio local y devuelve (muestras, frecuencia en Hz)."""
    ruta = Path(ruta)
    if ruta.suffix.lower() == ".wav":
        fs, audio = wavfile.read(ruta)
        return audio, fs

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Instala FFmpeg para leer audio comprimido o usa archivos WAV.")

    # Decodificamos a PCM temporal para conserbar la tasa y los canales originales
    with TemporaryDirectory() as carpeta:
        wav = Path(carpeta) / "audio.wav"
        proceso = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-i", str(ruta.resolve()),
             "-map", "0:a:0", "-c:a", "pcm_f32le", str(wav)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        if proceso.returncode:
            raise ValueError(f"No se pudo decodificar {ruta}: {proceso.stderr.strip()}")
        fs, audio = wavfile.read(wav)
    return audio, fs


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
