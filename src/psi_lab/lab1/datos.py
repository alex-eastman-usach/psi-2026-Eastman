"""Descarga y lectura de música y generación reproducible de señales de prueba."""

import hashlib
import io
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

FORMATOS_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
URL_FMA_SMALL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"

def leer_audio(ruta):
    """Lee audio local y devuelve (muestras, frecuencia en Hz)."""
    ruta = Path(ruta)
    if ruta.suffix.lower() == ".wav":
        fs, audio = wavfile.read(ruta)
        return audio, fs

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Instala FFmpeg para leer audio comprimido o usa archivos WAV.")

    # Decodificamos a PCM temporal para conservar la tasa y los canales originales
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


class _ArchivoRemoto(io.RawIOBase):
    """Archivo de solo lectura que pide por HTTP Range los bytes que se leen."""

    def __init__(self, url):
        self.url = url
        self.posicion = 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as respuesta:
            if respuesta.headers.get("Accept-Ranges") != "bytes":
                raise RuntimeError(f"El servidor no admite descargas parciales: {url}")
            self.largo = int(respuesta.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.posicion

    def seek(self, desplazamiento, desde=io.SEEK_SET):
        origen = {io.SEEK_SET: 0, io.SEEK_CUR: self.posicion, io.SEEK_END: self.largo}[desde]
        self.posicion = origen + desplazamiento
        return self.posicion

    def readinto(self, destino):
        if self.posicion >= self.largo:
            return 0
        fin = min(self.posicion + len(destino), self.largo) - 1
        pedido = urllib.request.Request(self.url, headers={"Range": f"bytes={self.posicion}-{fin}"})
        with urllib.request.urlopen(pedido) as respuesta:
            datos = respuesta.read()
        destino[: len(datos)] = datos
        self.posicion += len(datos)
        return len(datos)


def extraer_pistas(archivo_zip, destino, cantidad, semilla=2026, duracion_minima=10):
    """Extrae del zip `cantidad` pistas válidas elegidas con la semilla y devuelve sus rutas."""
    destino = Path(destino)
    nombres = sorted(
        nombre for nombre in archivo_zip.namelist()
        if PurePosixPath(nombre).suffix.lower() in FORMATOS_AUDIO
    )
    sumas = _leer_checksums(archivo_zip)
    # Barajamos con semilla para que todos descarguen las mismas canciones
    orden = np.random.default_rng(semilla).permutation(len(nombres))
    rutas = []
    for i in orden:
        if len(rutas) == cantidad:
            break
        nombre = nombres[i]
        relativa = PurePosixPath(*PurePosixPath(nombre).parts[1:])
        ruta = destino / relativa
        if not ruta.exists():
            contenido = archivo_zip.read(nombre)
            esperada = sumas.get(relativa.as_posix())
            if esperada is not None and esperada != hashlib.sha1(contenido).hexdigest():
                raise ValueError(f"La suma SHA-1 de {nombre} no coincide con checksums.")
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_bytes(contenido)
        if _duracion_valida(ruta, duracion_minima):
            rutas.append(ruta)
        else:
            # Algunas pistas de FMA vienen truncadas, asi que las descartamos
            ruta.unlink()
    if len(rutas) < cantidad:
        raise ValueError(f"Solo se obtuvieron {len(rutas)} pistas válidas de {cantidad}.")
    return rutas


def _leer_checksums(archivo_zip):
    nombre = next((n for n in archivo_zip.namelist() if PurePosixPath(n).name == "checksums"), None)
    if nombre is None:
        return {}
    lineas = archivo_zip.read(nombre).decode("utf-8").splitlines()
    return {ruta: suma for suma, ruta in (linea.split(maxsplit=1) for linea in lineas if linea)}


def _duracion_valida(ruta, duracion_minima):
    try:
        audio, fs = leer_audio(ruta)
    except ValueError:
        return False
    return len(audio) >= duracion_minima * fs


def descargar_fma(destino, cantidad=40, semilla=2026, url=URL_FMA_SMALL):
    """Descarga `cantidad` pistas de fma_small sin bajar el zip completo de 7,7 GB."""
    destino = Path(destino)
    existentes = sorted(r for r in destino.rglob("*") if r.suffix.lower() in FORMATOS_AUDIO)
    if len(existentes) >= cantidad:
        print(f"Se reutilizan {len(existentes)} pistas de {destino}.")
        return existentes
    print(f"Descargando {cantidad} pistas de FMA en {destino} ...")
    # El buffer agrupa las lecturas chicas de zipfile en pedidos de 1 MiB
    remoto = io.BufferedReader(_ArchivoRemoto(url), buffer_size=2**20)
    with remoto, zipfile.ZipFile(remoto) as archivo_zip:
        return extraer_pistas(archivo_zip, destino, cantidad, semilla)
