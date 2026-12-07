"""Preprocesamiento, huellas acústicas y reconocimiento del caso de audio."""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import groupby, islice
from math import ceil, gcd

import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.signal import resample_poly

from psi_lab.lab1.dft import _obtener_ventana
from psi_lab.lab1.filtros import _entero_positivo, filtrar, fir_pasabajos
from psi_lab.lab1.muestreo import _validar_fs

FS_AUDIO = 11025
N_FFT_AUDIO = 2048
SALTO_AUDIO = 512


def _muestras_audio(x):
    """Convierte PCM entero y flotantes reales finitos a float64."""
    x = np.asarray(x)
    if x.dtype.kind in "iu":
        limites = np.iinfo(x.dtype)
        escala = (int(limites.max) - int(limites.min) + 1) / 2
        centro = escala if limites.min == 0 else 0
        return (x.astype(float) - centro) / escala
    if x.dtype.kind != "f":
        raise ValueError("El audio debe contener muestras reales PCM o de punto flotante.")
    x = x.astype(float, copy=False)
    if not np.all(np.isfinite(x)):
        raise ValueError("El audio debe contener muestras finitas.")
    return x


def convertir_mono(x):
    """Convierte (muestras, canales) por promedio o conserva una señal 1D."""
    x = _muestras_audio(x)
    if x.ndim == 1:
        return x
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("Se espera audio mono 1D o una matriz (muestras, canales) con canales.")
    return x.mean(axis=1)


def _filtro_antialias(fs_origen, fs_destino):
    corte = (4800 / FS_AUDIO) * fs_destino
    margen = fs_destino / 2 - corte
    # Cuatro intervalos espectrales en el margen y un centro en una muestra.
    n_coef = ceil(4 * fs_origen / margen) | 1
    return fir_pasabajos(corte, fs_origen, n_coef)


def remuestrear_audio(x, fs_origen, fs_destino=FS_AUDIO):
    """Remuestrea audio mono con tasas enteras en Hz y conserva el origen temporal."""
    fs_origen = _validar_fs(fs_origen)
    fs_destino = _validar_fs(fs_destino)
    if not fs_origen.is_integer() or not fs_destino.is_integer():
        raise ValueError("Las tasas de remuestreo deben ser enteras en Hz.")
    origen, destino = int(fs_origen), int(fs_destino)

    x = _muestras_audio(x)
    if x.ndim != 1:
        raise ValueError("remuestrear_audio requiere una señal mono 1D.")
    if x.size == 0 or origen == destino:
        return x

    if destino < origen:
        x = filtrar(x, _filtro_antialias(origen, destino))
    if origen % destino == 0:
        return x[:: origen // destino].copy()

    divisor = gcd(origen, destino)
    return resample_poly(x, destino // divisor, origen // divisor)


def preprocesar_audio(x, fs_origen, fs_destino=FS_AUDIO):
    """Convierte a mono y remuestrea las muestras a fs_destino Hz."""
    return remuestrear_audio(convertir_mono(x), fs_origen, fs_destino)


def stft(x, fs, n_fft=N_FFT_AUDIO, salto=SALTO_AUDIO, ventana="hann"):
    """Devuelve (t, f, Z) con centros en segundos, bins en Hz y Z[bin, trama].

    Z contiene la FFT unilateral compleja sin escala adicional. Una señal
    corta no vacía se rellena a la derecha. Se descarta una cola incompleta
    cuando ya hay tramas completas.
    """
    fs = _validar_fs(fs)
    n_fft = _entero_positivo(n_fft, "n_fft")
    salto = _entero_positivo(salto, "salto")
    x = _muestras_audio(x)
    if x.ndim != 1:
        raise ValueError("stft requiere una señal mono 1D.")
    w = _obtener_ventana(n_fft, ventana)
    if not w.any():
        raise ValueError("La ventana tiene ganancia nula para este largo.")

    f = np.fft.rfftfreq(n_fft, d=1 / fs)
    if x.size == 0:
        return np.empty(0), f, np.empty((f.size, 0), dtype=complex)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))

    tramas = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::salto]
    Z = np.fft.rfft(tramas * w, axis=1).T
    t = (np.arange(tramas.shape[0]) * salto + n_fft / 2) / fs
    return t, f, Z


def detectar_picos(Z, radio_t=2, radio_f=4, umbral_db=-35):
    """Devuelve picos ordenados como (trama, bin) a partir de Z[bin, trama]."""
    radio_t = _entero_positivo(radio_t, "radio_t")
    radio_f = _entero_positivo(radio_f, "radio_f")
    if not np.isfinite(umbral_db) or umbral_db > 0:
        raise ValueError("umbral_db debe ser finito y no positivo.")
    magnitud = np.abs(np.asarray(Z, dtype=complex))
    if magnitud.ndim != 2 or not np.all(np.isfinite(magnitud)):
        raise ValueError("Z debe ser una matriz tiempo–frecuencia finita.")
    if not magnitud.size or magnitud.min() == magnitud.max():
        return []

    umbral = magnitud.max() * 10 ** (umbral_db / 20)
    maximos = maximum_filter(magnitud, size=(2 * radio_f + 1, 2 * radio_t + 1))
    candidatos = (magnitud == maximos) & (magnitud > 0) & (magnitud >= umbral)
    zonas, _ = label(candidatos, structure=np.ones((3, 3)))
    # Los vecinos candidatos tienen la misma magnitud. De cada meseta se
    # toma la menor trama y, dentro de ella, el menor bin.
    tramas, bins = np.nonzero(candidatos.T)
    _, primero = np.unique(zonas[bins, tramas], return_index=True)
    picos = zip(tramas[primero].tolist(), bins[primero].tolist())

    def orden(pico):
        t, f = pico
        return t, -magnitud[f, t], f

    grupos = groupby(sorted(picos, key=orden), key=lambda pico: pico[0])
    return sorted(pico for _, grupo in grupos for pico in islice(grupo, 6))


def generar_huellas(picos, dt_min=1, dt_max=20, df_max=160, fan_out=8):
    """Devuelve ((f1, f2, dt), t_ancla) con todas las cantidades en bins o tramas."""
    dt_min = _entero_positivo(dt_min, "dt_min")
    dt_max = _entero_positivo(dt_max, "dt_max")
    df_max = _entero_positivo(df_max, "df_max")
    fan_out = _entero_positivo(fan_out, "fan_out")
    if dt_min > dt_max:
        raise ValueError("dt_min debe ser menor o igual que dt_max.")
    picos = sorted(set(picos))
    tiempos = [t for t, _ in picos]
    huellas = []
    for t1, f1 in picos:
        inicio = bisect_left(tiempos, t1 + dt_min)
        fin = bisect_right(tiempos, t1 + dt_max)
        objetivos = ((t2, f2) for t2, f2 in picos[inicio:fin] if abs(f2 - f1) <= df_max)
        huellas.extend(((f1, f2, t2 - t1), t1) for t2, f2 in islice(objetivos, fan_out))
    return huellas


def extraer_huella(x, fs):
    """Preprocesa y calcula la huella con los parámetros del reconocedor."""
    audio = preprocesar_audio(x, fs)
    if audio.size < N_FFT_AUDIO:
        return []
    _, _, Z = stft(audio, FS_AUDIO)
    return generar_huellas(detectar_picos(Z))


def construir_indice(catalogo):
    """Convierte {canción: (audio, fs)} en {hash: {(canción, trama_ancla)}}."""
    return indexar_canciones(catalogo.items())


def indexar_canciones(canciones):
    """Indexa pares (canción, (audio, fs)) que pueden llegar de uno en uno."""
    indice = {}
    for cancion, (audio, fs) in canciones:
        for clave, ancla in extraer_huella(audio, fs):
            indice.setdefault(clave, set()).add((cancion, ancla))
    return indice


def votar_desfases(huella, indice):
    """Cuenta tramas ancla distintas por (canción, desfase en tramas)."""
    coincidencias = {
        (cancion, t_cancion - t_fragmento, t_fragmento)
        for clave, t_fragmento in huella
        for cancion, t_cancion in indice.get(clave, ())
    }
    return dict(Counter((cancion, desfase) for cancion, desfase, _ in sorted(coincidencias)))


@dataclass(frozen=True)
class Reconocimiento:
    """Identidad y posición estimadas. votos es un conteo de tramas ancla."""

    cancion: str
    inicio_s: float
    desfase_tramas: int
    votos: int


def reconocer(x, fs, indice, razon_minima=2.0):
    """Reconoce una consulta o devuelve None si la evidencia no basta.

    La canción ganadora necesita al menos 3 tramas ancla alineadas y
    razon_minima veces los votos de la mejor canción alternativa.
    """
    return decidir(votar_desfases(extraer_huella(x, fs), indice), razon_minima)


def decidir(histograma, razon_minima=2.0):
    """Elige canción y desfase a partir de {(canción, desfase): votos}."""
    if not razon_minima >= 1:
        raise ValueError("razon_minima debe ser al menos 1.")
    # Una consulta extraída del catálogo empieza en un tiempo no negativo.
    validos = [(votos, cancion, dt) for (cancion, dt), votos in histograma.items() if dt >= 0]
    if not validos:
        return None
    # Gana el desfase con mas votos y, ante empate en la misma cancion, el menor
    votos, cancion, dt = min(validos, key=lambda c: (-c[0], c[2]))
    rival = max((v for v, otra, _ in validos if otra != cancion), default=0)
    # Las canciones ajenas tambien suman votos al azar, asi que exigimos sobresalir de ellas
    if votos < 3 or votos <= rival or votos < razon_minima * rival:
        return None
    return Reconocimiento(cancion, dt * SALTO_AUDIO / FS_AUDIO, dt, votos)

