"""Evaluación B6 del reconocedor con música local y ruido blanco."""

from itertools import product
from pathlib import Path

import numpy as np

from psi_lab.lab1._resultados import guardar_csv
from psi_lab.lab1.caso_audio import convertir_mono, indexar_canciones, reconocer
from psi_lab.lab1.datos import FORMATOS_AUDIO, agregar_ruido_blanco, leer_audio

DURACIONES = (2, 5, 10)
NIVELES_SNR = (10, 0, -5)


def seleccionar_catalogo(directorio, cantidad, rng):
    """Selecciona identificadores relativos y archivos para el índice de B6."""
    directorio = Path(directorio)
    if not directorio.is_dir():
        raise ValueError(f"No existe el directorio de música: {directorio}")
    if not 30 <= cantidad <= 100:
        raise ValueError("El catálogo de B6 debe tener entre 30 y 100 canciones.")

    rutas = sorted(
        ruta.relative_to(directorio).as_posix()
        for ruta in directorio.rglob("*")
        if ruta.is_file() and ruta.suffix.lower() in FORMATOS_AUDIO
    )
    if len(rutas) < cantidad:
        raise ValueError(f"Se necesitan {cantidad} canciones y solo se encontraron {len(rutas)}.")
    # Ordenamos antes de sortear para que la semila funcione igual en otra maquina
    seleccion = sorted(rng.choice(rutas, size=cantidad, replace=False).tolist())
    return {identificador: directorio / identificador for identificador in seleccion}


def _leer_cancion(identificador, ruta):
    audio, fs = leer_audio(ruta)
    audio = convertir_mono(audio)
    if fs <= 0 or audio.size < max(DURACIONES) * fs:
        raise ValueError(f"{identificador} debe tener al menos {max(DURACIONES)} segundos.")
    if not np.any(audio):
        raise ValueError(f"{identificador} no contiene audio con energia.")
    return audio, fs


def _fragmento_aleatorio(audio, fs, duracion, rng):
    largo = duracion * fs
    # Reintentamos en los silensios porque el SNR necesita energia en el fragmento
    for _ in range(64):
        inicio = int(rng.integers(audio.size - largo + 1))
        fragmento = audio[inicio : inicio + largo]
        if np.any(fragmento):
            return fragmento, inicio / fs
    raise ValueError("No se encontro un fragmento con energia para medir el SNR.")


def _evaluar_consultas(catalogo, indice, consultas_por_cancion, rng):
    detalles = []
    for cancion, ruta in catalogo.items():
        audio, fs = _leer_cancion(cancion, ruta)
        for duracion, numero in product(DURACIONES, range(1, consultas_por_cancion + 1)):
            fragmento, inicio = _fragmento_aleatorio(audio, fs, duracion, rng)
            # Reusamos el mismo ruido a distinta escala para comparar el efeto del SNR
            semilla_ruido = int(rng.integers(2**32))
            for snr in NIVELES_SNR:
                consulta = agregar_ruido_blanco(fragmento, snr, semilla_ruido)
                prediccion = reconocer(consulta, fs, indice)
                estimada = prediccion.cancion if prediccion else None
                inicio_estimado = prediccion.inicio_s if prediccion else None
                acierto = estimada == cancion
                detalles.append({
                    "cancion_real": cancion,
                    "consulta": numero,
                    "duracion_s": duracion,
                    "snr_db": snr,
                    "inicio_real_s": inicio,
                    "cancion_estimada": estimada,
                    "inicio_estimado_s": inicio_estimado,
                    "votos": prediccion.votos if prediccion else None,
                    "acierto": int(acierto),
                    "error_abs_inicio_s": abs(inicio_estimado - inicio) if acierto else None,
                })
    return detalles


def resumir_evaluacion(detalles):
    """Resume exactitud sobre todas las consultas y error temporal sobre los aciertos."""
    nombres = (
        "duracion_s", "snr_db", "consultas", "aciertos", "canciones_incorrectas",
        "abstenciones", "exactitud", "error_abs_medio_inicio_s",
        "error_abs_mediano_inicio_s", "error_abs_maximo_inicio_s",
    )
    filas = []
    for duracion, snr in product(DURACIONES, NIVELES_SNR):
        grupo = [r for r in detalles if (r["duracion_s"], r["snr_db"]) == (duracion, snr)]
        errores = [r["error_abs_inicio_s"] for r in grupo if r["acierto"]]
        abstenciones = sum(r["cancion_estimada"] is None for r in grupo)
        incorrectas = len(grupo) - len(errores) - abstenciones
        # Medimos el desfaze solo cuando acertamos porque otra cancion tiene otro origen
        filas.append((
            duracion, snr, len(grupo), len(errores), incorrectas, abstenciones,
            len(errores) / len(grupo) if grupo else None,
            float(np.mean(errores)) if errores else None,
            float(np.median(errores)) if errores else None,
            max(errores, default=None),
        ))
    return nombres, filas


def evaluar_catalogo_audio(directorio, salida, *, cantidad=30, consultas_por_cancion=3, semilla=2026):
    """Indexa música y escribe los CSV de catálogo, consultas y métricas de B6."""
    if consultas_por_cancion < 1 or semilla < 0:
        raise ValueError("Se necesita al menos una consulta por canción y una semilla no negativa.")
    rng = np.random.default_rng(semilla)
    catalogo = seleccionar_catalogo(directorio, cantidad, rng)
    print(f"\n--- Caso B6: indexando {len(catalogo)} canciones ---")
    # Leemos una cancion a la vez para evitar cargar todo el audio junto en memroia
    indice = indexar_canciones(
        (cancion, _leer_cancion(cancion, ruta)) for cancion, ruta in catalogo.items()
    )
    detalles = _evaluar_consultas(catalogo, indice, consultas_por_cancion, rng)
    nombres, filas = resumir_evaluacion(detalles)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    guardar_csv(
        salida / "catalogo_audio_b6.csv", ("cancion", "semilla", "consultas_por_cancion"),
        ((cancion, semilla, consultas_por_cancion) for cancion in catalogo),
    )
    guardar_csv(
        salida / "consultas_audio_b6.csv", tuple(detalles[0]),
        (r.values() for r in detalles),
    )
    guardar_csv(salida / "tabla_audio_b6.csv", nombres, filas)
    print(f"B6: {len(detalles)} consultas en {len(filas)} condiciones.")
