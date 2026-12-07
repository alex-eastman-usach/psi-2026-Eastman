from itertools import product

import numpy as np

from psi_lab.lab1.evaluacion_audio import (
    DURACIONES,
    NIVELES_SNR,
    resumir_evaluacion,
    resumir_sensibilidad,
    seleccionar_catalogo,
    seleccionar_externas,
)


def test_b6_cuenta_fallos_y_reserva_error_temporal_para_aciertos():
    detalles = [
        {
            "duracion_s": 2, "snr_db": -5, "acierto": acierto,
            "error_abs_inicio_s": error, "cancion_estimada": estimada,
        }
        for acierto, error, estimada in [(1, 0.25, "a"), (0, None, "b"), (0, None, None)]
    ]
    nombres, filas = resumir_evaluacion(detalles)
    assert [fila[:2] for fila in filas] == list(product(DURACIONES, NIVELES_SNR))
    fila = dict(zip(nombres, filas[2]))
    assert fila["exactitud"] == 1 / 3
    assert fila["error_abs_medio_inicio_s"] == 0.25
    assert fila["canciones_incorrectas"] == fila["abstenciones"] == 1
    assert fila["inicio_correcto"] == 0
    assert filas[0][-1] is None


def test_seleccion_catalogo_estable_y_con_identidades_relativas(tmp_path):
    for carpeta in ("uno", "dos"):
        (tmp_path / carpeta).mkdir()
        for numero in range(16):
            (tmp_path / carpeta / f"{numero}.WAV").touch()
    (tmp_path / "ignorar.txt").touch()
    primera = seleccionar_catalogo(tmp_path, 30, np.random.default_rng(12))
    segunda = seleccionar_catalogo(tmp_path, 30, np.random.default_rng(12))
    assert primera == segunda
    assert len(primera) == 30
    assert all("/" in identificador for identificador in primera)


def test_sensibilidad_cuenta_falsos_positivos_de_canciones_externas():
    base = {"razon_minima": 2.0, "duracion_s": 5, "snr_db": 0}
    detalles = [
        {**base, "en_catalogo": 1, "acierto": 1, "cancion_estimada": "a"},
        {**base, "en_catalogo": 0, "acierto": 0, "cancion_estimada": "a"},
        {**base, "en_catalogo": 0, "acierto": 1, "cancion_estimada": None},
    ]
    nombres, filas = resumir_sensibilidad(detalles)
    fila = next(dict(zip(nombres, f)) for f in filas if f[:2] == (2.0, 5))
    assert fila["exactitud"] == 1
    assert fila["consultas_externas"] == 2
    assert fila["tasa_falsos_positivos"] == 0.5


def test_externas_no_repiten_canciones_del_catalogo(tmp_path):
    for numero in range(35):
        (tmp_path / f"{numero:02}.wav").touch()
    catalogo = seleccionar_catalogo(tmp_path, 30, np.random.default_rng(5))
    externas = seleccionar_externas(tmp_path, catalogo)
    assert len(externas) == 5
    assert not set(externas) & set(catalogo)
