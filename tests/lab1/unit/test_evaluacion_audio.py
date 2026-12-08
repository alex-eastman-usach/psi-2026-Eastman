from itertools import product

import numpy as np

# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.evaluacion_audio import (
    DURACIONES,
    NIVELES_SNR,
    resumir_evaluacion,
    resumir_sensibilidad,
    seleccionar_catalogo,
    seleccionar_externas,
)


# Esta prueba fija un caso del cálculo de métricas y la separación del catálogo que debe seguir funcionando tras cambiar la implementación.
def test_b6_cuenta_fallos_y_reserva_error_temporal_para_aciertos():
    detalles = [
        # Estos valores completan los escenarios de prueba del cálculo de métricas y la separación del catálogo.
        {
            "duracion_s": 2, "snr_db": -5, "acierto": acierto,
            # Estos valores completan los escenarios de prueba del cálculo de métricas y la separación del catálogo.
            "error_abs_inicio_s": error, "cancion_estimada": estimada,
        }
        # Cada vuelta procesa una entrada o condición del cálculo de métricas y la separación del catálogo con los mismos criterios.
        for acierto, error, estimada in [(1, 0.25, "a"), (0, None, "b"), (0, None, None)]
    ]
    # Los nombres de columna identifican cada métrica al exportarla o graficarla.
    nombres, filas = resumir_evaluacion(detalles)
    assert [fila[:2] for fila in filas] == list(product(DURACIONES, NIVELES_SNR))
    # Esta condición forma parte de la referencia que la prueba exige para el cálculo de métricas y la separación del catálogo.
    fila = dict(zip(nombres, filas[2]))
    assert fila["exactitud"] == 1 / 3
    # Esta condición forma parte de la referencia que la prueba exige para el cálculo de métricas y la separación del catálogo.
    assert fila["error_abs_medio_inicio_s"] == 0.25
    assert fila["canciones_incorrectas"] == fila["abstenciones"] == 1
    # Esta condición forma parte de la referencia que la prueba exige para el cálculo de métricas y la separación del catálogo.
    assert fila["inicio_correcto"] == 0
    assert filas[0][-1] is None


# Esta prueba fija un caso del cálculo de métricas y la separación del catálogo que debe seguir funcionando tras cambiar la implementación.
def test_seleccion_catalogo_estable_y_con_identidades_relativas(tmp_path):
    for carpeta in ("uno", "dos"):
        # El archivo de salida se prepara en su carpeta para que se pueda volver a usar al ejecutar el laboratorio.
        (tmp_path / carpeta).mkdir()
        for numero in range(16):
            # Estos datos permiten comprobar el cálculo de métricas y la separación del catálogo con entradas conocidas.
            (tmp_path / carpeta / f"{numero}.WAV").touch()
    (tmp_path / "ignorar.txt").touch()
    # El generador con semilla fija evita que esta comprobación dependa del azar de la sesión.
    primera = seleccionar_catalogo(tmp_path, 30, np.random.default_rng(12))
    segunda = seleccionar_catalogo(tmp_path, 30, np.random.default_rng(12))
    # Esta condición forma parte de la referencia que la prueba exige para el cálculo de métricas y la separación del catálogo.
    assert primera == segunda
    assert len(primera) == 30
    # Esta condición forma parte de la referencia que la prueba exige para el cálculo de métricas y la separación del catálogo.
    assert all("/" in identificador for identificador in primera)


# Identificar cualquier canción ante una consulta externa aumenta la tasa de falsos positivos.
def test_sensibilidad_cuenta_falsos_positivos_de_canciones_externas():
    base = {"razon_minima": 2.0, "duracion_s": 5, "snr_db": 0}
    # Estos datos permiten comprobar el cálculo de métricas y la separación del catálogo con entradas conocidas.
    detalles = [
        {**base, "en_catalogo": 1, "acierto": 1, "cancion_estimada": "a"},
        {**base, "en_catalogo": 0, "acierto": 0, "cancion_estimada": "a"},
        {**base, "en_catalogo": 0, "acierto": 1, "cancion_estimada": None},
    # Los nombres de columna identifican cada métrica al exportarla o graficarla.
    ]
    nombres, filas = resumir_sensibilidad(detalles)
    # Esta condición forma parte de la referencia que la prueba exige para el cálculo de métricas y la separación del catálogo.
    fila = next(dict(zip(nombres, f)) for f in filas if f[:2] == (2.0, 5))
    assert fila["exactitud"] == 1
    # Esta condición forma parte de la referencia que la prueba exige para el cálculo de métricas y la separación del catálogo.
    assert fila["consultas_externas"] == 2
    assert fila["tasa_falsos_positivos"] == 0.5


# Esta prueba fija un caso del cálculo de métricas y la separación del catálogo que debe seguir funcionando tras cambiar la implementación.
def test_externas_no_repiten_canciones_del_catalogo(tmp_path):
    for numero in range(35):
        # El catálogo separa las canciones conocidas de las consultas externas.
        (tmp_path / f"{numero:02}.wav").touch()
    catalogo = seleccionar_catalogo(tmp_path, 30, np.random.default_rng(5))
    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    externas = seleccionar_externas(tmp_path, catalogo)
    assert len(externas) == 5
    # Comprobamos la ausencia esperada para distinguirla de un resultado positivo.
    assert not set(externas) & set(catalogo)
