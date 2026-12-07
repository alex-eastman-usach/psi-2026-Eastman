import csv

import numpy as np
import pytest
from scipy.io import wavfile

from psi_lab.lab1.caso_audio import (
    FS_AUDIO,
    SALTO_AUDIO,
    construir_indice,
    reconocer,
)
from psi_lab.lab1.datos import agregar_ruido_blanco, extraer_fragmento, generar_catalogo_sintetico
from psi_lab.lab1.evaluacion_audio import CANCIONES_EXTERNAS, evaluar_catalogo_audio


@pytest.fixture(scope="module", params=[2026, 743])
def catalogo_e_indice(request):
    catalogo = generar_catalogo_sintetico(semilla=request.param)
    return catalogo, construir_indice(catalogo)


@pytest.mark.parametrize(
    ("cancion", "inicio", "duracion", "snr"),
    [
        ("sintetica_1", 0, 3, None),
        ("sintetica_3", 173 * SALTO_AUDIO / FS_AUDIO, 3, None),
        ("sintetica_1", 2.529, 3.5, None),
        ("sintetica_3", 2.763, 3.5, None),
        ("sintetica_2", 5.700, 3.2, 15),
        ("sintetica_4", 6.866, 3.2, 15),
    ],
)
def test_reconoce_fragmento_y_estima_desfase(catalogo_e_indice, cancion, inicio, duracion, snr):
    catalogo, indice = catalogo_e_indice
    x, fs = catalogo[cancion]
    consulta, inicio_real = extraer_fragmento(x, fs, inicio, duracion)
    if snr is not None:
        consulta = agregar_ruido_blanco(consulta, snr, semilla=53)
    # La identidad y la posición verdaderas solo intervienen en la evaluación.
    resultado = reconocer(consulta, fs, indice)

    assert resultado is not None
    assert resultado.cancion == cancion
    salto_s = SALTO_AUDIO / FS_AUDIO
    # Los máximos se cuantizan en dos grillas de tramas antes de restar sus tiempos.
    assert resultado.inicio_s == pytest.approx(inicio_real, abs=salto_s)
    if inicio_real / salto_s == pytest.approx(round(inicio_real / salto_s)):
        assert resultado.desfase_tramas == round(inicio_real / salto_s)
    assert reconocer(consulta, fs, indice) == resultado


def test_rechaza_consultas_sin_coincidencias_y_demasiado_cortas(catalogo_e_indice):
    catalogo, indice = catalogo_e_indice
    x, fs = catalogo["sintetica_2"]
    assert reconocer([], fs, indice) is None
    assert reconocer(x[: fs // 20], fs, indice) is None
    assert reconocer(np.zeros(fs), fs, indice) is None
    t = np.arange(3 * fs) / fs
    assert reconocer(np.cos(2 * np.pi * 4219 * t), fs, indice) is None


def test_reconocer_se_abstiene_si_dos_identidades_tienen_evidencia_igual():
    audio = generar_catalogo_sintetico(cantidad=1)["sintetica_1"]
    indice = construir_indice({"copia_a": audio, "copia_b": audio})
    x, fs = audio
    assert reconocer(x[: 3 * fs], fs, indice) is None


def test_catalogo_e_indice_son_reproducibles():
    a = generar_catalogo_sintetico(semilla=17, cantidad=2)
    b = generar_catalogo_sintetico(semilla=17, cantidad=2)
    assert a.keys() == b.keys()
    for cancion in a:
        x, fs = a[cancion]
        y, otra_fs = b[cancion]
        assert fs == otra_fs
        np.testing.assert_array_equal(x, y)
    assert construir_indice(a) == construir_indice(b)


def test_no_reconoce_canciones_que_no_estan_en_el_indice():
    catalogo = generar_catalogo_sintetico(semilla=2026)
    indice = construir_indice({c: catalogo[c] for c in ("sintetica_1", "sintetica_2")})
    for cancion in ("sintetica_3", "sintetica_4"):
        x, fs = catalogo[cancion]
        consulta, _ = extraer_fragmento(x, fs, 2.0, 3.5)
        assert reconocer(consulta, fs, indice) is None
        

def _leer_tabla(ruta):
    with ruta.open(encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def test_flujo_b6(tmp_path):
    # Guardamos canciones sinteticas como WAV para recorrer el mismo camino que la musica real
    musica = tmp_path / "musica"
    musica.mkdir()
    canciones = generar_catalogo_sintetico(semilla=7, cantidad=30 + CANCIONES_EXTERNAS)
    for cancion, (audio, fs) in canciones.items():
        wavfile.write(musica / f"{cancion}.wav", fs, audio.astype(np.float32))

    salida = tmp_path / "salida"
    evaluar_catalogo_audio(musica, salida, cantidad=30, consultas_por_cancion=1)

    tabla = _leer_tabla(salida / "tabla_audio_b6.csv")
    assert len(tabla) == 9
    for fila in tabla:
        partes = ("aciertos", "canciones_incorrectas", "abstenciones")
        assert sum(int(fila[p]) for p in partes) == int(fila["consultas"]) == 30
        if fila["snr_db"] == "10" and fila["duracion_s"] in ("5", "10"):
            assert float(fila["exactitud"]) == float(fila["inicio_correcto"]) == 1
    sensibilidad = _leer_tabla(salida / "tabla_audio_b6_sensibilidad.csv")
    elegida = [f for f in sensibilidad if f["razon_minima"] == "2.0"]
    assert len(elegida) == 3
    assert all(int(fila["falsos_positivos"]) == 0 for fila in elegida)
    for figura in ("fig15_audio_b6.png", "fig16_audio_espectro_musica.png", "fig17_audio_constelacion_real.png"):
        assert (salida / figura).stat().st_size > 0

