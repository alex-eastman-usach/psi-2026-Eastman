import numpy as np
import pytest

from psi_lab.lab1.caso_audio import (
    convertir_mono,
    decidir,
    detectar_picos,
    generar_huellas,
    preprocesar_audio,
    remuestrear_audio,
    stft,
    votar_desfases,
)
from psi_lab.lab1.muestreo import frecuencia_alias


def test_convertir_estereo_promedia_canales_por_muestra():
    np.testing.assert_allclose(convertir_mono([[1.0, 0.0], [-0.5, 0.5]]), [0.5, 0.0])


def test_mono_y_tasa_objetivo_conservan_las_muestras():
    x = np.array([-0.75, 0.125, 0.5])
    np.testing.assert_array_equal(convertir_mono(x), x)
    np.testing.assert_array_equal(preprocesar_audio(x, 11025, 11025), x)


@pytest.mark.parametrize(
    ("x", "esperado"),
    [
        (np.array([-32768, 0, 16384], dtype=np.int16), [-1, 0, 0.5]),
        # En uint8 el silencio es 128
        (np.array([0, 128, 192], dtype=np.uint8), [-1, 0, 0.5]),
    ],
)
def test_convertir_pcm_a_flotante(x, esperado):
    np.testing.assert_array_equal(convertir_mono(x), esperado)


@pytest.mark.parametrize("x", [0.5, np.empty((3, 0)), [[[0.0]]], [np.inf], [1j]])
def test_convertir_mono_rechaza_entradas_invalidas(x):
    with pytest.raises(ValueError):
        convertir_mono(x)


@pytest.mark.parametrize("origen", [22050, 44100, 48000])
def test_remuestreo_longitud_duracion_y_tonos(origen):
    destino = 11025
    t = np.arange(2 * origen + 1) / origen
    x = np.cos(2 * np.pi * 1000 * t) + np.cos(2 * np.pi * 7000 * t)

    y = remuestrear_audio(x, origen)
    assert y.size == (x.size * destino + origen - 1) // origen
    assert 0 <= y.size / destino - x.size / origen < 1 / destino

    # Un segundo interior mantiene los tonos en bins enteros y excluye los bordes.
    y = y[destino // 2 : destino // 2 + destino]
    X = np.fft.rfft(y) * (2 / y.size)
    alias = int(frecuencia_alias(7000, destino))
    # Una tolerancia de 1 % admite rizado y el filtro auxiliar del caso racional.
    assert abs(X[1000]) == pytest.approx(1, rel=0.01)
    assert abs(X[alias]) < 10 ** (-50 / 20)
    fase_esperada = np.exp(2j * np.pi * 1000 * (destino // 2) / destino)
    assert np.angle(X[1000] / fase_esperada) == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("origen", [22050, 44100, 48000])
def test_remuestreo_mantiene_el_centro_de_un_impulso(origen):
    x = np.zeros(origen)
    x[origen // 4] = 1
    y = remuestrear_audio(x, origen)
    assert abs(np.argmax(y) - 11025 / 4) <= 1


@pytest.mark.parametrize("fs", [0, np.inf, 44100.5])
def test_remuestreo_rechaza_tasas_invalidas(fs):
    with pytest.raises(ValueError):
        remuestrear_audio([1.0], fs)


def test_remuestreo_vacio_y_matriz_invalida():
    assert remuestrear_audio([], 48000).size == 0
    with pytest.raises(ValueError, match="mono"):
        remuestrear_audio([[1.0, 0.0]], 44100)


def test_stft_ejes_y_pico_de_tono_coherente():
    fs, n, salto = 11025, 2048, 512
    bin_tono = 120
    x = np.cos(2 * np.pi * bin_tono * np.arange(4195) / n)
    t, f, Z = stft(x, fs)
    assert Z.shape == (n // 2 + 1, 5)
    assert np.iscomplexobj(Z)
    assert t[0] == pytest.approx(n / (2 * fs))
    np.testing.assert_allclose(np.diff(t), salto / fs)
    np.testing.assert_allclose(np.diff(f), fs / n)
    np.testing.assert_array_equal(np.argmax(abs(Z), axis=0), bin_tono)


def test_stft_localiza_cambio_temporal_de_frecuencia():
    fs, n, salto = 8192, 512, 128
    muestras = np.arange(fs)
    cambio = fs // 2
    x = np.cos(2 * np.pi * np.where(muestras < cambio, 320, 960) * muestras / fs)
    t, f, Z = stft(x, fs, n, salto)
    pico = f[np.argmax(abs(Z), axis=0)]
    np.testing.assert_array_equal(pico[t < 0.5 - n / (2 * fs)], 320)
    np.testing.assert_array_equal(pico[t > 0.5 + n / (2 * fs)], 960)
    assert abs(t[np.flatnonzero(pico == 960)[0]] - 0.5) <= salto / fs


def test_stft_rellena_senal_corta_y_devuelve_ejes_para_vacio():
    t, f, Z = stft([1.0, 2.0], 8, n_fft=4, salto=2, ventana="rect")
    np.testing.assert_array_equal(t, [0.25])
    np.testing.assert_array_equal(f, [0, 2, 4])
    np.testing.assert_array_equal(Z[:, 0], [3, 1 - 2j, -1])
    t, f, Z = stft([], 8, n_fft=4)
    assert t.size == 0 and Z.shape == (f.size, 0)


@pytest.mark.parametrize(
    "opciones",
    [{"n_fft": 0}, {"salto": -1}, {"n_fft": 2}, {"salto": 1.5}, {"ventana": "otra"}],
)
def test_stft_rechaza_configuracion_invalida(opciones):
    with pytest.raises(ValueError):
        stft([1.0], 11025, **opciones)


def test_stft_rechaza_matriz_y_tasa_invalida():
    with pytest.raises(ValueError, match="mono"):
        stft([[1.0]], 11025)
    with pytest.raises(ValueError, match="fs"):
        stft([1.0], 0)


def test_picos_aplican_vecindad_umbral_y_desempatan_meseta():
    Z = np.zeros((16, 10), dtype=complex)
    Z[2:4, 1:3] = 10j
    Z[1, 1] = 8
    Z[9, 2] = 6
    Z[12, 8] = 0.1
    assert detectar_picos(Z, radio_t=1, radio_f=2, umbral_db=-30) == [(1, 2), (2, 9)]


def test_picos_limita_densidad_y_omite_regiones_uniformes():
    Z = np.zeros((30, 3))
    Z[::3, 1] = np.arange(1, 11)
    assert detectar_picos(Z, radio_f=1) == [(1, f) for f in range(12, 30, 3)]
    assert detectar_picos(np.ones((8, 8))) == []
    assert detectar_picos(np.empty((8, 0))) == []


def test_picos_sobre_stft_de_tonos_conocidos():
    fs, n, salto = 8192, 512, 128
    muestra = np.arange(2 * fs)
    primero = np.exp(-(((muestra / fs - 0.5) / 0.08) ** 2)) * np.cos(2 * np.pi * 320 * muestra / fs)
    segundo = np.exp(-(((muestra / fs - 1.5) / 0.08) ** 2)) * np.cos(2 * np.pi * 960 * muestra / fs)
    t, f, Z = stft(primero + segundo, fs, n, salto)
    picos = detectar_picos(Z, umbral_db=-20)
    for esperado_t, esperado_f in [(0.5, 320), (1.5, 960)]:
        assert any(abs(t[i] - esperado_t) <= salto / fs and f[k] == esperado_f for i, k in picos)


@pytest.mark.parametrize("Z", [[1, 2], [[np.nan]]])
def test_picos_rechaza_espectrograma_invalido(Z):
    with pytest.raises(ValueError, match="matriz"):
        detectar_picos(Z)


def test_huellas_zona_objetivo_y_fan_out():
    picos = [(8, 12), (5, 12), (4, 12), (1, 12), (5, 21), (9, 10), (2, 10), (2, 10)]
    huellas = generar_huellas(picos, dt_min=2, dt_max=6, df_max=2, fan_out=2)
    assert [clave for clave, t in huellas if t == 2] == [(10, 12, 2), (10, 12, 3)]
    huellas = generar_huellas(picos, dt_min=2, dt_max=6, df_max=2, fan_out=8)
    assert [clave for clave, t in huellas if t == 2] == [(10, 12, 2), (10, 12, 3), (10, 12, 6)]


def test_huellas_invariantes_ante_desplazamiento_en_tramas():
    picos = [(2, 4), (5, 6), (8, 11), (20, 17)]
    huellas = generar_huellas(picos)
    desplazadas = generar_huellas([(t + 9, f) for t, f in picos])
    assert desplazadas == [(clave, t + 9) for clave, t in huellas]


def test_huellas_rechaza_zona_invertida():
    with pytest.raises(ValueError, match="dt_min"):
        generar_huellas([], dt_min=3, dt_max=2)


def test_votos_deduplican_hashes_y_cuentan_tramas_ancla_distintas():
    a, b = (10, 12, 3), (10, 16, 6)
    huella = [(a, 2), (a, 2), (b, 2), (a, 8), ((50, 60, 1), 7)]
    indice = {a: {("tema", 12), ("tema", 18)}, b: {("tema", 12), ("otro", 15)}}
    assert votar_desfases(huella, indice) == {
        ("tema", 4): 1,
        ("tema", 10): 2,
        ("tema", 16): 1,
        ("otro", 13): 1,
    }


def test_decidir_exige_superar_a_la_cancion_rival():
    histograma = {("a", 5): 4, ("b", 7): 3}
    assert decidir(histograma) is None
    resultado = decidir(histograma, razon_minima=1.0)
    assert (resultado.cancion, resultado.desfase_tramas, resultado.votos) == ("a", 5, 4)
    assert decidir({("a", 5): 6, ("b", 7): 3}).cancion == "a"


def test_decidir_ignora_desfases_negativos_y_desempata_por_el_menor():
    # El desfase -1 tiene mas votos pero se ignora; entre 10 y 12 gana el menor
    histograma = {("a", 12): 3, ("a", 10): 3, ("a", -1): 9, ("b", 4): 1}
    resultado = decidir(histograma)
    assert (resultado.cancion, resultado.desfase_tramas, resultado.votos) == ("a", 10, 3)
    assert decidir({("a", 3): 2}) is None


def test_decidir_rechaza_razon_menor_que_uno():
    with pytest.raises(ValueError):
        decidir({}, razon_minima=0.9)
