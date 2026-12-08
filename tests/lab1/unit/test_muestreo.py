import numpy as np
import pytest

from psi_lab.lab1.dft import espectro
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear


def test_muestrear_largo_y_valores():
    # Revisamos largo y paso para detectar un extremo extra en el eje
    fs = 100.0
    duracion = 1.5
    # El eje temporal expresa cada muestra en segundos.
    t, x = muestrear(lambda t: np.cos(2 * np.pi * 5.0 * t), fs=fs, duracion=duracion)
    assert t.size == x.size == 150
    # El margen numérico deja que el cálculo use otro orden de operaciones sin alterar el resultado esperado.
    assert t[0] == pytest.approx(0.0)
    assert t[1] - t[0] == pytest.approx(1.0 / fs)
    # El margen de comparación cubre el error numérico de la magnitud medida.
    assert x[0] == pytest.approx(1.0)

# 0.25 * 10 = 2.5 y 0.35 * 10 = 3.5 son empates: round los lleva al par (2 y 4)
@pytest.mark.parametrize(("duracion", "n"), [(0, 0), (0.14, 1), (0.25, 2), (0.35, 4)])
def test_muestreo_redondea_al_par_en_empates(duracion, n):
    # El eje temporal expresa cada muestra en segundos.
    t, x = muestrear(np.ones_like, fs=10, duracion=duracion)
    np.testing.assert_array_equal(t, np.arange(n) / 10)
    # El cálculo usa los mismos datos y convenciones que el resto de la grilla temporal y el alias que se observa.
    np.testing.assert_array_equal(x, np.ones(n))

# Cero, negativa, infinita, NaN, compleja y lista no son tasas validas
@pytest.mark.parametrize("fs", [0, -10, np.inf, np.nan, 10j, [10]])
def test_muestreo_y_alias_rechazan_fs_invalida(fs):
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError, match="fs"):
        muestrear(np.ones_like, fs, 1)
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError, match="fs"):
        frecuencia_alias(3, fs)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize("duracion", [-1, np.inf, np.nan, [1]])
def test_muestreo_rechaza_duracion_invalida(duracion):
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError, match="duracion"):
        muestrear(np.ones_like, 10, duracion)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize("resultado", [1.0, [1], [[1] * 10], [1j] * 10, [np.inf] * 10])
def test_muestreo_rechaza_resultados_invalidos(resultado):
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError, match="fun"):
        muestrear(lambda t: resultado, 10, 1)


# Esta prueba fija un caso de la frecuencia aparente después de muestrear que debe seguir funcionando tras cambiar la implementación.
def test_alias_plegado_vectorial_de_frecuencias_con_signo():
    np.testing.assert_array_equal(frecuencia_alias([-23, -7, 0, 5, 10], 10), [3, 3, 0, 5, 0])
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError, match="frecuencias"):
        frecuencia_alias([np.inf], 10)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize(
    ("f", "fs", "esperado"),
    [
        (3.0, 10.0, 3.0),   # Bajo Nyquist (fs/2 = 5 Hz): sin aliasing
        (7.0, 10.0, 3.0),   # Plegado sobre Nyquist: |7 - 10| = 3 Hz
        (13.0, 10.0, 3.0),  # Segundo periodo: |13 - 10| = 3 Hz
        (23.0, 10.0, 3.0),  # Tercer periodo: |23 - 2*10| = 3 Hz
        (5.0, 10.0, 5.0),   # Exactamente en la frecuencia de Nyquist
        (10.0, 10.0, 0.0),  # Multiplo entero de fs -> colapsa a DC (0 Hz)
    ],
# Esta prueba fija un caso de la grilla temporal y el alias que se observa que debe seguir funcionando tras cambiar la implementación.
)
def test_frecuencia_alias_casos_teoricos(f, fs, esperado):
    # El margen de comparación cubre el error numérico de la magnitud medida.
    assert frecuencia_alias(f, fs) == pytest.approx(esperado)


def test_dos_frecuencias_producen_mismas_muestras():
    # Comparamos dos cosenos para mostrar que la frecuencia original se pierde
    fs = 10.0
    duracion = 1.0
    # La onda de frecuencia conocida da una referencia para interpretar la respuesta que obtenemos.
    _, x1 = muestrear(lambda t: np.cos(2 * np.pi * 3.0 * t), fs=fs, duracion=duracion)
    _, x2 = muestrear(lambda t: np.cos(2 * np.pi * 7.0 * t), fs=fs, duracion=duracion)
    # La comparación tolera el redondeo de las operaciones de punto flotante.
    assert np.allclose(x1, x2)


def crear_coseno(f):
    return lambda t: np.cos(2 * np.pi * f * t)


def test_pico_espectro_cae_en_frecuencia_alias_aleatoria():
    # Probamos frecuencias sobre Nyquist para revisar el plegado con el espectro
    rng = np.random.default_rng(2026)
    duracion = 1.0

    # La tasa de muestreo fija la escala del eje temporal y de los bins.
    for _ in range(10):
        fs = float(rng.integers(80, 300))
        # La grilla de frecuencias traduce posiciones del espectro a Hz.
        f = float(rng.uniform(1.0, 3.5 * fs))

        _, x = muestrear(crear_coseno(f), fs=fs, duracion=duracion)
        freqs, amp = espectro(x, fs=fs)

        # La posición del extremo permite recuperar la frecuencia o el instante en su eje físico.
        f_pico = freqs[np.argmax(amp)]
        f_predicha = frecuencia_alias(f, fs)
        # Estos datos permiten comprobar la frecuencia aparente después de muestrear con entradas conocidas.
        df = fs / x.size
        # Damos un bin de margen porque la fuga puede mover el maximo observado
        assert abs(f_pico - f_predicha) <= df


# Esta prueba fija un caso de la frecuencia aparente después de muestrear que debe seguir funcionando tras cambiar la implementación.
def test_alias_coherente_aleatorio_cae_en_bin_exacto():
    rng = np.random.default_rng(17)
    # La tasa de muestreo fija la escala del eje temporal y de los bins.
    for _ in range(10):
        fs = int(rng.integers(80, 300))
        # La grilla de frecuencias traduce posiciones del espectro a Hz.
        alias = int(rng.integers(1, fs // 2))
        f = fs * rng.integers(1, 5) + rng.choice([-alias, alias])
        # Esta señal de entrada es la referencia para calcular o comprobar la salida.
        _, x = muestrear(crear_coseno(f), fs, 1)
        freqs, amp = espectro(x, fs)
        # Esta condición forma parte de la referencia que la prueba exige para la frecuencia aparente después de muestrear.
        assert frecuencia_alias(f, fs) == alias
        assert freqs[np.argmax(amp)] == pytest.approx(alias)
