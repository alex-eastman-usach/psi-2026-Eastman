import numpy as np
import pytest

from psi_lab.lab1.dft import espectro
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear


def test_muestrear_largo_y_valores():
    # Extiende la prueba de cantidad de muestras N = round(fs * duracion) de la
    # actividad 1, verificando ademas el instante inicial y el paso Ts = 1/fs.
    fs = 100.0
    duracion = 1.5
    t, x = muestrear(lambda t: np.cos(2 * np.pi * 5.0 * t), fs=fs, duracion=duracion)
    assert t.size == x.size == 150
    assert t[0] == pytest.approx(0.0)
    assert t[1] - t[0] == pytest.approx(1.0 / fs)
    assert x[0] == pytest.approx(1.0)


@pytest.mark.parametrize(("duracion", "n"), [(0, 0), (0.14, 1), (0.25, 2), (0.35, 4)])
def test_muestreo_redondea_al_par_en_empates(duracion, n):
    t, x = muestrear(np.ones_like, fs=10, duracion=duracion)
    np.testing.assert_array_equal(t, np.arange(n) / 10)
    np.testing.assert_array_equal(x, np.ones(n))


@pytest.mark.parametrize("fs", [0, -10, np.inf, np.nan, 10j, [10]])
def test_muestreo_y_alias_rechazan_fs_invalida(fs):
    with pytest.raises(ValueError, match="fs"):
        muestrear(np.ones_like, fs, 1)
    with pytest.raises(ValueError, match="fs"):
        frecuencia_alias(3, fs)


@pytest.mark.parametrize("duracion", [-1, np.inf, np.nan, [1]])
def test_muestreo_rechaza_duracion_invalida(duracion):
    with pytest.raises(ValueError, match="duracion"):
        muestrear(np.ones_like, 10, duracion)


@pytest.mark.parametrize("resultado", [1.0, [1], [[1] * 10], [1j] * 10, [np.inf] * 10])
def test_muestreo_rechaza_resultados_invalidos(resultado):
    with pytest.raises(ValueError, match="fun"):
        muestrear(lambda t: resultado, 10, 1)


def test_alias_plegado_vectorial_de_frecuencias_con_signo():
    np.testing.assert_array_equal(frecuencia_alias([-23, -7, 0, 5, 10], 10), [3, 3, 0, 5, 0])
    with pytest.raises(ValueError, match="frecuencias"):
        frecuencia_alias([np.inf], 10)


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
)
def test_frecuencia_alias_casos_teoricos(f, fs, esperado):
    assert frecuencia_alias(f, fs) == pytest.approx(esperado)


def test_dos_frecuencias_producen_mismas_muestras():
    # Dos cosenos cuyas frecuencias se pliegan al mismo alias (3 Hz y 7 Hz con fs=10 Hz)
    # son indistinguibles en los instantes de muestreo t = n / fs.
    fs = 10.0
    duracion = 1.0
    _, x1 = muestrear(lambda t: np.cos(2 * np.pi * 3.0 * t), fs=fs, duracion=duracion)
    _, x2 = muestrear(lambda t: np.cos(2 * np.pi * 7.0 * t), fs=fs, duracion=duracion)
    assert np.allclose(x1, x2)


def crear_coseno(f):
    return lambda t: np.cos(2 * np.pi * f * t)


def test_pico_espectro_cae_en_frecuencia_alias_aleatoria():
    # En la actividad 1 se usa `freqs[np.argmax(amp)] == pytest.approx(f)`
    # para f < fs/2. Aqui para la tarea 1.4 se usa
    # cualquier combinacion aleatoria de f y fs usando `frecuencia_alias(f, fs)`.
    rng = np.random.default_rng(2026)
    duracion = 1.0

    for _ in range(10):
        fs = float(rng.integers(80, 300))
        f = float(rng.uniform(1.0, 3.5 * fs))

        _, x = muestrear(crear_coseno(f), fs=fs, duracion=duracion)
        freqs, amp = espectro(x, fs=fs)

        f_pico = freqs[np.argmax(amp)]
        f_predicha = frecuencia_alias(f, fs)
        df = fs / x.size
        # Medio bin acota la distancia al bin más próximo. Aquí se comprueba
        # empíricamente argmax con un bin de margen, porque también afecta la fuga.
        assert abs(f_pico - f_predicha) <= df


def test_alias_coherente_aleatorio_cae_en_bin_exacto():
    rng = np.random.default_rng(17)
    for _ in range(10):
        fs = int(rng.integers(80, 300))
        alias = int(rng.integers(1, fs // 2))
        f = fs * rng.integers(1, 5) + rng.choice([-alias, alias])
        _, x = muestrear(crear_coseno(f), fs, 1)
        freqs, amp = espectro(x, fs)
        assert frecuencia_alias(f, fs) == alias
        assert freqs[np.argmax(amp)] == pytest.approx(alias)
