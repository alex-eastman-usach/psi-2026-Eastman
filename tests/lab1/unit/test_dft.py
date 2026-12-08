import numpy as np
import pytest

from psi_lab.lab1.dft import dft, espectro, idft


def test_dft_coincide_con_numpy_fft():
    # Comparamos señales reales y complejas para pillar errores de signo o escala
    rng = np.random.default_rng(42)
    for n in (16, 37, 64):
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        assert np.allclose(dft(x), np.fft.fft(x), atol=1e-10)


@pytest.mark.parametrize("n", [49, 50])
def test_idft_recupera_senal_compleja(n):
    rng = np.random.default_rng(123)
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    x_rec = idft(dft(x))
    assert np.allclose(x_rec, x, atol=1e-10)


@pytest.mark.parametrize("n", [47, 48])
def test_simetria_conjugada_senal_real(n):
    # Emparejamos los bins positivos y negativos porque la entrada es real
    rng = np.random.default_rng(7)
    x = rng.normal(size=n)
    X = dft(x)

    k = np.arange(1, n)
    assert np.allclose(X[n - k], np.conj(X[k]), atol=1e-10)


@pytest.mark.parametrize("compleja", [False, True])
def test_teorema_de_parseval(compleja):
    # Comparamos la energia en ambos dominios con la escala que usa la inversa
    rng = np.random.default_rng(99)
    x = rng.normal(loc=0.5, scale=2.0, size=64)
    if compleja:
        x = x + 1j * rng.normal(size=x.size)
    X = dft(x)

    energia_tiempo = np.sum(np.abs(x) ** 2)
    energia_frecuencia = np.sum(np.abs(X) ** 2) / x.size
    assert energia_tiempo == pytest.approx(energia_frecuencia, rel=1e-10)


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
@pytest.mark.parametrize("factor", [1, 3])
def test_espectro_recupera_amplitud_del_tono_coherente(ventana, factor):
    n = 101
    x = 2.5 * np.cos(2 * np.pi * 20 * np.arange(n) / n)
    freqs, amp = espectro(x, fs=n, ventana=ventana, nfft=n * factor)

    assert freqs.size == amp.size == (n * factor) // 2 + 1
    assert freqs[np.argmax(amp)] == pytest.approx(20)
    # Damos margen para la contribucion chica de la imagen de frecuencia negativa
    assert amp.max() == pytest.approx(2.5, rel=1e-5)


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
def test_espectro_dc_y_nyquist_con_ganancia_unitaria(ventana):
    n = 32
    freqs, dc = espectro(np.full(n, 3.0), n, ventana, nfft=2 * n)
    _, nyquist = espectro(2.5 * (-1.0) ** np.arange(n), n, ventana, nfft=2 * n)
    assert freqs[[0, -1]] == pytest.approx([0, n / 2])
    assert dc[0] == pytest.approx(3.0)
    assert nyquist[-1] == pytest.approx(2.5)


def test_espectro_impar_duplica_el_ultimo_bin_positivo():
    n = 9
    x = 3 * np.cos(2 * np.pi * 4 * np.arange(n) / n)
    freqs, amp = espectro(x, fs=n)
    np.testing.assert_array_equal(freqs, np.arange(5))
    np.testing.assert_allclose(amp, [0, 0, 0, 0, 3], atol=1e-12)


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
def test_espectro_vacio_y_unitario(ventana):
    assert all(a.size == 0 for a in espectro([], 8, ventana, nfft=2))
    freqs, amp = espectro([-2], 8, ventana)
    np.testing.assert_array_equal(freqs, [0])
    np.testing.assert_array_equal(amp, [2])


@pytest.mark.parametrize("nfft", [0, -1, 1, 4.5, True])
def test_espectro_rechaza_nfft_invalido(nfft):
    with pytest.raises(ValueError, match="nfft"):
        espectro([1, 2], 8, nfft=nfft)


@pytest.mark.parametrize("x", [3, [[1]], [1j], [np.inf]])
def test_espectro_rechaza_senal_invalida(x):
    with pytest.raises(ValueError, match="x"):
        espectro(x, 8)


def test_espectro_rechaza_fs_y_ventanas_invalidas():
    with pytest.raises(ValueError, match="fs"):
        espectro([1], 0)
    with pytest.raises(ValueError, match="ventana"):
        espectro([1], 8, "triangular")
    # Hann de 2 muestras vale [0, 0] y no se puede calibrar
    with pytest.raises(ValueError, match="ganancia coherente"):
        espectro([1, 2], 8, "hann")


@pytest.mark.parametrize("transformada", [dft, idft])
def test_transformadas_vacias_unitarias_y_unidimensionales(transformada):
    assert transformada([]).size == 0
    np.testing.assert_array_equal(transformada([2 + 3j]), [2 + 3j])
    with pytest.raises(ValueError, match="unidimensional"):
        transformada([[1, 2]])


def test_dft_por_bloques_coincide_con_referencia():
    # Con 1025 muestras caben 1023 filas por bloque, asi que se usan dos bloques
    x = np.random.default_rng(51).normal(size=1025)
    np.testing.assert_allclose(dft(x), np.fft.fft(x), rtol=0, atol=1e-9)
