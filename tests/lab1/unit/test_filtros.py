import numpy as np
import pytest

# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1 import (
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
    respuesta_frecuencia,
)

FS = 1000.0


@pytest.mark.parametrize("ventana", ["rect", "hann", "hamming"])
# Incluimos un largo par porque el pasabajos si lo admite
@pytest.mark.parametrize("n_coef", [21, 52, 101])
def test_pasabajos_simetrico_y_normalizado(ventana, n_coef):
    # Estos coeficientes describen la respuesta al impulso del FIR.
    h = fir_pasabajos(100, FS, n_coef, ventana)

    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    assert h.shape == (n_coef,)
    assert h.sum() == pytest.approx(1, abs=1e-12)
    # El margen numérico deja que el cálculo use otro orden de operaciones sin alterar el resultado esperado.
    np.testing.assert_allclose(h, h[::-1], rtol=0, atol=1e-12)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize(
    ("disenar", "cortes", "paso", "rechazo"),
    [
        (fir_pasabajos, (100,), ((0, 70),), ((130, 500),)),
        (fir_pasaaltos, (100,), ((130, 500),), ((0, 70),)),
        (fir_pasabanda, (100, 220), ((130, 190),), ((0, 70), (250, 500))),
        (fir_rechazabanda, (100, 220), ((0, 70), (250, 500)), ((130, 190),)),
    ],
# Esta prueba fija un caso de la ganancia, la simetría y el retardo del FIR que debe seguir funcionando tras cambiar la implementación.
)
def test_ganancia_en_bandas_alejadas_de_la_transicion(disenar, cortes, paso, rechazo):
    # Estos coeficientes describen la respuesta al impulso del FIR.
    h = disenar(*cortes, FS, 201)
    freqs, H = respuesta_frecuencia(h, FS)

    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    assert h.shape == (201,)
    np.testing.assert_allclose(h, h[::-1], rtol=0, atol=1e-12)
    # Cada vuelta procesa una entrada o condición de la ganancia, la simetría y el retardo del FIR con los mismos criterios.
    for f_min, f_max in paso:
        magnitud = np.abs(H[(freqs >= f_min) & (freqs <= f_max)])
        # Damos margen al rizado para separar las variaciones normales de un error de ganancia
        np.testing.assert_allclose(magnitud, 1, rtol=0, atol=0.01)
    for f_min, f_max in rechazo:
        # Esta condición forma parte de la referencia que la prueba exige para la ganancia, la simetría y el retardo del FIR.
        magnitud = np.abs(H[(freqs >= f_min) & (freqs <= f_max)])
        assert magnitud.max() < 10 ** (-40 / 20)


def test_pasaaltos_rechaza_dc():
    h = fir_pasaaltos(100, FS, 51)

    assert h.sum() == pytest.approx(0, abs=1e-12)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize("n", [2, 37])
def test_respuesta_compleja_coincide_con_fft_de_referencia(n):
    # Estos coeficientes describen la respuesta al impulso del FIR.
    h = np.array([0.5, -0.25 + 0.2j, 0.1, 0.3])
    freqs, H = respuesta_frecuencia(h, FS, n=n)
    # Tomamos un bin por medio para comparar la misma grilla aun con pocos puntos
    largo_fft = 4 * (n - 1)
    referencia = np.fft.fft(h, n=largo_fft)[: largo_fft // 2 + 1 : 2]

    np.testing.assert_allclose(freqs, np.linspace(0, FS / 2, n), rtol=0, atol=1e-12)
    np.testing.assert_allclose(H, referencia, rtol=0, atol=1e-12)


# Pedir una sola frecuencia evalúa DC e incluye todos los coeficientes.
def test_respuesta_con_un_punto_evalua_solo_dc():
    freqs, H = respuesta_frecuencia([1, 2, 3], FS, n=1)

    np.testing.assert_array_equal(freqs, [0])
    np.testing.assert_array_equal(H, [6 + 0j])


# Un impulso de posición conocida permite medir si el recorte compensa el retardo del FIR.
def test_filtrar_compensa_el_retardo_de_un_impulso():
    x = np.zeros(100)
    # Estos coeficientes describen la respuesta al impulso del FIR.
    x[37] = 1
    h = fir_pasabajos(100, FS, 21)

    y = filtrar(x, h)

    # La referencia se fija por separado de la implementación que se comprueba.
    esperado = np.zeros_like(x)
    esperado[27:48] = h
    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    assert y.shape == x.shape
    assert np.argmax(y) == 37
    # El margen numérico deja que el cálculo use otro orden de operaciones sin alterar el resultado esperado.
    np.testing.assert_allclose(y, esperado, rtol=0, atol=1e-12)


def test_filtrar_con_filtro_mas_largo_que_la_senal():
    np.testing.assert_allclose(filtrar([1, 2], [1, 2, 3, 4, 3, 2, 1]), [10, 11])


# Esta prueba fija un caso de la ganancia, la simetría y el retardo del FIR que debe seguir funcionando tras cambiar la implementación.
def test_filtrar_senal_vacia_y_filtro_unitario():
    assert filtrar([], [1]).size == 0
    # El cálculo usa los mismos datos y convenciones que el resto de la ganancia, la simetría y el retardo del FIR.
    np.testing.assert_array_equal(filtrar([2, 3], [1]), [2, 3])


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize(
    ("fc", "fs", "n_coef", "ventana"),
    [
        (0, FS, 21, "hamming"),
        (500, FS, 21, "hamming"),
        (501, FS, 21, "hamming"),
        (np.nan, FS, 21, "hamming"),
        (100, 0, 21, "hamming"),
        (100, -FS, 21, "hamming"),
        (100, np.inf, 21, "hamming"),
        (100, FS, 0, "hamming"),
        (100, FS, 21.5, "hamming"),
        (100, FS, True, "hamming"),
        (100, FS, 1, "desconocida"),
        (100, FS, 2, "hann"),
    ],
# Esta prueba fija un caso de la ganancia, la simetría y el retardo del FIR que debe seguir funcionando tras cambiar la implementación.
)
def test_pasabajos_rechaza_parametros_invalidos(fc, fs, n_coef, ventana):
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError):
        fir_pasabajos(fc, fs, n_coef, ventana)


# Esta prueba fija un caso del rechazo de entradas fuera del contrato que debe seguir funcionando tras cambiar la implementación.
def test_pasabajos_rechaza_frecuencia_no_numerica():
    with pytest.raises(TypeError, match="fc"):
        # El cálculo usa los mismos datos y convenciones que el resto del rechazo de entradas fuera del contrato.
        fir_pasabajos("100", FS, 21)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize(("f1", "f2"), [(220, 100), (100, 100), (0, 220), (100, 500)])
def test_pasabanda_rechaza_cortes_invalidos(f1, f2):
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError):
        fir_pasabanda(f1, f2, FS, 21)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize(
    ("funcion", "args"),
    [
        (respuesta_frecuencia, ([], FS)),
        (respuesta_frecuencia, ([[1, 2]], FS)),
        (respuesta_frecuencia, ([1], FS, 0)),
        (respuesta_frecuencia, ([1], FS, 2.5)),
        (respuesta_frecuencia, ([np.nan], FS)),
        (filtrar, ([[1]], [1])),
        (filtrar, ([1], [[1]])),
        (filtrar, ([np.inf], [1])),
        (filtrar, ([1j], [1])),
        (filtrar, ([1], [])),
    ],
# Esta prueba fija un caso de la ganancia, la simetría y el retardo del FIR que debe seguir funcionando tras cambiar la implementación.
)
def test_respuesta_y_filtrar_rechazan_entradas_invalidas(funcion, args):
    # El caso tiene éxito si la operación informa el tipo de error esperado.
    with pytest.raises(ValueError):
        funcion(*args)


# Un FIR simétrico par puede diseñarse por diferencia y tiene un cero en Nyquist.
def test_pasabanda_admite_largo_par_con_cero_en_nyquist():
    # Un FIR simetrico de largo par siempre vale cero en Nyquist
    h = fir_pasabanda(100, 220, FS, 52)
    _, H = respuesta_frecuencia(h, FS, n=2)

    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    assert h.shape == (52,)
    np.testing.assert_allclose(h, h[::-1], rtol=0, atol=1e-12)
    # El margen numérico deja que el cálculo use otro orden de operaciones sin alterar el resultado esperado.
    np.testing.assert_allclose(H, 0, rtol=0, atol=1e-12)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize(
    ("funcion", "args"),
    [
        (fir_pasaaltos, (100, FS, 52)),
        (fir_rechazabanda, (100, 220, FS, 52)),
        (filtrar, ([1, 2, 3], [0.5, 0.5])),
    ],
)
# Esta prueba fija un caso del rechazo de entradas fuera del contrato que debe seguir funcionando tras cambiar la implementación.
def test_inversion_y_compensacion_rechazan_largos_pares(funcion, args):
    with pytest.raises(ValueError, match="impar"):
        # Estos datos permiten comprobar el rechazo de entradas fuera del contrato con entradas conocidas.
        funcion(*args)
