import numpy as np
import pytest

from psi_lab.lab1.convolucion import convolucion_circular_fft, convolucion_directa, convolucion_fft


@pytest.mark.parametrize("funcion_conv", [convolucion_directa, convolucion_fft])
def test_convolucion_coincide_con_numpy(funcion_conv):
    # Comparamos con NumPy para verificar valores y largo de la salida
    rng = np.random.default_rng(101)
    x = rng.normal(size=75)
    # Estos coeficientes describen la respuesta al impulso del FIR.
    h = rng.normal(size=23)

    esperado = np.convolve(x, h, mode="full")
    obtenido = funcion_conv(x, h)

    assert obtenido.size == x.size + h.size - 1
    assert np.allclose(obtenido, esperado, atol=1e-10)


@pytest.mark.parametrize("funcion_conv", [convolucion_directa, convolucion_fft])
def test_convolucion_con_impulso_desplaza_senal(funcion_conv):
    # Movemos el impulso para comprobar que la entrada se desplaza intacta
    rng = np.random.default_rng(202)
    x = rng.normal(size=40)
    # El impulso se ubica en n=7 para que la salida tenga siete ceros antes de repetir la entrada.
    desplazamiento = 7
    largo_h = 12
    # Estos coeficientes describen la respuesta al impulso del FIR.
    h = np.zeros(largo_h)
    h[desplazamiento] = 1.0

    y = funcion_conv(x, h)
    # Miramos el prefijo para verificar que el desplazamiento deja ceros
    assert np.allclose(y[:desplazamiento], 0.0, atol=1e-12)
    assert np.allclose(y[desplazamiento : desplazamiento + x.size], x, atol=1e-10)
    # Después de la copia desplazada, la cola de la convolución debe quedar en cero.
    assert np.allclose(y[desplazamiento + x.size :], 0.0, atol=1e-12)


@pytest.mark.parametrize("funcion_conv", [convolucion_directa, convolucion_fft])
def test_convolucion_es_conmutativa(funcion_conv):
    # Intercambiamos las entradas para ver si el orden cambia el resultado
    rng = np.random.default_rng(303)
    x = rng.normal(size=53)
    # Estos coeficientes describen la respuesta al impulso del FIR.
    h = rng.normal(size=19)

    assert np.allclose(funcion_conv(x, h), funcion_conv(h, x), atol=1e-10)


# La misma comprobación se repite con entradas elegidas para cubrir variantes y casos límite.
@pytest.mark.parametrize(
    ("x", "h", "periodo"),
    [
        ([2], [3], 1),
        # Con período 4, los productos que exceden el último índice vuelven al comienzo.
        ([1, 0, 2, 3], [1, 2, 3], 4),
        ([1, 2, 3, 4, 5], [1, 0, 0, 0, 2], 8),
        # Con período 8, el largo lineal cabe entero. Sirve de contrapunto a los casos con plegado.
        ([1, 2, 3, 4, 5, 6], [1, 2, 3], 8),
    ],
# Esta prueba fija un caso del largo, el desplazamiento y la suma de la convolución que debe seguir funcionando tras cambiar la implementación.
)
def test_convolucion_circular_coincide_con_suma_modular(x, h, periodo):
    # Extendemos el segundo operando al período antes de indexarlo módulo ese período.
    h_pad = h + [0] * (periodo - len(h))
    esperado = [
        # La referencia calcula cada salida con la suma circular directa, sin compartir la FFT.
        sum(xk * h_pad[(n - k) % periodo] for k, xk in enumerate(x))
        for n in range(periodo)
    ]
    obtenido = convolucion_circular_fft(x, h)
    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    assert obtenido.shape == (periodo,)
    np.testing.assert_allclose(obtenido, esperado, rtol=0, atol=1e-12)


# Los dos operandos se prueban vacíos por separado y una matriz debe rechazarse.
def test_convolucion_circular_vacia_y_dimension_invalida():
    assert convolucion_circular_fft([], [1]).size == 0
    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    assert convolucion_circular_fft([1], []).size == 0
    with pytest.raises(ValueError, match="unidimensionales"):
        # El cálculo usa los mismos datos y convenciones que el resto del largo, el desplazamiento y la suma de la convolución.
        convolucion_circular_fft([[1]], [1])
