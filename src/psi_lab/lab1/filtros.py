"""Diseño de filtros FIR por ventana y aplicación con retardo compensado."""

from numbers import Integral, Real

import numpy as np

from psi_lab.lab1.convolucion import convolucion_directa
from psi_lab.lab1.dft import _obtener_ventana

""" Revisa que valor sea un entero mayor o igual a 1
    Entradas:
        valor: numero a revisar
        nombre: nombre del parametro para el mensaje de error
    Salidas:
        valor como int (ValueError si no es un entero positivo)
"""
def _entero_positivo(valor, nombre):
    # Un booleano es un entero en Python, pero no representa una cantidad de coeficientes.
    if isinstance(valor, bool) or not isinstance(valor, Integral) or valor < 1:
        raise ValueError(f"{nombre} debe ser un entero positivo.")
    # Devolvemos el resultado en el formato que recibe la siguiente etapa del diseño, la respuesta y el retardo FIR.
    return int(valor)

""" Revisa que valor sea un numero real finito
    Entradas:
        valor: numero a revisar
        nombre: nombre del parametro para el mensaje de error
    Salidas:
        valor como float (TypeError o ValueError si no cumple)
"""
# Aislamos esta parte del diseño, la respuesta y el retardo FIR para poder usarla y comprobarla por separado.
def _real_finito(valor, nombre):
    if isinstance(valor, bool) or not isinstance(valor, Real):
        raise TypeError(f"{nombre} debe ser un número real.")
    # Un entero enorme no cabe en float y float() lanza OverflowError
    try:
        valor = float(valor)
    # Esta rama traduce el fallo al contrato que esperan quienes llaman a la función.
    except OverflowError as error:
        raise ValueError(f"{nombre} está fuera del rango representable.") from error
    # Comprobamos la propiedad de todas las muestras o del arreglo antes de usarlo en la siguiente etapa.
    if not np.isfinite(valor):
        raise ValueError(f"{nombre} debe ser un número real finito.")
    # Devolvemos el resultado en el formato que recibe la siguiente etapa del diseño, la respuesta y el retardo FIR.
    return valor

""" Revisa fs y calcula su frecuencia de Nyquist
    Entradas:
        fs: frecuencia de muestreo en Hz
    Salidas:
        fs / 2 como float
"""
# La mitad de la tasa es el máximo del eje positivo del espectro.
def _nyquist(fs):
    nyquist = _real_finito(fs, "fs") / 2
    # Esta condición decide si se puede continuar por el camino habitual del diseño, la respuesta y el retardo FIR.
    if nyquist <= 0:
        raise ValueError("fs debe ser positiva y su frecuencia de Nyquist debe ser representable.")
    # Convertimos la fracción normalizada a Hz para entregar una grilla legible.
    return nyquist

""" Convierte valores en un arreglo 1D con valores finitos
    Entradas:
        valores: lista o arreglo
        nombre: nombre del parametro para el mensaje de error
        complejo: True para aceptar valores complejos
    Salidas:
        arreglo 1D float (complex si complejo es True)
"""
# Aislamos esta parte del diseño, la respuesta y el retardo FIR para poder usarla y comprobarla por separado.
def _vector(valores, nombre, *, complejo=False):
    arreglo = np.asarray(valores)
    # La longitud o dimensión se verifica antes de aplicar índices y fórmulas que dependen de ella.
    if arreglo.ndim != 1:
        raise ValueError(f"{nombre} debe ser un arreglo unidimensional.")
    # La respuesta en frecuencia admite coeficientes complejos; el filtrado real conserva su dominio.
    if not complejo and np.iscomplexobj(arreglo):
        raise ValueError(f"{nombre} debe contener valores reales.")
    # Comprobamos la propiedad de todas las muestras o del arreglo antes de usarlo en la siguiente etapa.
    arreglo = np.asarray(arreglo, dtype=complex if complejo else float)
    if not np.all(np.isfinite(arreglo)):
        raise ValueError(f"{nombre} debe contener valores finitos.")
    return arreglo

""" Diseña un FIR simetrico de corte fc (Hz), con ganancia unitaria en DC
    Entradas:
        fc: frecuencia de corte en Hz, entre 0 y fs/2
        fs: frecuencia de muestreo en Hz
        n_coef: cantidad de coeficientes
        ventana: 'rect', 'hann' o 'hamming'
    Salidas:
        arreglo h de n_coef coeficientes, simetrico y con suma 1
"""
# La mitad de la tasa es el máximo del eje positivo del espectro.
def fir_pasabajos(fc, fs, n_coef, ventana="hamming"):
    nyquist = _nyquist(fs)
    # La sinc define el corte y la ventana permite usar solo un número finito de coeficientes.
    fc = _real_finito(fc, "fc")
    n_coef = _entero_positivo(n_coef, "n_coef")
    # Esta condición decide si se puede continuar por el camino habitual del diseño, la respuesta y el retardo FIR.
    if not 0 < fc < nyquist:
        raise ValueError("fc debe estar entre 0 y fs/2, sin incluir los extremos.")
    # Esta condición decide si se puede continuar por el camino habitual del diseño, la respuesta y el retardo FIR.
    if not isinstance(ventana, str) or ventana.strip().lower() not in ("rect", "hann", "hamming"):
        raise ValueError("ventana debe ser 'rect', 'hann' o 'hamming'.")

    # Centramos el indice en (n_coef - 1) / 2 para que el filtro sea simetrico (fase lineal)
    indice_centrado = np.arange(n_coef) - (n_coef - 1) / 2
    # Expresamos el corte como fracción de Nyquist para usar la sinc normalizada de NumPy.
    corte_relativo = fc / nyquist
    h = corte_relativo * np.sinc(corte_relativo * indice_centrado)
    # La ventana suaviza el recorte de la sinc y modifica la respuesta cerca del corte.
    h *= _obtener_ventana(n_coef, ventana)
    # Normalizamos con la suma de los coeficientes para dejar ganancia unitaria en DC
    ganancia_dc = h.sum()
    # Una suma casi nula no permite normalizar sin amplificar el error de redondeo.
    if abs(ganancia_dc) <= np.finfo(float).eps * np.abs(h).sum():
        raise ValueError("El filtro enventanado carece de una ganancia normalizable en DC.")
    # Devolvemos el resultado en el formato que recibe la siguiente etapa del diseño, la respuesta y el retardo FIR.
    return h / ganancia_dc

""" Invierte un FIR restandolo de un impulso centrado (pasabajos a pasaaltos)
    Entradas:
        h: coeficientes del filtro, de largo impar
    Salidas:
        arreglo del mismo largo con el filtro complementario
"""
def _complemento(h):
    # Pedimos un centro entero para que el impulso quede alineado con el filtro
    if h.size % 2 == 0:
        raise ValueError("La inversión espectral por impulso centrado requiere n_coef impar.")
    # delta[n - M] - h: cambiamos el signo y sumamos 1 en el centro
    complemento = -h
    complemento[h.size // 2] += 1.0
    # Devolvemos el resultado en el formato que recibe la siguiente etapa del diseño, la respuesta y el retardo FIR.
    return complemento

""" Diseña un FIR pasaaltos por inversion espectral, con n_coef impar
    Entradas:
        fc: frecuencia de corte en Hz, entre 0 y fs/2
        fs: frecuencia de muestreo en Hz
        n_coef: cantidad de coeficientes, impar
        ventana: 'rect', 'hann' o 'hamming'
    Salidas:
        arreglo h de n_coef coeficientes
"""
def fir_pasaaltos(fc, fs, n_coef, ventana="hamming"):
    return _complemento(fir_pasabajos(fc, fs, n_coef, ventana))

""" Diseña un FIR pasabanda entre f1 y f2 (Hz) por diferencia de pasabajos
    Entradas:
        f1: borde inferior de la banda en Hz
        f2: borde superior de la banda en Hz, mayor que f1
        fs: frecuencia de muestreo en Hz
        n_coef: cantidad de coeficientes
        ventana: 'rect', 'hann' o 'hamming'
    Salidas:
        arreglo h de n_coef coeficientes
"""
# Aislamos esta parte del diseño, la respuesta y el retardo FIR para poder usarla y comprobarla por separado.
def fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming"):
    f1 = _real_finito(f1, "f1")
    # Esta condición decide si se puede continuar por el camino habitual del diseño, la respuesta y el retardo FIR.
    f2 = _real_finito(f2, "f2")
    if f1 >= f2:
        # Invertir los bordes produciría una diferencia de pasabajos con la banda de signo contrario.
        raise ValueError("f1 debe ser menor que f2.")
    # La diferencia cancela las frecuencias que comparten los dos pasabajos.
    return fir_pasabajos(f2, fs, n_coef, ventana) - fir_pasabajos(f1, fs, n_coef, ventana)

""" Diseña un FIR rechazabanda por complemento del pasabanda, con n_coef impar
    Entradas:
        f1: borde inferior de la banda rechazada en Hz
        f2: borde superior de la banda rechazada en Hz, mayor que f1
        fs: frecuencia de muestreo en Hz
        n_coef: cantidad de coeficientes, impar
        ventana: 'rect', 'hann' o 'hamming'
    Salidas:
        arreglo h de n_coef coeficientes
"""
def fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming"):
    return _complemento(fir_pasabanda(f1, f2, fs, n_coef, ventana))

""" Devuelve n frecuencias de 0 a fs/2 (Hz), inclusive, y la DTFT compleja
    Con n=1 evalua solo DC. Todos los coeficientes de h intervienen para cualquier n.

    Entradas:
        h: coeficientes del filtro (reales o complejos)
        fs: frecuencia de muestreo en Hz
        n: cantidad de frecuencias a evaluar
    Salidas:
        freqs: n frecuencias de 0 a fs/2 en Hz
        H: respuesta compleja del filtro en esas frecuencias
"""
# La mitad de la tasa es el máximo del eje positivo del espectro.
def respuesta_frecuencia(h, fs, n=4096):
    nyquist = _nyquist(fs)
    # Estos coeficientes describen la respuesta al impulso del FIR.
    n = _entero_positivo(n, "n")
    h = _vector(h, "h", complejo=True)
    # La longitud o dimensión se verifica antes de aplicar índices y fórmulas que dependen de ella.
    if h.size == 0:
        raise ValueError("h debe contener al menos un coeficiente.")

    # Cada punto sobre el semicírculo corresponde a una frecuencia entre DC y Nyquist.
    fraccion = np.linspace(0, 1, n)
    z = np.exp(-1j * np.pi * fraccion)
    # Evaluamos con Horner para usar todos los coeficientes sin guardar una matriz
    respuesta = np.zeros(n, dtype=complex)
    for coeficiente in h[::-1]:
        # Horner recorre los coeficientes desde el último para conservar todas las potencias del retardo.
        respuesta *= z
        respuesta += coeficiente
    # Convertimos la fracción normalizada a Hz para entregar una grilla legible.
    return nyquist * fraccion, respuesta

""" Filtra x y recorta la convolucion completa al centro de h, de largo impar
    Compensa (len(h)-1)/2 muestras para filtros simetricos. Fuera del intervalo
    observado, la convolucion supone que x vale cero.

    Entradas:
        x: senal 1D
        h: coeficientes del FIR, de largo impar
    Salidas:
        arreglo float del mismo largo que x, sin el retardo del filtro
"""
# Esta señal de entrada es la referencia para calcular o comprobar la salida.
def filtrar(x, h):
    x = _vector(x, "x")
    # Estos coeficientes describen la respuesta al impulso del FIR.
    h = _vector(h, "h")
    if h.size == 0 or h.size % 2 == 0:
        # Con largo par el centro queda entre dos muestras, fuera del recorte con índices enteros.
        raise ValueError("h debe tener un largo impar y positivo para compensar el retardo.")
    # Corremos el inicio del recorte para compensar el retardo del FIR simetrico
    retardo = h.size // 2
    y = convolucion_directa(x, h)
    # El recorte compensa el centro del FIR y devuelve tantas muestras como entraron.
    return y[retardo : retardo + x.size]
