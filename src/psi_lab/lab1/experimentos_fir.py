"""Caracterización de pasabajos FIR y demostración temporal con un chirp."""

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1._resultados import amplitud_db, guardar_csv
from psi_lab.lab1.filtros import filtrar, fir_pasabajos, respuesta_frecuencia

""" Interpola en dB entre muestras consecutivas que cruzan el nivel hacia abajo
    Entradas:
        freqs: frecuencias en Hz
        db: magnitud en dB en esas frecuencias
        nivel: nivel en dB que se busca
    Salidas:
        arreglo con las frecuencias en Hz donde la curva baja del nivel
"""
def _cruces_descendentes(freqs, db, nivel):
    i = np.flatnonzero((db[:-1] > nivel) & (db[1:] <= nivel))
    # Interpolamos entre bins vecinos para estimar el cruce con precisión inferior a un bin.
    fraccion = (nivel - db[i]) / (db[i + 1] - db[i])
    return freqs[i] + fraccion * (freqs[i + 1] - freqs[i])

""" Busca donde empieza (-1 dB) y donde termina (-20 dB) la transicion del filtro
    Entradas:
        freqs: frecuencias en Hz
        db: magnitud en dB en esas frecuencias
        fc: frecuencia de corte en Hz
    Salidas:
        tupla (inicio, fin) en Hz, o None si no se encuentran los cruces
"""
# Aislamos esta parte de la comparación de ventanas y largos FIR para poder usarla y comprobarla por separado.
def _limites_transicion(freqs, db, fc):
    cruces_paso = _cruces_descendentes(freqs, db, -1)
    # Estos valores se usan juntos en el flujo de la comparación de ventanas y largos FIR.
    cruces_rechazo = _cruces_descendentes(freqs, db, -20)
    # Ultimo cruce de -1 dB antes del corte y primer cruce de -20 dB despues
    inicios = cruces_paso[cruces_paso <= fc]
    finales = cruces_rechazo[cruces_rechazo >= fc]
    # La longitud o dimensión se verifica antes de aplicar índices y fórmulas que dependen de ella.
    if inicios.size and finales.size:
        # Tomamos los cruces más próximos al corte, uno de paso y uno de rechazo.
        return inicios[-1], finales[0]
    return None

""" Mide la transicion alrededor del corte y el peor rechazo de 200 Hz a Nyquist
    Entradas:
        dir_salida: carpeta de salida (Path)
        fs: frecuencia de muestreo en Hz
        fc: frecuencia de corte en Hz
    Salidas:
        ninguna (guarda fig8_respuestas_fir.png y tabla_filtros_fir.csv)
"""
# Aislamos esta parte de la comparación de ventanas y largos FIR para poder usarla y comprobarla por separado.
def _caracterizar_pasabajos(dir_salida, fs, fc):
    inicio_rechazo = 200.0
    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    ventanas = {"rect": "Rectangular", "hamming": "Hamming", "hann": "Hann"}
    fig = Figure(figsize=(10, 7))
    # La tabla mantiene la relación entre los parámetros y las mediciones.
    ejes = fig.subplots(2, 2, sharex=True, sharey=True)
    filas = []

    # Cada panel mantiene el largo fijo para comparar el efecto de cambiar la ventana.
    for ax, largo in zip(ejes.ravel(), (21, 51, 101, 201)):
        for ventana, etiqueta in ventanas.items():
            # Estos coeficientes describen la respuesta al impulso del FIR.
            h = fir_pasabajos(fc, fs, largo, ventana)
            freqs, H = respuesta_frecuencia(h, fs)
            # Pasamos la magnitud a una escala logarítmica para comparar picos y atenuaciones.
            db = amplitud_db(abs(H))
            limites = _limites_transicion(freqs, db, fc)
            # Cada ventana cambia el equilibrio entre ancho de transición y atenuación.
            ancho = None if limites is None else limites[1] - limites[0]
            # Cambiamos el signo para expresar la perdida de ganancia como atenuacion positiva
            atenuacion = -np.max(db[freqs >= inicio_rechazo])
            filas.append([ventana, largo, fc, ancho, atenuacion])
            # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
            ax.plot(freqs, db, label=etiqueta)

        ax.axvline(fc, color="0.4", linestyle="--", linewidth=0.8)
        # Sombreamos solo la banda sobre la que se calculó la atenuación de la tabla.
        ax.axvspan(inicio_rechazo, fs / 2, color="0.9", zorder=0)
        ax.set(title=f"{largo} coeficientes", xlim=(0, fs / 2), ylim=(-115, 5))
        # La grilla ayuda a leer valores y la leyenda distingue las series superpuestas.
        ax.grid(True, alpha=0.3)

    # La leyenda o la escala identifica las series y valores representados en el gráfico.
    ejes[0, 0].legend(loc="upper right")
    fig.suptitle(f"Pasabajos FIR con corte a {fc:g} Hz")
    # Estos valores se usan juntos en el flujo de la comparación de ventanas y largos FIR.
    fig.supxlabel("Frecuencia [Hz]")
    fig.supylabel("Magnitud [dB]")
    # El archivo de salida se usa en el informe; ajustamos la figura antes de exportarla cuando corresponde.
    fig.tight_layout()
    fig.savefig(dir_salida / "fig8_respuestas_fir.png", dpi=120)

    # Guardamos los valores del experimento para que se puedan revisar sin estimarlos desde la figura.
    guardar_csv(
        dir_salida / "tabla_filtros_fir.csv",
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        ["ventana", "n_coef", "fc_Hz", "ancho_transicion_Hz", "atenuacion_rechazo_dB"],
        filas,
    )

""" Filtra un chirp de 0 a fs/2 para ver en el tiempo donde corta el FIR
    Entradas:
        dir_salida: carpeta de salida (Path)
        fs: frecuencia de muestreo en Hz
        fc: frecuencia de corte en Hz
    Salidas:
        ninguna (guarda fig9_chirp_filtrado_fir.png y escribe la transicion en consola)
"""
# La duración en segundos determina la cantidad de muestras observadas.
def _graficar_chirp(dir_salida, fs, fc):
    duracion = 2.0
    # El chirp convierte un barrido en frecuencia en una comparación que se puede ver en el tiempo.
    f_final = fs / 2
    # La frecuencia sube linealmente con una pendiente en Hz por segundo.
    tasa = f_final / duracion
    t = np.arange(round(fs * duracion)) / fs
    # Integramos la frecuencia para que la fase siga un chirp que parte en cero
    x = np.cos(2 * np.pi * (tasa * t**2 / 2))
    h = fir_pasabajos(fc, fs, 101, "hamming")
    # Estos valores se usan juntos en el flujo de la comparación de ventanas y largos FIR.
    y = filtrar(x, h)
    # La frecuencia instantanea es tasa * t, asi que el chirp pasa por fc en fc / tasa
    t_corte = fc / tasa
    borde = (h.size - 1) / (2 * fs)
    # Cada bin se vincula con una frecuencia física en Hz.
    freqs, H = respuesta_frecuencia(h, fs)
    limites = _limites_transicion(freqs, amplitud_db(abs(H)), fc)

    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig = Figure(figsize=(10, 6))
    ax_total, ax_detalle = fig.subplots(2, 1)
    # Cada vuelta procesa una entrada o condición de la comparación de ventanas y largos FIR con los mismos criterios.
    for ax in (ax_total, ax_detalle):
        if limites is not None:
            # Transformamos los cruces de la respuesta a segundos para compararlos con la señal filtrada.
            ax.axvspan(limites[0] / tasa, limites[1] / tasa, color="tab:orange", alpha=0.16)
        ax.plot(t, x, color="0.55", lw=0.8, label="Original")
        # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
        ax.plot(t, y, color="tab:blue", lw=1.1, label="Filtrado")
        ax.axvline(t_corte, color="tab:red", linestyle="--", label=f"{fc:g} Hz ({t_corte:.2f} s)")
        # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
        ax.set(xlabel="Tiempo [s]", ylabel="Amplitud")
        ax.grid(True, alpha=0.3)

    # Los bordes dependen del relleno implícito afuera del registro y se marcan aparte.
    ax_total.axvspan(t[0], borde, color="0.3", alpha=0.2, label="Bordes")
    ax_total.axvspan(t[-1] - borde, t[-1], color="0.3", alpha=0.2)
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_total.set(title="Chirp de 0 a 500 Hz con pasabajos FIR de 101 coeficientes", xlim=(0, t[-1]))
    ax_total.legend(loc="upper right", ncols=2)
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_detalle.set(title="Detalle alrededor del corte", xlim=(t_corte - 0.08, t_corte + 0.08))
    fig.tight_layout()
    # Exportamos fig9_chirp_filtrado_fir.png para insertarla junto a la medición en el informe.
    fig.savefig(dir_salida / "fig9_chirp_filtrado_fir.png", dpi=120)

    # La salida de consola deja visible este dato durante una ejecución sin abrir los archivos.
    print(f"Chirp: corte nominal de {fc:g} Hz en t = {t_corte:.3f} s")
    if limites is not None:
        # El origen determina qué porción del registro se usa en la operación.
        inicio, fin = limites
        print(
            f"Transición de -1 a -20 dB: {inicio:.2f}-{fin:.2f} Hz "
            f"(t = {inicio / tasa:.3f}-{fin / tasa:.3f} s según la respuesta del FIR)"
        )

""" Genera las figuras y la tabla de filtros FIR del Laboratorio 1
    Entradas:
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda fig8, fig9 y tabla_filtros_fir.csv)
"""
# La tasa de muestreo fija la escala del eje temporal y de los bins.
def experimento_tarea4_fir(dir_salida):
    fs = 1000.0
    # Estos valores se usan juntos en el flujo de la comparación de ventanas y largos FIR.
    fc = 100.0
    _caracterizar_pasabajos(dir_salida, fs, fc)
    # Estos valores se usan juntos en el flujo de la comparación de ventanas y largos FIR.
    _graficar_chirp(dir_salida, fs, fc)
