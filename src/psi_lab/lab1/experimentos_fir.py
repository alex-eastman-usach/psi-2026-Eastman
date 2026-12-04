"""Caracterización de pasabajos FIR y demostración temporal con un chirp."""

import csv

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.filtros import filtrar, fir_pasabajos, respuesta_frecuencia


def _magnitud_db(H):
    return 20 * np.log10(np.maximum(np.abs(H), 1e-12))


def _cruces_descendentes(freqs, db, nivel):
    """Interpola en dB entre muestras consecutivas que cruzan el nivel hacia abajo."""
    i = np.flatnonzero((db[:-1] > nivel) & (db[1:] <= nivel))
    fraccion = (nivel - db[i]) / (db[i + 1] - db[i])
    return freqs[i] + fraccion * (freqs[i + 1] - freqs[i])


def _limites_transicion(freqs, db, fc):
    cruces_paso = _cruces_descendentes(freqs, db, -1)
    cruces_rechazo = _cruces_descendentes(freqs, db, -20)
    inicios = cruces_paso[cruces_paso <= fc]
    finales = cruces_rechazo[cruces_rechazo >= fc]
    if inicios.size and finales.size:
        return inicios[-1], finales[0]
    return None


def _caracterizar_pasabajos(dir_salida, fs, fc):
    """Mide la transición alrededor del corte y el peor rechazo de 200 Hz a Nyquist."""
    inicio_rechazo = 200.0
    ventanas = {"rect": "Rectangular", "hamming": "Hamming", "hann": "Hann"}
    fig = Figure(figsize=(10, 7))
    ejes = fig.subplots(2, 2, sharex=True, sharey=True)
    filas = []

    for ax, largo in zip(ejes.ravel(), (21, 51, 101, 201)):
        for ventana, etiqueta in ventanas.items():
            h = fir_pasabajos(fc, fs, largo, ventana)
            freqs, H = respuesta_frecuencia(h, fs)
            db = _magnitud_db(H)
            limites = _limites_transicion(freqs, db, fc)
            ancho = None if limites is None else limites[1] - limites[0]
            # Una atenuación positiva indica pérdida respecto de la ganancia unitaria.
            atenuacion = -np.max(db[freqs >= inicio_rechazo])
            filas.append([ventana, largo, fc, ancho, atenuacion])
            ax.plot(freqs, db, label=etiqueta)

        ax.axvline(fc, color="0.4", linestyle="--", linewidth=0.8)
        ax.axvspan(inicio_rechazo, fs / 2, color="0.9", zorder=0)
        ax.set(title=f"{largo} coeficientes", xlim=(0, fs / 2), ylim=(-115, 5))
        ax.grid(True, alpha=0.3)

    ejes[0, 0].legend(loc="upper right")
    fig.suptitle(f"Pasabajos FIR con corte a {fc:g} Hz")
    fig.supxlabel("Frecuencia [Hz]")
    fig.supylabel("Magnitud [dB]")
    fig.tight_layout()
    fig.savefig(dir_salida / "fig8_respuestas_fir.png", dpi=120)

    with (dir_salida / "tabla_filtros_fir.csv").open("w", newline="", encoding="utf-8") as archivo:
        writer = csv.writer(archivo)
        writer.writerow(
            ["ventana", "n_coef", "fc_Hz", "ancho_transicion_Hz", "atenuacion_rechazo_dB"]
        )
        writer.writerows(filas)


def _graficar_chirp(dir_salida, fs, fc):
    duracion = 2.0
    f_final = fs / 2
    tasa = f_final / duracion
    t = np.arange(round(fs * duracion)) / fs
    # La fase integra f(t) = tasa*t. Arrancamos en DC.
    x = np.cos(2 * np.pi * (tasa * t**2 / 2))
    h = fir_pasabajos(fc, fs, 101, "hamming")
    y = filtrar(x, h)
    t_corte = fc / tasa
    borde = (h.size - 1) / (2 * fs)
    freqs, H = respuesta_frecuencia(h, fs)
    limites = _limites_transicion(freqs, _magnitud_db(H), fc)

    fig = Figure(figsize=(10, 6))
    ax_total, ax_detalle = fig.subplots(2, 1)
    for ax in (ax_total, ax_detalle):
        if limites is not None:
            ax.axvspan(limites[0] / tasa, limites[1] / tasa, color="tab:orange", alpha=0.16)
        ax.plot(t, x, color="0.55", lw=0.8, label="Original")
        ax.plot(t, y, color="tab:blue", lw=1.1, label="Filtrado")
        ax.axvline(t_corte, color="tab:red", linestyle="--", label=f"{fc:g} Hz ({t_corte:.2f} s)")
        ax.set(xlabel="Tiempo [s]", ylabel="Amplitud")
        ax.grid(True, alpha=0.3)

    ax_total.axvspan(t[0], borde, color="0.3", alpha=0.2, label="Bordes")
    ax_total.axvspan(t[-1] - borde, t[-1], color="0.3", alpha=0.2)
    ax_total.set(title="Chirp de 0 a 500 Hz con pasabajos FIR de 101 coeficientes", xlim=(0, t[-1]))
    ax_total.legend(loc="upper right", ncols=2)
    ax_detalle.set(title="Detalle alrededor del corte", xlim=(t_corte - 0.08, t_corte + 0.08))
    fig.tight_layout()
    fig.savefig(dir_salida / "fig9_chirp_filtrado_fir.png", dpi=120)

    print(f"Chirp: corte nominal de {fc:g} Hz en t = {t_corte:.3f} s")
    if limites is not None:
        inicio, fin = limites
        print(
            f"Transición de -1 a -20 dB: {inicio:.2f}–{fin:.2f} Hz "
            f"(t = {inicio / tasa:.3f}–{fin / tasa:.3f} s según la respuesta del FIR)"
        )


def experimento_tarea4_fir(dir_salida):
    """Genera las figuras y la tabla de filtros FIR del Laboratorio 1."""
    fs = 1000.0
    fc = 100.0
    _caracterizar_pasabajos(dir_salida, fs, fc)
    _graficar_chirp(dir_salida, fs, fc)
