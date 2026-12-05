"""Experimentos con señales sintéticas para el caso aplicado de audio."""

import csv

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1.caso_audio import (
    FS_AUDIO,
    SALTO_AUDIO,
    _filtro_antialias,
    construir_indice,
    detectar_picos,
    generar_huellas,
    preprocesar_audio,
    reconocer,
    remuestrear_audio,
    stft,
    votar_desfases,
)
from psi_lab.lab1.datos import agregar_ruido_blanco, extraer_fragmento, generar_catalogo_sintetico
from psi_lab.lab1.filtros import respuesta_frecuencia
from psi_lab.lab1.muestreo import frecuencia_alias


def _guardar_csv(ruta, columnas, filas):
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        writer = csv.writer(archivo)
        writer.writerow(columnas)
        writer.writerows(filas)


def _espectro_estacionario(x, fs):
    # El segundo central deja fuera los extremos y contiene ciclos enteros de ambos tonos.
    inicio = fs // 2
    _, f, Z = stft(x[inicio : inicio + fs], fs, n_fft=fs, ventana="rect")
    amp = abs(Z[:, 0]) / fs
    amp[1 : (fs + 1) // 2] *= 2
    return f, amp


def _db(amplitud):
    return 20 * np.log10(np.maximum(amplitud, 1e-12))


def experimento_b1(dir_salida):
    """Compara el plegado con y sin el pasabajos propio."""
    fs = 44100
    t = np.arange(2 * fs) / fs
    x = np.cos(2 * np.pi * 1000 * t) + np.cos(2 * np.pi * 7000 * t)
    auxiliares = (
        (x, fs, "Original"),
        (x[::4], FS_AUDIO, "Diezmado sin FIR"),
        (remuestrear_audio(x, fs), FS_AUDIO, "Diezmado con FIR"),
    )
    fig = Figure(figsize=(9, 7), layout="constrained")
    mediciones = []
    for ax, (senal, tasa, titulo) in zip(fig.subplots(3, 1), auxiliares):
        f, amp = _espectro_estacionario(senal, tasa)
        mediciones.append(amp)
        ax.plot(f, _db(amp), lw=0.9)
        ax.set(
            title=titulo,
            xlim=(0, min(8000, tasa / 2)),
            ylim=(-100, 5),
            xlabel="Frecuencia [Hz]",
            ylabel="Amplitud [dB ref. 1]",
        )
        ax.grid(alpha=0.3)
    fig.savefig(dir_salida / "fig10_audio_aliasing.png", dpi=120)

    original, sin_fir, con_fir = mediciones
    filas = []
    for tono in (1000, 7000):
        aparente = int(frecuencia_alias(tono, FS_AUDIO))
        atenuacion = _db(sin_fir[aparente]) - _db(con_fir[aparente])
        filas.append(
            (tono, aparente, original[tono], sin_fir[aparente], con_fir[aparente], atenuacion)
        )
    _guardar_csv(
        dir_salida / "tabla_audio_aliasing.csv",
        ["tono_Hz", "aparente_Hz", "amp_original", "amp_sin_fir", "amp_con_fir", "atenuacion_dB"],
        filas,
    )

    filas = []
    for origen in (22050, 44100, 48000):
        h = _filtro_antialias(origen, FS_AUDIO)
        f, H = respuesta_frecuencia(h, origen, n=32769)
        magnitud = abs(H)
        paso = np.max(abs(_db(magnitud[f <= 4300])))
        rechazo = -_db(magnitud[f >= FS_AUDIO / 2].max())
        filas.append((origen, FS_AUDIO, h.size, 4800, paso, rechazo))
    _guardar_csv(
        dir_salida / "tabla_audio_fir.csv",
        [
            "fs_origen_Hz",
            "fs_destino_Hz",
            "n_coef",
            "corte_Hz",
            "desviacion_max_0_4300_dB",
            "atenuacion_min_desde_nyquist_dB",
        ],
        filas,
    )


def _dibujar_espectrograma(ax, t, f, Z):
    mag = abs(Z)
    db = _db(mag / max(mag.max(), 1e-12))
    return ax.pcolormesh(t, f, db, shading="auto", vmin=-55, vmax=0, cmap="magma")


def experimento_b2(dir_salida):
    """Compara tres ventanas temporales conservando el 75 % de solapamiento."""
    t = np.arange(3 * FS_AUDIO) / FS_AUDIO
    dos_tonos = np.cos(2 * np.pi * 440 * t) + np.cos(2 * np.pi * 455 * t)
    x = np.where(t < 1, dos_tonos, np.cos(2 * np.pi * np.where(t < 2, 750, 1200) * t))
    fig = Figure(figsize=(9, 8), layout="constrained")
    ejes = fig.subplots(3, 1, sharex=True, sharey=True)
    filas = []
    for ax, n, salto in zip(ejes, (1024, 2048, 4096), (256, 512, 1024)):
        tiempos, f, Z = stft(x, FS_AUDIO, n, salto)
        malla = _dibujar_espectrograma(ax, tiempos, f, Z)
        ax.set(title=f"N={n}, H={salto}", ylim=(300, 1450), ylabel="Frecuencia [Hz]")
        perfil = abs(Z[:, np.argmin(abs(tiempos - 0.5))])
        picos = np.flatnonzero((perfil[1:-1] > perfil[:-2]) & (perfil[1:-1] >= perfil[2:])) + 1
        picos = picos[(f[picos] >= 430) & (f[picos] <= 465) & (perfil[picos] >= 0.5 * perfil.max())]
        filas.append(
            (
                n,
                salto,
                f[1] - f[0],
                1000 * n / FS_AUDIO,
                1000 * (tiempos[1] - tiempos[0]),
                100 * (1 - salto / n),
                len(picos),
                " ".join(f"{f[k]:.2f}" for k in picos),
            )
        )
    ejes[-1].set_xlabel("Centro de trama [s]")
    fig.colorbar(malla, ax=ejes, label="Magnitud [dB ref. máximo de cada panel]")
    fig.savefig(dir_salida / "fig11_audio_stft.png", dpi=120)
    _guardar_csv(
        dir_salida / "tabla_audio_stft.csv",
        [
            "n_fft",
            "salto",
            "delta_f_Hz",
            "ventana_ms",
            "salto_ms",
            "solapamiento_pct",
            "n_picos_430_465_Hz",
            "picos_430_465_Hz",
        ],
        filas,
    )


def _figuras_huella(dir_salida, consulta, fs, indice, inicio_real):
    t, f, Z = stft(preprocesar_audio(consulta, fs), FS_AUDIO)
    picos = detectar_picos(Z)
    huella = generar_huellas(picos)
    for pares, nombre, titulo in (
        ([], "fig12_audio_constelacion.png", "Constelación de la consulta"),
        (huella[:16], "fig13_audio_pares.png", "Primeros pares de la huella de la consulta"),
    ):
        fig = Figure(figsize=(9, 4.5), layout="constrained")
        ax = fig.subplots()
        malla = _dibujar_espectrograma(ax, t, f, Z)
        if picos:
            tramas, bins = zip(*picos)
            ax.scatter(t[list(tramas)], f[list(bins)], s=15, c="cyan", label="Picos")
        for (f1, f2, dt), ancla in pares:
            ax.plot([t[ancla], t[ancla + dt]], [f[f1], f[f2]], c="white", alpha=0.55, lw=0.8)
        ax.set(title=titulo, xlabel="Centro de trama [s]", ylabel="Frecuencia [Hz]", ylim=(0, 2200))
        if picos:
            ax.legend(loc="upper right")
        fig.colorbar(malla, ax=ax, label="Magnitud [dB ref. máximo]")
        fig.savefig(dir_salida / nombre, dpi=120)

    votos = votar_desfases(huella, indice)
    canciones = sorted({cancion for destinos in indice.values() for cancion, _ in destinos})
    fig = Figure(figsize=(9, 6), layout="constrained")
    ejes = fig.subplots(len(canciones), 1, sharex=True, sharey=True, squeeze=False).ravel()
    paso = SALTO_AUDIO / FS_AUDIO
    for ax, cancion in zip(ejes, canciones):
        conteos = {dt: n for (tema, dt), n in votos.items() if tema == cancion}
        ax.bar(
            [dt * paso for dt in conteos], list(conteos.values()), width=paso * 0.85, label=cancion
        )
        ax.axvline(inicio_real, color="tab:red", linestyle="--", label="Inicio real")
        ax.set_ylabel("Votos")
        ax.legend(loc="upper right", ncols=2)
    ejes[-1].set_xlabel("Desfase [s]")
    fig.suptitle("Votos por canción y desfase")
    fig.savefig(dir_salida / "fig14_audio_votos.png", dpi=120)


def experimento_reconocimiento(dir_salida):
    """Evalúa consultas sintéticas y guarda sus predicciones y errores individuales."""
    catalogo = generar_catalogo_sintetico()
    indice = construir_indice(catalogo)
    filas = []
    errores = []
    for j, (cancion, (audio, fs)) in enumerate(catalogo.items()):
        casos = [(0, 3, None), (2.529 + 0.117 * j, 3.5, None), (5.117 + 0.583 * j, 3.2, 15)]
        for k, (inicio, duracion, snr) in enumerate(casos):
            consulta, real = extraer_fragmento(audio, fs, inicio, duracion)
            if snr is not None:
                consulta = agregar_ruido_blanco(consulta, snr, semilla=51 + j)
            resultado = reconocer(consulta, fs, indice)
            predicha = resultado.cancion if resultado else None
            estimado = resultado.inicio_s if resultado else None
            votos = resultado.votos if resultado else 0
            correcto = predicha == cancion
            error_ms = 1000 * abs(estimado - real) if correcto else None
            filas.append(
                (cancion, predicha, real, estimado, duracion, snr, correcto, votos, error_ms)
            )
            if correcto:
                errores.append(error_ms)
            if j == 0 and k == 1:
                _figuras_huella(dir_salida, consulta, fs, indice, real)

    _guardar_csv(
        dir_salida / "tabla_audio_reconocimiento.csv",
        [
            "cancion_real",
            "cancion_predicha",
            "inicio_real_s",
            "inicio_estimado_s",
            "duracion_s",
            "snr_dB",
            "acierto",
            "votos",
            "error_abs_ms",
        ],
        filas,
    )
    print(f"Reconocimiento sintético: {len(errores)}/{len(filas)} consultas correctas.")
    if errores:
        print(f"Error absoluto medio: {np.mean(errores):.2f} ms. Máximo: {max(errores):.2f} ms.")


def experimentos_audio(dir_salida):
    """Ejecuta B1 a B5 con señales sintéticas y el flujo de integración de B7."""
    experimento_b1(dir_salida)
    experimento_b2(dir_salida)
    experimento_reconocimiento(dir_salida)
