"""Experimentos con señales sintéticas para el caso aplicado de audio."""

import numpy as np
from matplotlib.figure import Figure

# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1._resultados import amplitud_db, guardar_csv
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
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.datos import agregar_ruido_blanco, extraer_fragmento, generar_catalogo_sintetico
from psi_lab.lab1.dft import _amplitud_unilateral
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.filtros import respuesta_frecuencia
from psi_lab.lab1.muestreo import frecuencia_alias

""" Mide la amplitud de cada frecuencia en el segundo central de x
    Entradas:
        x: señal 1D de al menos 1,5 s
        fs: frecuencia de muestreo en Hz, entera
    Salidas:
        f: frecuencias en Hz, separadas 1 Hz
        amp: amplitud de cada frecuencia
"""
def _espectro_estacionario(x, fs):
    # El segundo central deja fuera los extremos y contiene ciclos enteros de ambos tonos.
    inicio = fs // 2
    # Una trama de fs muestras deja bins de 1 Hz: el tono de 1000 Hz cae en el bin 1000
    _, f, Z = stft(x[inicio : inicio + fs], fs, n_fft=fs, ventana="rect")
    return f, _amplitud_unilateral(Z[:, 0], fs, fs)

""" Compara el plegado con y sin el pasabajos propio
    Entradas:
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda fig10, tabla_audio_aliasing.csv y tabla_audio_fir.csv)
"""
# La tasa de muestreo fija la escala del eje temporal y de los bins.
def experimento_b1(dir_salida):
    fs = 44100
    # El eje temporal expresa cada muestra en segundos.
    t = np.arange(2 * fs) / fs
    # El tono de 1 kHz debe pasar. El de 7 kHz supera el nuevo Nyquist y se puede plegar.
    x = np.cos(2 * np.pi * 1000 * t) + np.cos(2 * np.pi * 7000 * t)
    # Contrastamos la referencia con dos diezmados que solo difieren en el FIR antialias.
    auxiliares = (
        (x, fs, "Original"),
        (x[::4], FS_AUDIO, "Diezmado sin FIR"),
        (remuestrear_audio(x, fs), FS_AUDIO, "Diezmado con FIR"),
    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    )
    fig = Figure(figsize=(9, 7), layout="constrained")
    # La distribución de los ejes permite comparar las mediciones dentro de la misma figura.
    mediciones = []
    for ax, (senal, tasa, titulo) in zip(fig.subplots(3, 1), auxiliares):
        # La grilla de frecuencias traduce posiciones del espectro a Hz.
        f, amp = _espectro_estacionario(senal, tasa)
        mediciones.append(amp)
        # El tono que supera Nyquist sirve para medir el efecto del FIR antes de diezmar.
        ax.plot(f, amplitud_db(amp), lw=0.9)
        ax.set(
            title=titulo,
            xlim=(0, min(8000, tasa / 2)),
            ylim=(-100, 5),
            xlabel="Frecuencia [Hz]",
            ylabel="Amplitud [dB ref. 1]",
        )
        # La grilla ayuda a leer valores y la leyenda distingue las series superpuestas.
        ax.grid(alpha=0.3)
    fig.savefig(dir_salida / "fig10_audio_aliasing.png", dpi=120)

    # La tabla mantiene la relación entre los parámetros y las mediciones.
    original, sin_fir, con_fir = mediciones
    filas = []
    # Cada vuelta procesa una entrada o condición de las mediciones y figuras del caso de audio con los mismos criterios.
    for tono in (1000, 7000):
        # Con un segundo por FFT, el índice entero también es la frecuencia en Hz.
        aparente = int(frecuencia_alias(tono, FS_AUDIO))
        # La diferencia de amplitudes en dB mide cuánto baja el pico con el filtro.
        atenuacion = amplitud_db(sin_fir[aparente]) - amplitud_db(con_fir[aparente])
        filas.append(
            (tono, aparente, original[tono], sin_fir[aparente], con_fir[aparente], atenuacion)
        )
    # Guardamos los valores del experimento para que se puedan revisar sin estimarlos desde la figura.
    guardar_csv(
        dir_salida / "tabla_audio_aliasing.csv",
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        ["tono_Hz", "aparente_Hz", "amp_original", "amp_sin_fir", "amp_con_fir", "atenuacion_dB"],
        filas,
    )

    # La tabla mantiene la relación entre los parámetros y las mediciones.
    filas = []
    for origen in (22050, 44100, 48000):
        # Estos coeficientes describen la respuesta al impulso del FIR.
        h = _filtro_antialias(origen, FS_AUDIO)
        f, H = respuesta_frecuencia(h, origen, n=32769)
        # Estos valores se usan juntos en el flujo de las mediciones y figuras del caso de audio.
        magnitud = abs(H)
        # Medimos el peor error en paso y el peor rechazo a partir del nuevo Nyquist.
        paso = np.max(abs(amplitud_db(magnitud[f <= 4300])))
        rechazo = -amplitud_db(magnitud[f >= FS_AUDIO / 2].max())
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        filas.append((origen, FS_AUDIO, h.size, 4800, paso, rechazo))
    guardar_csv(
        # Damos a esta tabla un archivo propio para poder cruzarla con el resultado correspondiente.
        dir_salida / "tabla_audio_fir.csv",
        [
            "fs_origen_Hz",
            "fs_destino_Hz",
            "n_coef",
            "corte_Hz",
            "desviacion_max_0_4300_dB",
            "atenuacion_min_desde_nyquist_dB",
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        ],
        filas,
    )

""" Dibuja la magnitud de Z en dB respecto de su maximo
    Entradas:
        ax: eje de matplotlib
        t: tiempos de stft
        f: frecuencias de stft
        Z: matriz de stft
    Salidas:
        la malla de pcolormesh, para dibujar la barra de colores
"""
def _dibujar_espectrograma(ax, t, f, Z):
    mag = abs(Z)
    # Referimos cada panel a su propio máximo para reconocer su patrón aunque cambie la escala.
    db = amplitud_db(mag / max(mag.max(), 1e-12))
    return ax.pcolormesh(t, f, db, shading="auto", vmin=-55, vmax=0, cmap="magma")

""" Compara tres ventanas temporales conservando el 75 % de solapamiento
    Entradas:
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda fig11_audio_stft.png y tabla_audio_stft.csv)
"""
def experimento_b2(dir_salida):
    t = np.arange(3 * FS_AUDIO) / FS_AUDIO
    # Los tonos iniciales cercanos muestran resolución en frecuencia; los saltos posteriores, en tiempo.
    dos_tonos = np.cos(2 * np.pi * 440 * t) + np.cos(2 * np.pi * 455 * t)
    # Primer segundo con 440 y 455 Hz; despues 750 y 1200 Hz para ver los cambios en el tiempo
    x = np.where(t < 1, dos_tonos, np.cos(2 * np.pi * np.where(t < 2, 750, 1200) * t))
    fig = Figure(figsize=(9, 8), layout="constrained")
    # La tabla mantiene la relación entre los parámetros y las mediciones.
    ejes = fig.subplots(3, 1, sharex=True, sharey=True)
    filas = []
    # Al escalar juntos ventana y salto, conservamos la proporción de solapamiento.
    for ax, n, salto in zip(ejes, (1024, 2048, 4096), (256, 512, 1024)):
        tiempos, f, Z = stft(x, FS_AUDIO, n, salto)
        # Las ventanas largas separan mejor los tonos cercanos, con una localización temporal más gruesa.
        malla = _dibujar_espectrograma(ax, tiempos, f, Z)
        ax.set(title=f"N={n}, H={salto}", ylim=(300, 1450), ylabel="Frecuencia [Hz]")
        # Contamos maximos locales en la trama mas cercana a 0,5 s (zona de los dos tonos)
        perfil = abs(Z[:, np.argmin(abs(tiempos - 0.5))])
        picos = np.flatnonzero((perfil[1:-1] > perfil[:-2]) & (perfil[1:-1] >= perfil[2:])) + 1
        # Restringimos la comparación a candidatos destacados en la banda de los 440 y 455 Hz.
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
    # La leyenda o la escala identifica las series y valores representados en el gráfico.
    fig.colorbar(malla, ax=ejes, label="Magnitud [dB ref. máximo de cada panel]")
    fig.savefig(dir_salida / "fig11_audio_stft.png", dpi=120)
    # El archivo tabla_audio_stft.csv conserva los datos que sustentan esta comparación.
    guardar_csv(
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
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        filas,
    )

""" Dibuja la constelacion, los pares y los votos de una consulta
    Entradas:
        dir_salida: carpeta de salida (Path)
        consulta: audio de la consulta
        fs: frecuencia de muestreo de la consulta en Hz
        indice: diccionario de construir_indice
        inicio_real: inicio real de la consulta en s
    Salidas:
        ninguna (guarda las figuras 12, 13 y 14)
"""
# Aislamos esta parte de las mediciones y figuras del caso de audio para poder usarla y comprobarla por separado.
def _figuras_huella(dir_salida, consulta, fs, indice, inicio_real):
    t, f, Z = stft(preprocesar_audio(consulta, fs), FS_AUDIO)
    # Los máximos locales conservan los puntos destacados del espectrograma.
    picos = detectar_picos(Z)
    # Las parejas de picos son la evidencia que después se busca en el índice.
    huella = generar_huellas(picos)
    # B3 (fig12): constelacion de picos; B4 (fig13): pares ancla-objetivo de la huella
    for pares, nombre, titulo in (
        ([], "fig12_audio_constelacion.png", "Constelación de la consulta"),
        (huella[:16], "fig13_audio_pares.png", "Primeros pares de la huella de la consulta"),
    ):
        # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
        fig = Figure(figsize=(9, 4.5), layout="constrained")
        ax = fig.subplots()
        # Esta condición decide si se puede continuar por el camino habitual de las mediciones y figuras del caso de audio.
        malla = _dibujar_espectrograma(ax, t, f, Z)
        if picos:
            # Las figuras conectan el espectrograma, los pares de picos y los votos por desfase.
            tramas, bins = zip(*picos)
            ax.scatter(t[list(tramas)], f[list(bins)], s=15, c="cyan", label="Picos")
        # La arista muestra el ancla y el objetivo a partir del salto que conserva el hash.
        for (f1, f2, dt), ancla in pares:
            ax.plot([t[ancla], t[ancla + dt]], [f[f1], f[f2]], c="white", alpha=0.55, lw=0.8)
        # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
        ax.set(title=titulo, xlabel="Centro de trama [s]", ylabel="Frecuencia [Hz]", ylim=(0, 2200))
        if picos:
            # La leyenda o la escala identifica las series y valores representados en el gráfico.
            ax.legend(loc="upper right")
        fig.colorbar(malla, ax=ax, label="Magnitud [dB ref. máximo]")
        # El archivo de salida se usa en el informe; ajustamos la figura antes de exportarla cuando corresponde.
        fig.savefig(dir_salida / nombre, dpi=120)
    
    # B5 (fig14): histograma de votos por desfase de cada cancion
    votos = votar_desfases(huella, indice)
    canciones = sorted({cancion for destinos in indice.values() for cancion, _ in destinos})
    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig = Figure(figsize=(9, 6), layout="constrained")
    ejes = fig.subplots(len(canciones), 1, sharex=True, sharey=True, squeeze=False).ravel()
    # Cada desfase discreto se puede ubicar en segundos en el histograma.
    paso = SALTO_AUDIO / FS_AUDIO
    for ax, cancion in zip(ejes, canciones):
        # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
        conteos = {dt: n for (tema, dt), n in votos.items() if tema == cancion}
        ax.bar(
            [dt * paso for dt in conteos], list(conteos.values()), width=paso * 0.85, label=cancion
        )
        # Marcamos el inicio real para comparar el error temporal con el pico de votos.
        ax.axvline(inicio_real, color="tab:red", linestyle="--", label="Inicio real")
        ax.set_ylabel("Votos")
        # La leyenda o la escala identifica las series y valores representados en el gráfico.
        ax.legend(loc="upper right", ncols=2)
    ejes[-1].set_xlabel("Desfase [s]")
    # Exportamos fig14_audio_votos.png para insertarla junto a la medición en el informe.
    fig.suptitle("Votos por canción y desfase")
    fig.savefig(dir_salida / "fig14_audio_votos.png", dpi=120)

""" Evalua consultas sinteticas y guarda sus predicciones y errores individuales
    Entradas:
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda tabla_audio_reconocimiento.csv y escribe el resumen en consola)
"""
# El catálogo separa las canciones conocidas de las consultas externas.
def experimento_reconocimiento(dir_salida):
    catalogo = generar_catalogo_sintetico()
    # El índice vincula cada hash con canciones y posiciones de ancla.
    indice = construir_indice(catalogo)
    filas = []
    # Cada vuelta procesa una entrada o condición de las mediciones y figuras del caso de audio con los mismos criterios.
    errores = []
    for j, (cancion, (audio, fs)) in enumerate(catalogo.items()):
        # Tres consultas por cancion: desde el inicio, desplazada y desplazada con ruido a 15 dB
        casos = [(0, 3, None), (2.529 + 0.117 * j, 3.5, None), (5.117 + 0.583 * j, 3.2, 15)]
        for k, (inicio, duracion, snr) in enumerate(casos):
            # El fragmento de consulta conserva una referencia para evaluar identidad y tiempo.
            consulta, real = extraer_fragmento(audio, fs, inicio, duracion)
            if snr is not None:
                # El fragmento de consulta conserva una referencia para evaluar identidad y tiempo.
                consulta = agregar_ruido_blanco(consulta, snr, semilla=51 + j)
            resultado = reconocer(consulta, fs, indice)
            # La posición estimada se compara en segundos con el inicio conocido.
            predicha = resultado.cancion if resultado else None
            estimado = resultado.inicio_s if resultado else None
            # Las consultas sintéticas conservan un inicio conocido para evaluar la localización.
            votos = resultado.votos if resultado else 0
            correcto = predicha == cancion
            # El error temporal solo se calcula para la canción correcta, donde ambos orígenes coinciden.
            error_ms = 1000 * abs(estimado - real) if correcto else None
            filas.append(
                (cancion, predicha, real, estimado, duracion, snr, correcto, votos, error_ms)
            )
            # Esta condición decide si se puede continuar por el camino habitual de las mediciones y figuras del caso de audio.
            if correcto:
                errores.append(error_ms)
            # Las figuras de B3 a B5 salen de la segunda consulta de la primera cancion
            if j == 0 and k == 1:
                _figuras_huella(dir_salida, consulta, fs, indice, real)

    # El archivo tabla_audio_reconocimiento.csv conserva los datos que sustentan esta comparación.
    guardar_csv(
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
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        ],
        filas,
    )
    print(f"Reconocimiento sintético: {len(errores)}/{len(filas)} consultas correctas.")
    # Esta condición decide si se puede continuar por el camino habitual de las mediciones y figuras del caso de audio.
    if errores:
        print(f"Error absoluto medio: {np.mean(errores):.2f} ms. Máximo: {max(errores):.2f} ms.")

""" Ejecuta B1 a B5 con señales sinteticas y el flujo de integracion de B7
    Entradas:
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda las figuras 10 a 14 y sus tablas)
"""
def experimentos_audio(dir_salida):
    # B6 (musica real) no esta aqui: es evaluar_catalogo_audio, de evaluacion_audio.py
    # B1 (fig10): plegado con y sin el pasabajos anti-aliasing
    experimento_b1(dir_salida)
    # B2 (fig11): espectrograma con tres pares de N y H
    experimento_b2(dir_salida)
    # B7: canciones sinteticas desplazadas; de paso dibuja B3, B4 y B5 (fig12 a fig14)
    experimento_reconocimiento(dir_salida)
