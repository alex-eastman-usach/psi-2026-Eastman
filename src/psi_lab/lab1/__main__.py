"""Script principal del Laboratorio 1 (psi-lab1)"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1._benchmarks import mediana_tiempo, medir_transformadas
from psi_lab.lab1._resultados import amplitud_db, guardar_csv
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.convolucion import (
    _fft_radix2,
    convolucion_circular_fft,
    convolucion_directa,
    convolucion_fft,
)
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.datos import descargar_fma
from psi_lab.lab1.dft import espectro
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.evaluacion_audio import CANCIONES_EXTERNAS, evaluar_catalogo_audio
from psi_lab.lab1.experimentos_audio import experimentos_audio
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.experimentos_fir import experimento_tarea4_fir
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear

""" Devuelve la funcion cos(2*pi*f*t) para pasarla a muestrear()
    Entradas:
        f: frecuencia en Hz
    Salidas:
        funcion que recibe t (en s) y devuelve cos(2 pi f t)
"""
def crear_coseno(f):
    return lambda t: np.cos(2 * np.pi * f * t)

""" Tarea 1: tabla de frecuencias aparentes y grafico de aliasing
    Entradas:
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda tabla_aliasing.csv y fig1_aliasing_tiempo.png)
"""
# La tasa de muestreo fija la escala del eje temporal y de los bins.
def experimento_tarea1_aliasing(dir_salida):
    fs = 10.0
    # La duración en segundos determina la cantidad de muestras observadas.
    duracion = 2.0
    # Estos cuatro cosenos representan desplazamientos o reflejos del mismo alias a 3 Hz.
    frecuencias = [3.0, 7.0, 13.0, 23.0]

    # La tabla mantiene la relación entre los parámetros y las mediciones.
    filas = []
    print("\n--- Tarea 1: Muestreo y Aliasing (fs = 10 Hz) ---")
    # La salida de consola deja visible este dato durante una ejecución sin abrir los archivos.
    print("f real [Hz] | f predicha [Hz] | f medida [Hz]")

    # Esta señal de entrada es la referencia para calcular o comprobar la salida.
    for f in frecuencias:
        _, x = muestrear(crear_coseno(f), fs=fs, duracion=duracion)
        # Cada bin se vincula con una frecuencia física en Hz.
        freqs, amp = espectro(x, fs=fs)

        # Comparamos la predicción algebraica con el bin que domina tras muestrear.
        f_medida = float(freqs[np.argmax(amp)])
        f_pred = frecuencia_alias(f, fs)
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        filas.append([f, fs, f_pred, f_medida])
        print(f"{f} Hz -> predicha: {f_pred} Hz | medida: {f_medida} Hz")

    # Guardamos los valores del experimento para que se puedan revisar sin estimarlos desde la figura.
    guardar_csv(
        dir_salida / "tabla_aliasing.csv",
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        ["f_real_Hz", "fs_Hz", "f_alias_predicha_Hz", "f_espectro_medida_Hz"],
        filas,
    )

    # Muestreamos fino para dibujar las dos ondas entre las muestras compartidas
    t_fino, x1_fino = muestrear(crear_coseno(3.0), fs=1000.0, duracion=1.0)
    _, x2_fino = muestrear(crear_coseno(7.0), fs=1000.0, duracion=1.0)
    # Repetimos a 10 Hz para mostrar dónde coinciden las muestras de las dos curvas.
    t_disc, x1_disc = muestrear(crear_coseno(3.0), fs=fs, duracion=1.0)
    _, x2_disc = muestrear(crear_coseno(7.0), fs=fs, duracion=1.0)

    # Ponemos tiempo y espectro juntos para ver el mismo alias de dos formas
    fig = Figure(figsize=(8, 6))
    ax_t, ax_f = fig.subplots(2, 1)

    # Las ondas de 3 y 7 Hz comparten muestras a 10 Hz aunque las ondas continuas sean distintas.
    ax_t.plot(t_fino, x1_fino, label="Continua f1 = 3 Hz", lw=1.2)
    ax_t.plot(t_fino, x2_fino, "--", label="Continua f2 = 7 Hz", lw=1.0)
    # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
    ax_t.plot(t_disc, x1_disc, "ro", label="Muestras a fs = 10 Hz")
    ax_t.set(
        xlabel="t [s]", 
        ylabel="x(t)", 
        title="Aliasing en el tiempo (3 Hz y 7 Hz a fs = 10 Hz)",
    )
    # La grilla ayuda a leer valores y la leyenda distingue las series superpuestas.
    ax_t.grid(True)
    ax_t.legend()

    # Conservamos ambas mediciones para comprobar que la ambigüedad también se ve en frecuencia.
    freqs1, amp1 = espectro(x1_disc, fs=fs)
    freqs2, amp2 = espectro(x2_disc, fs=fs)
    # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
    ax_f.plot(freqs1, amp1, "o-", label="Espectro f1 = 3 Hz")
    ax_f.plot(freqs2, amp2, "x--", label="Espectro f2 = 7 Hz")
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_f.set(xlabel="f [Hz]", ylabel="|X(f)|", title="Espectro de amplitud (ambas caen en 3 Hz)")
    ax_f.grid(True)
    # La leyenda o la escala identifica las series y valores representados en el gráfico.
    ax_f.legend()

    fig.tight_layout()
    fig.savefig(dir_salida / "fig1_aliasing_tiempo.png", dpi=120)

""" Tarea 2: tiempos de DFT vs FFT, resolucion, relleno con ceros y ventanas
    Entradas:
        dir_salida: carpeta de salida (Path)
        fft_referencia: FFT con que se compara la DFT
        nombre_fft: nombre de esa FFT en la tabla de tiempos
    Salidas:
        ninguna (guarda tabla_tiempos_dft.csv y las figuras 2 a 5)
"""
def experimento_tarea2_dft(dir_salida, fft_referencia=_fft_radix2, nombre_fft="fft_propia"):
    rng = np.random.default_rng(0)

    # Usamos potencias de dos para incluir los tamanos que admite radix 2
    tamanos_n = [2**p for p in range(4, 13)]
    tiempos_dft = []
    # Los tiempos, el relleno y la fuga se miden por separado para aislar cada efecto.
    tiempos_fft = []

    for n in tamanos_n:
        x = rng.normal(size=n)
        # Ambos algoritmos se miden sobre exactamente la misma señal para cada tamaño.
        td, tf = medir_transformadas(x, fft_referencia)
        tiempos_dft.append(td)
        # Estos valores se usan juntos en el flujo de la ejecución reproducible del laboratorio.
        tiempos_fft.append(tf)

    # El archivo tabla_tiempos_dft.csv conserva los datos que sustentan esta comparación.
    guardar_csv(
        dir_salida / "tabla_tiempos_dft.csv",
        ["n", "dft_mediana_s", f"{nombre_fft}_mediana_s"],
        zip(tamanos_n, tiempos_dft, tiempos_fft),
    )

    # Ajustamos los tamanos mayores para reducir el peso del costo fijo
    eje_log = np.log10(tamanos_n[3:])
    pendiente_dft, _ = np.polyfit(eje_log, np.log10(tiempos_dft[3:]), 1)
    pendiente_fft, _ = np.polyfit(eje_log, np.log10(tiempos_fft[3:]), 1)
    print("\n--- Tarea 2: Pendientes en escala log-log ---")
    # La salida de consola deja visible este dato durante una ejecución sin abrir los archivos.
    print(f"Pendiente DFT directa: {pendiente_dft:.2f} | Pendiente FFT: {pendiente_fft:.2f}")

    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig_t = Figure(figsize=(8, 5))
    ax_t = fig_t.subplots(1, 1)
    # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
    ax_t.loglog(tamanos_n, tiempos_dft, "o-", label=f"dft propia (pendiente = {pendiente_dft:.2f})")
    ax_t.loglog(tamanos_n, tiempos_fft, "s-", label=f"{nombre_fft} (pendiente = {pendiente_fft:.2f})")
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_t.set(
        xlabel="N", 
        ylabel="Tiempo [s]", 
        title="Tiempo de ejecucion: DFT O(N^2) vs FFT O(N log N)",
    )
    ax_t.grid(True)
    # La leyenda o la escala identifica las series y valores representados en el gráfico.
    ax_t.legend()
    fig_t.tight_layout()
    # El archivo de salida se usa en el informe; ajustamos la figura antes de exportarla cuando corresponde.
    fig_t.savefig(dir_salida / "fig2_complejidad_dft.png", dpi=120)

    # Cambiamos la duracion para ver cuando aparece un valle entre los tonos
    fs = 1000.0
    # Mantener fs y los tonos fijos aísla cómo la duración afecta la separación de picos.
    duraciones = [0.25, 0.5, 1.0, 2.0]
    # Tomamos prefijos del mismo registro para que solo cambie el tiempo de observacion
    _, registro = muestrear(
        lambda t: np.cos(2 * np.pi * 50.0 * t) + np.cos(2 * np.pi * 52.0 * t),
        # La tasa de muestreo fija la escala del eje temporal y de los bins.
        fs=fs,
        duracion=max(duraciones),
    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    )
    fig_res = Figure(figsize=(8, 6))
    # La distribución de los ejes permite comparar las mediciones dentro de la misma figura.
    axes = fig_res.subplots(2, 2).ravel()

    # Esta señal de entrada es la referencia para calcular o comprobar la salida.
    for ax, dur in zip(axes, duraciones):
        x = registro[:round(fs * dur)]
        # Cada bin se vincula con una frecuencia física en Hz.
        freqs, amp = espectro(x, fs=fs, ventana="rect")
        ax.plot(freqs, amp, "o-", ms=3, lw=1.0)
        # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
        ax.set_xlim(40, 62)
        ax.set(xlabel="f [Hz]", ylabel="|X(f)|", title=f"T = {dur} s (df = {1 / dur:.1f} Hz)")
        # La grilla ayuda a leer valores y la leyenda distingue las series superpuestas.
        ax.grid(True)

    fig_res.tight_layout()
    fig_res.savefig(dir_salida / "fig3_resolucion_espectral.png", dpi=120)

    # Agregamos ceros al mismo registro para aislar el efecto sobre la grilla
    x_corto = registro[:round(fs * duraciones[0])]
    freqs_sin, amp_sin = espectro(x_corto, fs=fs, ventana="rect", nfft=None)
    # El cálculo usa los mismos datos y convenciones que el resto de la ejecución reproducible del laboratorio.
    freqs_pad, amp_pad = espectro(x_corto, fs=fs, ventana="rect", nfft=8 * x_corto.size)

    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig_pad = Figure(figsize=(8, 5))
    ax_p = fig_pad.subplots(1, 1)
    # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
    ax_p.plot(freqs_pad, amp_pad, "-", label="Con relleno de ceros (nfft = 8N)")
    ax_p.plot(freqs_sin, amp_sin, "ro", label="Sin relleno (nfft = N)")
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_p.set_xlim(35, 65)
    ax_p.set(xlabel="f [Hz]", ylabel="|X(f)|", title="Relleno con ceros en T = 0.25 s")
    # La grilla ayuda a leer valores y la leyenda distingue las series superpuestas.
    ax_p.grid(True)
    ax_p.legend()
    # Exportamos fig4_relleno_ceros.png para insertarla junto a la medición en el informe.
    fig_pad.tight_layout()
    fig_pad.savefig(dir_salida / "fig4_relleno_ceros.png", dpi=120)

    # Cortamos el tono fuerte a mitad de ciclo para provocar fuga y ver
    # si la ventana deja distinguir el tono debil
    _, x_fuga = muestrear(
        lambda t: np.cos(2 * np.pi * 50.0 * t) + 1e-3 * np.cos(2 * np.pi * 80.0 * t),
        # La tasa de muestreo fija la escala del eje temporal y de los bins.
        fs=fs,
        duracion=0.51,
    )
    # Los dos espectros usan la misma grilla para que la diferencia provenga de la ventana.
    f_rect, a_rect = espectro(x_fuga, fs=fs, ventana="rect", nfft=2048)
    f_hann, a_hann = espectro(x_fuga, fs=fs, ventana="hann", nfft=2048)

    db_rect = amplitud_db(a_rect)
    db_hann = amplitud_db(a_hann)

    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig_fuga = Figure(figsize=(8, 5))
    ax_f = fig_fuga.subplots(1, 1)
    # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
    ax_f.plot(f_rect, db_rect, label="Ventana rectangular", lw=1.0)
    ax_f.plot(f_hann, db_hann, label="Ventana Hann", lw=1.2)
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_f.set_xlim(20, 120)
    ax_f.set_ylim(-110, 5)
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_f.set(xlabel="f [Hz]", ylabel="Amplitud [dB re 1]", title="Fuga: rectangular vs Hann")
    ax_f.grid(True)
    # La leyenda o la escala identifica las series y valores representados en el gráfico.
    ax_f.legend()
    fig_fuga.tight_layout()
    # Exportamos fig5_fuga_y_ventanas.png para insertarla junto a la medición en el informe.
    fig_fuga.savefig(dir_salida / "fig5_fuga_y_ventanas.png", dpi=120)

""" Tarea 3: convolucion circular vs lineal y comparacion de tiempos
    Entradas:
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda tabla_tiempos_convolucion.csv y las figuras 6 y 7)
"""
def experimento_tarea3_convolucion(dir_salida):
    # Dejamos una cola fuera del periodo para que se vea como vuelve al principio
    x = np.zeros(64)
    x[:60] = 1.0
    # La cola de esta respuesta atraviesa el fin del período y revela el plegado circular.
    h = 0.85 ** np.arange(25)

    y_lineal = convolucion_fft(x, h)
    y_circ = convolucion_circular_fft(x, h)

    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig_c = Figure(figsize=(8, 5))
    ax_c = fig_c.subplots(1, 1)
    # La cola que excede el período vuelve al inicio en la convolución circular.
    ax_c.plot(y_lineal, "o-", ms=3, label="Convolucion lineal (con relleno de ceros)")
    ax_c.plot(y_circ, "r--", label=f"Convolución circular (período {y_circ.size})")
    # Sombreamos los indices que reciben la cola plegada: de 0 a L - M - 1
    ax_c.axvspan(0, y_lineal.size - y_circ.size - 1, color="0.8", alpha=0.35)
    ax_c.set(xlabel="Muestra n", ylabel="y[n]", title="Convolución lineal y circular")
    # La grilla ayuda a leer valores y la leyenda distingue las series superpuestas.
    ax_c.grid(True)
    ax_c.legend()
    # Exportamos fig6_convolucion_circular_vs_lineal.png para insertarla junto a la medición en el informe.
    fig_c.tight_layout()
    fig_c.savefig(dir_salida / "fig6_convolucion_circular_vs_lineal.png", dpi=120)

    # Fijamos el largo de la entrada para comparar solo el efecto del filtro
    rng = np.random.default_rng(0)
    x_larga = rng.normal(size=4096)
    # Estos valores se usan juntos en el flujo de la ejecución reproducible del laboratorio.
    largos_h = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    t_directa = []
    # Estos valores se usan juntos en el flujo de la ejecución reproducible del laboratorio.
    t_fft = []

    # La salida de consola deja visible este dato durante una ejecución sin abrir los archivos.
    print("\n--- Tarea 3: Tiempos de convolucion (N_x = 4096) ---")
    for largo in largos_h:
        # La entrada generada permite repetir el experimento sin depender de un archivo externo.
        h_filtro = rng.normal(size=largo)

        td = mediana_tiempo(convolucion_directa, x_larga, h_filtro)
        t_directa.append(td)

        tf = mediana_tiempo(convolucion_fft, x_larga, h_filtro)
        t_fft.append(tf)

        print(f"Largo h = {largo} -> Directa: {td * 1000:.2f} ms | FFT: {tf * 1000:.2f} ms")

    # El else del for corre solo si no hubo break, o sea, si la FFT nunca gano
    for largo, td, tf in zip(largos_h, t_directa, t_fft):
        # Buscamos el primer cruce medido, que puede variar según la máquina.
        if tf < td:
            print(f"Primer largo medido donde gana la FFT: {largo} coeficientes")
            # Este caso usa datos o condiciones distintos a los de la rama anterior.
            break
    else:
        # La salida de consola deja visible este dato durante una ejecución sin abrir los archivos.
        print("La FFT no fue mas rapida en los largos medidos")

    # El archivo tabla_tiempos_convolucion.csv conserva los datos que sustentan esta comparación.
    guardar_csv(
        dir_salida / "tabla_tiempos_convolucion.csv",
        ["n_x", "n_h", "directa_mediana_s", "fft_propia_mediana_s"],
        ((x_larga.size, h, td, tf) for h, td, tf in zip(largos_h, t_directa, t_fft)),
    )

    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig_tc = Figure(figsize=(8, 5))
    ax_tc = fig_tc.subplots(1, 1)
    # La curva o sus marcadores vinculan cada punto calculado con la comparación que muestra el panel.
    ax_tc.loglog(largos_h, t_directa, "o-", label="convolucion_directa")
    ax_tc.loglog(largos_h, t_fft, "s-", label="convolucion_fft")
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_tc.set(
        xlabel="Largo del filtro N_h", 
        ylabel="Tiempo [s]", 
        title="Tiempos: Convolucion directa vs FFT",
    )
    ax_tc.grid(True)
    # La leyenda o la escala identifica las series y valores representados en el gráfico.
    ax_tc.legend()
    fig_tc.tight_layout()
    # Exportamos fig7_tiempos_convolucion.png para insertarla junto a la medición en el informe.
    fig_tc.savefig(dir_salida / "fig7_tiempos_convolucion.png", dpi=120)

""" Lee los argumentos de la consola y genera todas las figuras y tablas
    Entradas:
        argv: lista de argumentos; None usa los de la consola
        fft_referencia: FFT con que se compara la DFT en la Tarea 2.2
        nombre_fft: nombre de esa FFT en la tabla de tiempos
    Salidas:
        0 si todo termina bien
"""
def main(argv=None, *, fft_referencia=_fft_radix2, nombre_fft="fft_propia"):
    # benchmark_referencia.py llama a main con np.fft.fft para la comparacion de la Tarea 2.2
    parser = argparse.ArgumentParser(
        prog="psi-lab1",
        description="Genera los resultados de la parte común y del caso de audio.",
    )
    # La opción expone al ejecutar el laboratorio un parámetro que también se puede fijar en código.
    parser.add_argument("-o", "--salida", default="out/lab1", help="Carpeta de salida")
    parser.add_argument("--catalogo-audio", type=Path, help="Carpeta con música para evaluar B6")
    # La opción expone al ejecutar el laboratorio un parámetro que también se puede fijar en código.
    parser.add_argument(
        "--descargar-musica",
        action="store_true",
        help="Descarga canciones de fma_small en --catalogo-audio si todavía no están",
    # La opción expone al ejecutar el laboratorio un parámetro que también se puede fijar en código.
    )
    parser.add_argument("--cantidad-canciones", type=int, default=30, help="Tamaño del catálogo B6")
    # La opción expone al ejecutar el laboratorio un parámetro que también se puede fijar en código.
    parser.add_argument("--consultas-por-cancion", type=int, default=3, help="Consultas por duración")
    parser.add_argument("--semilla-audio", type=int, default=2026, help="Semilla de la evaluación B6")
    # Estos valores se usan juntos en el flujo de la ejecución reproducible del laboratorio.
    args = parser.parse_args(argv)

    dir_salida = Path(args.salida)
    # La descarga requiere un destino explícito para dejar las pistas reutilizables.
    if args.descargar_musica and args.catalogo_audio is None:
        parser.error("--descargar-musica requiere --catalogo-audio")
    # Corremos B6 primero para fallar de inmediato si falta la musica o FFmpeg
    if args.catalogo_audio is not None:
        try:
            # Esta condición decide si se puede continuar por el camino habitual de la ejecución reproducible del laboratorio.
            if args.descargar_musica:
                # Bajamos canciones extra para usarlas como consultas fuera del catalogo
                descargar_fma(
                    args.catalogo_audio,
                    # Descargamos pistas adicionales para construir el grupo externo de B6.
                    cantidad=args.cantidad_canciones + CANCIONES_EXTERNAS,
                    semilla=args.semilla_audio,
                )
            evaluar_catalogo_audio(
                args.catalogo_audio,
                dir_salida,
                cantidad=args.cantidad_canciones,
                consultas_por_cancion=args.consultas_por_cancion,
                # La semilla permite repetir la selección o el ruido con los mismos parámetros.
                semilla=args.semilla_audio,
            )
        # Los errores de entrada o de audio se presentan como mensajes normales de la CLI.
        except (ValueError, RuntimeError, OSError) as error:
            parser.error(str(error))

    dir_salida.mkdir(parents=True, exist_ok=True)

    # El cálculo usa los mismos datos y convenciones que el resto de la ejecución reproducible del laboratorio.
    experimento_tarea1_aliasing(dir_salida)
    experimento_tarea2_dft(dir_salida, fft_referencia, nombre_fft)
    # Estos valores se usan juntos en el flujo de la ejecución reproducible del laboratorio.
    experimento_tarea3_convolucion(dir_salida)
    experimento_tarea4_fir(dir_salida)
    # Estos valores se usan juntos en el flujo de la ejecución reproducible del laboratorio.
    experimentos_audio(dir_salida)

    print("Resultados guardados en", dir_salida)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
