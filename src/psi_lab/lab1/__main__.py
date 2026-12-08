"""Script principal del Laboratorio 1 (psi-lab1)"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from psi_lab.lab1._benchmarks import mediana_tiempo, medir_transformadas
from psi_lab.lab1._resultados import amplitud_db, guardar_csv
from psi_lab.lab1.convolucion import (
    _fft_radix2,
    convolucion_circular_fft,
    convolucion_directa,
    convolucion_fft,
)
from psi_lab.lab1.datos import descargar_fma
from psi_lab.lab1.dft import espectro
from psi_lab.lab1.evaluacion_audio import CANCIONES_EXTERNAS, evaluar_catalogo_audio
from psi_lab.lab1.experimentos_audio import experimentos_audio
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
def experimento_tarea1_aliasing(dir_salida):
    fs = 10.0
    duracion = 2.0
    frecuencias = [3.0, 7.0, 13.0, 23.0]

    filas = []
    print("\n--- Tarea 1: Muestreo y Aliasing (fs = 10 Hz) ---")
    print("f real [Hz] | f predicha [Hz] | f medida [Hz]")

    for f in frecuencias:
        _, x = muestrear(crear_coseno(f), fs=fs, duracion=duracion)
        freqs, amp = espectro(x, fs=fs)

        f_medida = float(freqs[np.argmax(amp)])
        f_pred = frecuencia_alias(f, fs)
        filas.append([f, fs, f_pred, f_medida])
        print(f"{f} Hz -> predicha: {f_pred} Hz | medida: {f_medida} Hz")

    guardar_csv(
        dir_salida / "tabla_aliasing.csv",
        ["f_real_Hz", "fs_Hz", "f_alias_predicha_Hz", "f_espectro_medida_Hz"],
        filas,
    )

    # Muestreamos fino para dibujar las dos ondas entre las muestras compartidas
    t_fino, x1_fino = muestrear(crear_coseno(3.0), fs=1000.0, duracion=1.0)
    _, x2_fino = muestrear(crear_coseno(7.0), fs=1000.0, duracion=1.0)
    t_disc, x1_disc = muestrear(crear_coseno(3.0), fs=fs, duracion=1.0)
    _, x2_disc = muestrear(crear_coseno(7.0), fs=fs, duracion=1.0)

    # Ponemos tiempo y espectro juntos para ver el mismo alias de dos formas
    fig = Figure(figsize=(8, 6))
    ax_t, ax_f = fig.subplots(2, 1)

    ax_t.plot(t_fino, x1_fino, label="Continua f1 = 3 Hz", lw=1.2)
    ax_t.plot(t_fino, x2_fino, "--", label="Continua f2 = 7 Hz", lw=1.0)
    ax_t.plot(t_disc, x1_disc, "ro", label="Muestras a fs = 10 Hz")
    ax_t.set(
        xlabel="t [s]", 
        ylabel="x(t)", 
        title="Aliasing en el tiempo (3 Hz y 7 Hz a fs = 10 Hz)",
    )
    ax_t.grid(True)
    ax_t.legend()

    freqs1, amp1 = espectro(x1_disc, fs=fs)
    freqs2, amp2 = espectro(x2_disc, fs=fs)
    ax_f.plot(freqs1, amp1, "o-", label="Espectro f1 = 3 Hz")
    ax_f.plot(freqs2, amp2, "x--", label="Espectro f2 = 7 Hz")
    ax_f.set(xlabel="f [Hz]", ylabel="|X(f)|", title="Espectro de amplitud (ambas caen en 3 Hz)")
    ax_f.grid(True)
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
    tiempos_fft = []

    for n in tamanos_n:
        x = rng.normal(size=n)
        td, tf = medir_transformadas(x, fft_referencia)
        tiempos_dft.append(td)
        tiempos_fft.append(tf)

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
    print(f"Pendiente DFT directa: {pendiente_dft:.2f} | Pendiente FFT: {pendiente_fft:.2f}")

    fig_t = Figure(figsize=(8, 5))
    ax_t = fig_t.subplots(1, 1)
    ax_t.loglog(tamanos_n, tiempos_dft, "o-", label=f"dft propia (pendiente = {pendiente_dft:.2f})")
    ax_t.loglog(tamanos_n, tiempos_fft, "s-", label=f"{nombre_fft} (pendiente = {pendiente_fft:.2f})")
    ax_t.set(
        xlabel="N", 
        ylabel="Tiempo [s]", 
        title="Tiempo de ejecucion: DFT O(N^2) vs FFT O(N log N)",
    )
    ax_t.grid(True)
    ax_t.legend()
    fig_t.tight_layout()
    fig_t.savefig(dir_salida / "fig2_complejidad_dft.png", dpi=120)

    # Cambiamos la duracion para ver cuando aparece un valle entre los tonos
    fs = 1000.0
    duraciones = [0.25, 0.5, 1.0, 2.0]
    # Tomamos prefijos del mismo registro para que solo cambie el tiempo de observacion
    _, registro = muestrear(
        lambda t: np.cos(2 * np.pi * 50.0 * t) + np.cos(2 * np.pi * 52.0 * t),
        fs=fs,
        duracion=max(duraciones),
    )
    fig_res = Figure(figsize=(8, 6))
    axes = fig_res.subplots(2, 2).ravel()

    for ax, dur in zip(axes, duraciones):
        x = registro[:round(fs * dur)]
        freqs, amp = espectro(x, fs=fs, ventana="rect")
        ax.plot(freqs, amp, "o-", ms=3, lw=1.0)
        ax.set_xlim(40, 62)
        ax.set(xlabel="f [Hz]", ylabel="|X(f)|", title=f"T = {dur} s (df = {1 / dur:.1f} Hz)")
        ax.grid(True)

    fig_res.tight_layout()
    fig_res.savefig(dir_salida / "fig3_resolucion_espectral.png", dpi=120)

    # Agregamos ceros al mismo registro para aislar el efecto sobre la grilla
    x_corto = registro[:round(fs * duraciones[0])]
    freqs_sin, amp_sin = espectro(x_corto, fs=fs, ventana="rect", nfft=None)
    freqs_pad, amp_pad = espectro(x_corto, fs=fs, ventana="rect", nfft=8 * x_corto.size)

    fig_pad = Figure(figsize=(8, 5))
    ax_p = fig_pad.subplots(1, 1)
    ax_p.plot(freqs_pad, amp_pad, "-", label="Con relleno de ceros (nfft = 8N)")
    ax_p.plot(freqs_sin, amp_sin, "ro", label="Sin relleno (nfft = N)")
    ax_p.set_xlim(35, 65)
    ax_p.set(xlabel="f [Hz]", ylabel="|X(f)|", title="Relleno con ceros en T = 0.25 s")
    ax_p.grid(True)
    ax_p.legend()
    fig_pad.tight_layout()
    fig_pad.savefig(dir_salida / "fig4_relleno_ceros.png", dpi=120)

    # Cortamos el tono fuerte a mitad de ciclo para provocar fuga y ver
    # si la ventana deja distinguir el tono debil
    _, x_fuga = muestrear(
        lambda t: np.cos(2 * np.pi * 50.0 * t) + 1e-3 * np.cos(2 * np.pi * 80.0 * t),
        fs=fs,
        duracion=0.51,
    )
    f_rect, a_rect = espectro(x_fuga, fs=fs, ventana="rect", nfft=2048)
    f_hann, a_hann = espectro(x_fuga, fs=fs, ventana="hann", nfft=2048)

    db_rect = amplitud_db(a_rect)
    db_hann = amplitud_db(a_hann)

    fig_fuga = Figure(figsize=(8, 5))
    ax_f = fig_fuga.subplots(1, 1)
    ax_f.plot(f_rect, db_rect, label="Ventana rectangular", lw=1.0)
    ax_f.plot(f_hann, db_hann, label="Ventana Hann", lw=1.2)
    ax_f.set_xlim(20, 120)
    ax_f.set_ylim(-110, 5)
    ax_f.set(xlabel="f [Hz]", ylabel="Amplitud [dB re 1]", title="Fuga: rectangular vs Hann")
    ax_f.grid(True)
    ax_f.legend()
    fig_fuga.tight_layout()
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
    h = 0.85 ** np.arange(25)

    y_lineal = convolucion_fft(x, h)
    y_circ = convolucion_circular_fft(x, h)

    fig_c = Figure(figsize=(8, 5))
    ax_c = fig_c.subplots(1, 1)
    ax_c.plot(y_lineal, "o-", ms=3, label="Convolucion lineal (con relleno de ceros)")
    ax_c.plot(y_circ, "r--", label=f"Convolución circular (período {y_circ.size})")
    # Sombreamos los indices que reciben la cola plegada: de 0 a L - M - 1
    ax_c.axvspan(0, y_lineal.size - y_circ.size - 1, color="0.8", alpha=0.35)
    ax_c.set(xlabel="Muestra n", ylabel="y[n]", title="Convolución lineal y circular")
    ax_c.grid(True)
    ax_c.legend()
    fig_c.tight_layout()
    fig_c.savefig(dir_salida / "fig6_convolucion_circular_vs_lineal.png", dpi=120)

    # Fijamos el largo de la entrada para comparar solo el efecto del filtro
    rng = np.random.default_rng(0)
    x_larga = rng.normal(size=4096)
    largos_h = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    t_directa = []
    t_fft = []

    print("\n--- Tarea 3: Tiempos de convolucion (N_x = 4096) ---")
    for largo in largos_h:
        h_filtro = rng.normal(size=largo)

        td = mediana_tiempo(convolucion_directa, x_larga, h_filtro)
        t_directa.append(td)

        tf = mediana_tiempo(convolucion_fft, x_larga, h_filtro)
        t_fft.append(tf)

        print(f"Largo h = {largo} -> Directa: {td * 1000:.2f} ms | FFT: {tf * 1000:.2f} ms")

    # El else del for corre solo si no hubo break, o sea, si la FFT nunca gano
    for largo, td, tf in zip(largos_h, t_directa, t_fft):
        if tf < td:
            print(f"Primer largo medido donde gana la FFT: {largo} coeficientes")
            break
    else:
        print("La FFT no fue mas rapida en los largos medidos")

    guardar_csv(
        dir_salida / "tabla_tiempos_convolucion.csv",
        ["n_x", "n_h", "directa_mediana_s", "fft_propia_mediana_s"],
        ((x_larga.size, h, td, tf) for h, td, tf in zip(largos_h, t_directa, t_fft)),
    )

    fig_tc = Figure(figsize=(8, 5))
    ax_tc = fig_tc.subplots(1, 1)
    ax_tc.loglog(largos_h, t_directa, "o-", label="convolucion_directa")
    ax_tc.loglog(largos_h, t_fft, "s-", label="convolucion_fft")
    ax_tc.set(
        xlabel="Largo del filtro N_h", 
        ylabel="Tiempo [s]", 
        title="Tiempos: Convolucion directa vs FFT",
    )
    ax_tc.grid(True)
    ax_tc.legend()
    fig_tc.tight_layout()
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
    parser.add_argument("-o", "--salida", default="out/lab1", help="Carpeta de salida")
    parser.add_argument("--catalogo-audio", type=Path, help="Carpeta con música para evaluar B6")
    parser.add_argument(
        "--descargar-musica",
        action="store_true",
        help="Descarga canciones de fma_small en --catalogo-audio si todavía no están",
    )
    parser.add_argument("--cantidad-canciones", type=int, default=30, help="Tamaño del catálogo B6")
    parser.add_argument("--consultas-por-cancion", type=int, default=3, help="Consultas por duración")
    parser.add_argument("--semilla-audio", type=int, default=2026, help="Semilla de la evaluación B6")
    args = parser.parse_args(argv)

    dir_salida = Path(args.salida)
    if args.descargar_musica and args.catalogo_audio is None:
        parser.error("--descargar-musica requiere --catalogo-audio")
    # Corremos B6 primero para fallar de inmediato si falta la musica o FFmpeg
    if args.catalogo_audio is not None:
        try:
            if args.descargar_musica:
                # Bajamos canciones extra para usarlas como consultas fuera del catalogo
                descargar_fma(
                    args.catalogo_audio,
                    cantidad=args.cantidad_canciones + CANCIONES_EXTERNAS,
                    semilla=args.semilla_audio,
                )
            evaluar_catalogo_audio(
                args.catalogo_audio,
                dir_salida,
                cantidad=args.cantidad_canciones,
                consultas_por_cancion=args.consultas_por_cancion,
                semilla=args.semilla_audio,
            )
        except (ValueError, RuntimeError, OSError) as error:
            parser.error(str(error))

    dir_salida.mkdir(parents=True, exist_ok=True)

    experimento_tarea1_aliasing(dir_salida)
    experimento_tarea2_dft(dir_salida, fft_referencia, nombre_fft)
    experimento_tarea3_convolucion(dir_salida)
    experimento_tarea4_fir(dir_salida)
    experimentos_audio(dir_salida)

    print("Resultados guardados en", dir_salida)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
