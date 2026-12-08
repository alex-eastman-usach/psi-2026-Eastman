"""Evaluacion B6 del reconocedor con musica local y ruido blanco."""

from itertools import product
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1._resultados import amplitud_db, guardar_csv
from psi_lab.lab1.caso_audio import (
    FS_AUDIO,
    convertir_mono,
    decidir,
    detectar_picos,
    extraer_huella,
    indexar_canciones,
    preprocesar_audio,
    stft,
    votar_desfases,
)
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.datos import FORMATOS_AUDIO, agregar_ruido_blanco, leer_audio
from psi_lab.lab1.experimentos_audio import _dibujar_espectrograma

# Cruzamos duraciones de consulta con niveles de ruido para medir ambos efectos.
DURACIONES = (2, 5, 10)
NIVELES_SNR = (10, 0, -5)
# Reglas que comparamos en la sensibilidad
RAZONES_MINIMAS = (1.0, 1.5, 2.0, 3.0)
RAZON_ELEGIDA = 2.0
# Las canciones externas prueban si el sistema se abstiene con audio ajeno al índice.
CANCIONES_EXTERNAS = 10
ERROR_INICIO_CORRECTO_S = 0.1
# Estos valores se usan juntos en el flujo de la evaluación B6 de música real.
BANDAS_ENERGIA_HZ = (1000, 2000, 4800, FS_AUDIO / 2)

""" Lista los archivos de audio de la carpeta y de sus subcarpetas
    Entradas:
        directorio: carpeta con la musica
    Salidas:
        lista ordenada de rutas relativas con / (por ejemplo '004/004074.mp3')
"""
# Aislamos esta parte de la evaluación B6 de música real para poder usarla y comprobarla por separado.
def _listar_audio(directorio):
    directorio = Path(directorio)
    # Esta condición decide si se puede continuar por el camino habitual de la evaluación B6 de música real.
    if not directorio.is_dir():
        raise ValueError(f"No existe el directorio de música: {directorio}")
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la evaluación B6 de música real.
    return sorted(
        ruta.relative_to(directorio).as_posix()
        # Cada vuelta procesa una entrada o condición de la evaluación B6 de música real con los mismos criterios.
        for ruta in directorio.rglob("*")
        if ruta.is_file() and ruta.suffix.lower() in FORMATOS_AUDIO
    )

""" Selecciona identificadores relativos y archivos para el indice de B6
    Entradas:
        directorio: carpeta con la musica
        cantidad: cantidad de canciones del catalogo, entre 30 y 100
        rng: generador aleatorio de NumPy (np.random.Generator)
    Salidas:
        diccionario {identificador relativo: ruta del archivo}
"""
def seleccionar_catalogo(directorio, cantidad, rng):
    # Se pide un catalogo de entre 30 y 100 canciones
    if not 30 <= cantidad <= 100:
        raise ValueError("El catálogo de B6 debe tener entre 30 y 100 canciones.")
    # Esta condición decide si se puede continuar por el camino habitual de la evaluación B6 de música real.
    rutas = _listar_audio(directorio)
    if len(rutas) < cantidad:
        raise ValueError(f"Se necesitan {cantidad} canciones y solo se encontraron {len(rutas)}.")
    # Ordenamos antes de sortear para que la semilla funcione igual en otra maquina
    seleccion = sorted(rng.choice(rutas, size=cantidad, replace=False).tolist())
    return {identificador: Path(directorio) / identificador for identificador in seleccion}

""" Devuelve hasta `cantidad` canciones del directorio que no estan en el indice
    Entradas:
        directorio: carpeta con la musica
        catalogo: diccionario de seleccionar_catalogo
        cantidad: cantidad maxima de canciones externas
    Salidas:
        diccionario {identificador relativo: ruta del archivo}
"""
def seleccionar_externas(directorio, catalogo, cantidad=CANCIONES_EXTERNAS):
    # Separar por ruta relativa evita que una canción indexada cuente como consulta externa.
    externas = [ruta for ruta in _listar_audio(directorio) if ruta not in catalogo]
    return {
        identificador: Path(directorio) / identificador for identificador in externas[:cantidad]
    }

""" Lee una cancion, la pasa a mono y revisa que sirva para B6
    Entradas:
        identificador: nombre de la cancion para los mensajes
        ruta: archivo de audio
    Salidas:
        audio: arreglo mono float
        fs: frecuencia de muestreo en Hz
"""
# Las muestras de audio se mantienen junto con su tasa para interpretarlas en segundos.
def _leer_cancion(identificador, ruta):
    audio, fs = leer_audio(ruta)
    # Las muestras de audio se mantienen junto con su tasa para interpretarlas en segundos.
    audio = convertir_mono(audio)
    # La canción tiene que admitir incluso la duración de consulta más larga.
    if fs <= 0 or audio.size < max(DURACIONES) * fs:
        raise ValueError(f"{identificador} debe tener al menos {max(DURACIONES)} segundos.")
    # Comprobamos la propiedad de todas las muestras o del arreglo antes de usarlo en la siguiente etapa.
    if not np.any(audio):
        raise ValueError(f"{identificador} no contiene audio con energia.")
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la evaluación B6 de música real.
    return audio, fs

""" Elige al azar un fragmento que no sea silencio
    Entradas:
        audio: cancion mono
        fs: frecuencia de muestreo en Hz
        duracion: duracion del fragmento en s (entera)
        rng: generador aleatorio de NumPy
    Salidas:
        fragmento: muestras elegidas
        inicio: instante del fragmento en s
"""
def _fragmento_aleatorio(audio, fs, duracion, rng):
    # Convertimos los segundos a muestras para sortear un fragmento entero dentro de la señal.
    largo = duracion * fs
    # Reintentamos en los silencios porque el SNR necesita energia en el fragmento
    for _ in range(64):
        # El límite superior incluye el último inicio que deja espacio para todo el fragmento.
        inicio = int(rng.integers(audio.size - largo + 1))
        fragmento = audio[inicio : inicio + largo]
        # Comprobamos la propiedad de todas las muestras o del arreglo antes de usarlo en la siguiente etapa.
        if np.any(fragmento):
            return fragmento, inicio / fs
    # Si todos los intentos caen en silencio, no tenemos potencia de referencia para fijar el SNR.
    raise ValueError("No se encontro un fragmento con energia para medir el SNR.")

""" Hace las consultas de B6 y anota el resultado de cada regla de decision
    Entradas:
        canciones: diccionario {identificador: ruta}
        indice: diccionario de indexar_canciones
        consultas_por_cancion: consultas por cancion y por duracion
        rng: generador aleatorio de NumPy
        en_catalogo: True si las canciones estan indexadas, False si son externas
    Salidas:
        lista de diccionarios, uno por consulta, SNR y razon_minima (columnas de
            consultas_audio_b6.csv)
"""
# Aislamos esta parte de la evaluación B6 de música real para poder usarla y comprobarla por separado.
def _evaluar_consultas(canciones, indice, consultas_por_cancion, rng, en_catalogo=True):
    detalles = []
    # Las muestras de audio se mantienen junto con su tasa para interpretarlas en segundos.
    for cancion, ruta in canciones.items():
        audio, fs = _leer_cancion(cancion, ruta)
        # El origen determina qué porción del registro se usa en la operación.
        for duracion, numero in product(DURACIONES, range(1, consultas_por_cancion + 1)):
            fragmento, inicio = _fragmento_aleatorio(audio, fs, duracion, rng)
            # Reusamos el mismo ruido a distinta escala para comparar el efecto del SNR
            semilla_ruido = int(rng.integers(2**32))
            for snr in NIVELES_SNR:
                # El fragmento de consulta conserva una referencia para evaluar identidad y tiempo.
                consulta = agregar_ruido_blanco(fragmento, snr, semilla_ruido)
                # Calculamos la huella una vez y probamos cada regla sobre los mismos votos
                histograma = votar_desfases(extraer_huella(consulta, fs), indice)
                # Usamos la misma evidencia con todos los umbrales para aislar el efecto de la decisión.
                for razon in RAZONES_MINIMAS:
                    prediccion = decidir(histograma, razon)
                    # La abstención conserva identidad e instante como ausentes en las tablas.
                    if prediccion:
                        estimada = prediccion.cancion
                        # Este caso usa datos o condiciones distintos a los de la rama anterior.
                        inicio_estimado = prediccion.inicio_s
                    else:
                        # Cada fragmento se mide con varios niveles de ruido y las mismas reglas de decisión.
                        estimada = None
                        inicio_estimado = None
                    # Para una cancion externa el acierto es abstenerse
                    acierto = estimada == cancion if en_catalogo else estimada is None
                    # Solo un acierto dentro del catálogo tiene un inicio comparable en la misma canción.
                    medir_error = en_catalogo and acierto
                    detalles.append({
                        "cancion_real": cancion,
                        "en_catalogo": int(en_catalogo),
                        "razon_minima": razon,
                        "consulta": numero,
                        "duracion_s": duracion,
                        "snr_db": snr,
                        "inicio_real_s": inicio,
                        "cancion_estimada": estimada,
                        "inicio_estimado_s": inicio_estimado,
                        # Guardamos la evidencia y el acierto por separado para poder auditar cada regla.
                        "votos": prediccion.votos if prediccion else None,
                        "acierto": int(acierto),
                        "error_abs_inicio_s": (
                            abs(inicio_estimado - inicio) if medir_error else None
                        ),
                    })
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la evaluación B6 de música real.
    return detalles

""" Resume exactitud sobre todas las consultas y error temporal sobre los aciertos
    Entradas:
        detalles: lista de _evaluar_consultas
        razon_minima: regla de decision que se resume
    Salidas:
        nombres: tupla con los nombres de las columnas
        filas: una tupla por duracion y SNR (tabla_audio_b6.csv)
"""
# Los nombres de columna identifican cada métrica al exportarla o graficarla.
def resumir_evaluacion(detalles, razon_minima=RAZON_ELEGIDA):
    nombres = (
        "duracion_s", "snr_db", "consultas", "aciertos", "canciones_incorrectas",
        "abstenciones", "exactitud", "inicio_correcto", "error_abs_medio_inicio_s",
        "error_abs_mediano_inicio_s", "error_abs_maximo_inicio_s",
    )
    # La exactitud de identificación usa canciones indexadas y una sola regla de decisión.
    propias = [
        r for r in detalles
        # Esta condición decide si se puede continuar por el camino habitual de la evaluación B6 de música real.
        if r.get("en_catalogo", 1)
        and r.get("razon_minima", RAZON_ELEGIDA) == razon_minima
    # La tabla mantiene la relación entre los parámetros y las mediciones.
    ]
    filas = []
    # Cada vuelta procesa una entrada o condición de la evaluación B6 de música real con los mismos criterios.
    for duracion, snr in product(DURACIONES, NIVELES_SNR):
        grupo = [r for r in propias if (r["duracion_s"], r["snr_db"]) == (duracion, snr)]
        # La identidad y la ubicación se miden con denominadores distintos.
        errores = [r["error_abs_inicio_s"] for r in grupo if r["acierto"]]
        # Distinguimos una abstención de elegir una canción equivocada.
        abstenciones = sum(r["cancion_estimada"] is None for r in grupo)
        incorrectas = len(grupo) - len(errores) - abstenciones
        # Contamos aparte los aciertos cuyo inicio cae a menos de 0,1 s del real
        correctos = sum(error <= ERROR_INICIO_CORRECTO_S for error in errores)
        # Medimos el desfase solo cuando acertamos porque otra cancion tiene otro origen
        filas.append((
            duracion, snr, len(grupo), len(errores), incorrectas, abstenciones,
            # La exactitud usa todas las consultas; la precisión del inicio usa solo aciertos.
            len(errores) / len(grupo) if grupo else None,
            correctos / len(errores) if errores else None,
            # El agregado resume los valores medidos en la misma condición y conserva su escala.
            float(np.mean(errores)) if errores else None,
            float(np.median(errores)) if errores else None,
            max(errores, default=None),
        ))
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la evaluación B6 de música real.
    return nombres, filas

""" Compara exactitud y falsos positivos de cada regla de decision por duracion
    Entradas:
        detalles: lista de _evaluar_consultas
    Salidas:
        nombres: tupla con los nombres de las columnas
        filas: una tupla por razon_minima y duracion (tabla_audio_b6_sensibilidad.csv)
"""
# Los nombres de columna identifican cada métrica al exportarla o graficarla.
def resumir_sensibilidad(detalles):
    nombres = (
        "razon_minima", "duracion_s", "exactitud",
        "abstenciones", "consultas_externas", "falsos_positivos", "tasa_falsos_positivos",
    # La tabla mantiene la relación entre los parámetros y las mediciones.
    )
    filas = []
    # Cada vuelta procesa una entrada o condición de la evaluación B6 de música real con los mismos criterios.
    for razon, duracion in product(RAZONES_MINIMAS, DURACIONES):
        grupo = [
            # Esta condición decide si se puede continuar por el camino habitual de la evaluación B6 de música real.
            r for r in detalles
            if (r["razon_minima"], r["duracion_s"]) == (razon, duracion)
        ]
        # La exactitud de identificación usa canciones indexadas y una sola regla de decisión.
        propias = [r for r in grupo if r["en_catalogo"]]
        # Solo las consultas externas tienen falsos positivos de pertenencia al catálogo.
        externas = [r for r in grupo if not r["en_catalogo"]]
        falsos = sum(r["cancion_estimada"] is not None for r in externas)
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        filas.append((
            razon, duracion,
            sum(r["acierto"] for r in propias) / len(propias) if propias else None,
            sum(r["cancion_estimada"] is None for r in propias),
            len(externas), falsos,
            # Si no hubo casos externos, la tasa queda ausente en vez de dar un cero engañoso.
            falsos / len(externas) if externas else None,
        ))
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la evaluación B6 de música real.
    return nombres, filas

""" Dibuja la exactitud y el inicio correcto de B6 en fig15_audio_b6.png
    Entradas:
        dir_salida: carpeta de salida (Path)
        nombres: columnas de resumir_evaluacion
        filas: filas de resumir_evaluacion
    Salidas:
        ninguna (guarda la figura)
"""
# Las columnas fijan cómo interpretar los valores exportados.
def _graficar_b6(dir_salida, nombres, filas):
    columnas = {nombre: i for i, nombre in enumerate(nombres)}
    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax_exactitud, ax_inicio = fig.subplots(1, 2, sharex=True)
    # Cambiamos el marcador por duracion para ver las curvas que se superponen
    for duracion, estilo in zip(DURACIONES, ("o-", "s--", "^:")):
        grupo = [fila for fila in filas if fila[columnas["duracion_s"]] == duracion]
        # El SNR establece la intensidad del ruido respecto de la señal de referencia.
        snr = [fila[columnas["snr_db"]] for fila in grupo]
        exactitud = [100 * fila[columnas["exactitud"]] for fila in grupo]
        # El origen determina qué porción del registro se usa en la operación.
        inicio = [100 * (fila[columnas["inicio_correcto"]] or 0) for fila in grupo]
        ax_exactitud.plot(snr, exactitud, estilo, label=f"{duracion} s")
        # Cada curva representa una duración y permite ver cómo cambia el rendimiento al bajar el SNR.
        ax_inicio.plot(snr, inicio, estilo, label=f"{duracion} s")
    ax_exactitud.set(title="Canción correcta", xlabel="SNR [dB]", ylabel="Consultas [%]")
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax_inicio.set(title="Inicio a menos de 0,1 s (entre aciertos)", xlabel="SNR [dB]")
    for ax in (ax_exactitud, ax_inicio):
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        # La leyenda o la escala identifica las series y valores representados en el gráfico.
        ax.legend(title="Fragmento")
    fig.savefig(dir_salida / "fig15_audio_b6.png", dpi=120)

""" Mide donde esta la energia de la musica para justificar fs = 11025 Hz
    Entradas:
        canciones: diccionario {identificador: ruta}
        dir_salida: carpeta de salida (Path)
    Salidas:
        ninguna (guarda tabla_audio_energia_musica.csv y fig16_audio_espectro_musica.png)
"""
def analizar_espectro_musica(canciones, dir_salida):
    # Usamos una grilla comun para promediar canciones con distinta tasa
    f_comun = np.linspace(0, 22050, 2049)
    densidades = []
    # Las muestras de audio se mantienen junto con su tasa para interpretarlas en segundos.
    for cancion, ruta in canciones.items():
        audio, fs = _leer_cancion(cancion, ruta)
        # La fracción de energía bajo cada frecuencia ayuda a justificar la tasa común de audio.
        _, f, Z = stft(audio, fs, n_fft=4096, salto=2048)
        # Cuadramos la magnitud y promediamos las tramas para medir la distribución espectral media.
        potencia = np.mean(abs(Z) ** 2, axis=1)
        # Normalizamos cada cancion para que todas pesen lo mismo en el promedio
        potencia = np.interp(f_comun, f, potencia, right=0) / potencia.sum()
        densidades.append(potencia)
    # El cálculo usa los mismos datos y convenciones que el resto de la evaluación B6 de música real.
    densidades = np.array(densidades)
    # La energía acumulada permite leer qué proporción quedaría bajo cada corte.
    acumulada = np.cumsum(densidades, axis=1) / densidades.sum(axis=1, keepdims=True)
    filas = []
    # Cada vuelta procesa una entrada o condición de la evaluación B6 de música real con los mismos criterios.
    for limite in BANDAS_ENERGIA_HZ:
        # Mediana y mínimo describen una canción típica y el peor caso en la banda medida.
        fraccion = 100 * acumulada[:, np.searchsorted(f_comun, limite) - 1]
        filas.append((limite, np.median(fraccion), np.min(fraccion)))
    # Guardamos los valores del experimento para que se puedan revisar sin estimarlos desde la figura.
    guardar_csv(
        dir_salida / "tabla_audio_energia_musica.csv",
        # Cada fila conserva juntas las condiciones de la medición y sus resultados.
        ["hasta_Hz", "energia_mediana_pct", "energia_minima_pct"],
        filas,
    )

    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    promedio = densidades.mean(axis=0)
    fig = Figure(figsize=(9, 4), layout="constrained")
    # La distribución de los ejes permite comparar las mediciones dentro de la misma figura.
    ax = fig.subplots()
    ax.plot(f_comun, amplitud_db(np.sqrt(promedio / promedio.max())), lw=1)
    # Las dos líneas separan el corte efectivo del FIR y el máximo de la nueva tasa.
    ax.axvline(4800, color="tab:orange", linestyle="--", label="Corte FIR 4800 Hz")
    ax.axvline(FS_AUDIO / 2, color="tab:red", linestyle="--", label="Nyquist 5512,5 Hz")
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax.set(
        title=f"Espectro promedio de {len(canciones)} canciones",
        xlabel="Frecuencia [Hz]",
        ylabel="Potencia [dB ref. máximo]",
        xlim=(0, 22050),
        ylim=(-80, 5),
    )
    ax.grid(alpha=0.3)
    # Exportamos fig16_audio_espectro_musica.png para insertarla junto a la medición en el informe.
    ax.legend()
    fig.savefig(dir_salida / "fig16_audio_espectro_musica.png", dpi=120)

""" Dibuja la constelacion de los primeros segundos de una cancion real
    Entradas:
        cancion: identificador de la cancion
        ruta: archivo de audio
        dir_salida: carpeta de salida (Path)
        segundos: segundos iniciales que se dibujan
    Salidas:
        ninguna (guarda fig17_audio_constelacion_real.png)
"""
# Las muestras de audio se mantienen junto con su tasa para interpretarlas en segundos.
def graficar_constelacion_real(cancion, ruta, dir_salida, segundos=10):
    audio, fs = _leer_cancion(cancion, ruta)
    # Los máximos locales conservan los puntos destacados del espectrograma.
    t, f, Z = stft(preprocesar_audio(audio[: segundos * fs], fs), FS_AUDIO)
    picos = detectar_picos(Z)
    # Se abre una figura independiente para poder guardar este resultado del laboratorio por separado.
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    # La constelación deja ver qué puntos del espectrograma se convierten en candidatos de huella.
    malla = _dibujar_espectrograma(ax, t, f, Z)
    # Separamos las coordenadas para pasarlas de índices de matriz a segundos y Hz.
    tramas, bins = zip(*picos)
    ax.scatter(t[list(tramas)], f[list(bins)], s=8, c="cyan", label=f"{len(picos)} picos")
    # Fijamos escala, unidades o título para que el panel se pueda leer por sí solo en el informe.
    ax.set(
        title=f"Constelación de {cancion}", 
        xlabel="Centro de trama [s]", 
        ylabel="Frecuencia [Hz]",
    )
    ax.legend(loc="upper right")
    # Exportamos fig17_audio_constelacion_real.png para insertarla junto a la medición en el informe.
    fig.colorbar(malla, ax=ax, label="Magnitud [dB ref. máximo]")
    fig.savefig(dir_salida / "fig17_audio_constelacion_real.png", dpi=120)

"""Indexa musica y escribe los CSV y figuras de la evaluacion B6.
    Entradas:
        directorio: carpeta con la musica
        salida: carpeta de salida
        cantidad: cantidad de canciones del catalogo
        consultas_por_cancion: consultas por cancion y por duracion
        semilla: semilla de la seleccion, los fragmentos y el ruido
    Salidas:
        ninguna (guarda los CSV de B6 y las figuras 15 a 17)
"""
# Aislamos esta parte de la evaluación B6 de música real para poder usarla y comprobarla por separado.
def evaluar_catalogo_audio(directorio, salida, *, cantidad=30, consultas_por_cancion=3, semilla=2026):
    if consultas_por_cancion < 1 or semilla < 0:
        # Sin consultas no hay métricas que resumir, y el generador necesita una semilla válida.
        raise ValueError("Se necesita al menos una consulta por canción y una semilla no negativa.")
    # Un solo generador con semilla fija la seleccion, los fragmentos y el ruido
    rng = np.random.default_rng(semilla)
    catalogo = seleccionar_catalogo(directorio, cantidad, rng)
    externas = seleccionar_externas(directorio, catalogo)
    print(f"\n--- Caso B6: indexando {len(catalogo)} canciones ({len(externas)} externas) ---")
    # Leemos una cancion a la vez para evitar cargar todo el audio junto en memoria
    indice = indexar_canciones(
        (cancion, _leer_cancion(cancion, ruta)) for cancion, ruta in catalogo.items()
    )
    detalles = _evaluar_consultas(catalogo, indice, consultas_por_cancion, rng)
    # El mismo índice se usa con canciones ajenas para medir falsos positivos.
    detalles += _evaluar_consultas(externas, indice, consultas_por_cancion, rng, en_catalogo=False)
    nombres, filas = resumir_evaluacion(detalles)
    # El archivo de salida se prepara en su carpeta para que se pueda volver a usar al ejecutar el laboratorio.
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    # El archivo catalogo_audio_b6.csv conserva los datos que sustentan esta comparación.
    guardar_csv(
        salida / "catalogo_audio_b6.csv", ("cancion", "en_catalogo", "semilla", "consultas_por_cancion"),
        [(cancion, 1, semilla, consultas_por_cancion) for cancion in catalogo]
        + [(cancion, 0, semilla, consultas_por_cancion) for cancion in externas],
    # Guardamos los valores del experimento para que se puedan revisar sin estimarlos desde la figura.
    )
    guardar_csv(
        # Damos a esta tabla un archivo propio para poder cruzarla con el resultado correspondiente.
        salida / "consultas_audio_b6.csv", tuple(detalles[0]),
        (r.values() for r in detalles),
    # El archivo tabla_audio_b6.csv conserva los datos que sustentan esta comparación.
    )
    guardar_csv(salida / "tabla_audio_b6.csv", nombres, filas)
    # El archivo tabla_audio_b6_sensibilidad.csv conserva los datos que sustentan esta comparación.
    guardar_csv(salida / "tabla_audio_b6_sensibilidad.csv", *resumir_sensibilidad(detalles))
    _graficar_b6(salida, nombres, filas)
    # Estos valores se usan juntos en el flujo de la evaluación B6 de música real.
    analizar_espectro_musica(catalogo, salida)
    # Mostramos la primera pista del catálogo ordenado para que el ejemplo sea repetible.
    graficar_constelacion_real(*next(iter(catalogo.items())), salida)
    print(f"B6: {len(detalles) // len(RAZONES_MINIMAS)} consultas en {len(filas)} condiciones.")