"""Descarga y lectura de música y generación reproducible de señales de prueba."""

# Estas dependencias pertenecen a la preparación del módulo para la preparación del catálogo y las consultas.
import hashlib
import io
# Estas dependencias pertenecen a la preparación del módulo para la preparación del catálogo y las consultas.
import shutil
import subprocess
# Estas dependencias pertenecen a la preparación del módulo para la preparación del catálogo y las consultas.
import urllib.request
import zipfile
# Las rutas se componen con Path para usar los mismos archivos en Windows y Linux.
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

FORMATOS_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
# Zip publico de fma_small (7,7 GB); solo leemos su indice y las pistas elegidas
URL_FMA_SMALL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"

""" Lee audio local y devuelve (muestras, frecuencia en Hz)
    Entradas:
        ruta: archivo WAV, MP3, FLAC, OGG o M4A (los que no son WAV necesitan FFmpeg)
    Salidas:
        audio: muestras como vienen en el archivo, 1D o (muestras, canales)
        fs: frecuencia de muestreo en Hz
"""
def leer_audio(ruta):
    ruta = Path(ruta)
    # El lector WAV conserva las muestras y la tasa sin pasar por un decodificador externo.
    if ruta.suffix.lower() == ".wav":
        fs, audio = wavfile.read(ruta)
        # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
        return audio, fs

    ffmpeg = shutil.which("ffmpeg")
    # Para formatos comprimidos hace falta FFmpeg; un WAV sigue siendo utilizable sin él.
    if ffmpeg is None:
        raise RuntimeError("Instala FFmpeg para leer audio comprimido o usa archivos WAV.")

    # Decodificamos a PCM temporal para conservar la tasa y los canales originales
    with TemporaryDirectory() as carpeta:
        wav = Path(carpeta) / "audio.wav"
        # El decodificador se ejecuta como proceso separado y su estado se usa para informar fallos.
        proceso = subprocess.run(
            # El conversor toma el primer flujo de audio y escribe PCM flotante sin pedir entrada.
            [ffmpeg, "-nostdin", "-v", "error", "-i", str(ruta.resolve()),
             "-map", "0:a:0", "-c:a", "pcm_f32le", str(wav)],
            # Guardamos el error del decodificador para devolver un mensaje útil al usuario.
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        # Esta condición decide si se puede continuar por el camino habitual de la preparación del catálogo y las consultas.
        if proceso.returncode:
            raise ValueError(f"No se pudo decodificar {ruta}: {proceso.stderr.strip()}")
        # La tasa de muestreo fija la escala del eje temporal y de los bins.
        fs, audio = wavfile.read(wav)
    return audio, fs

""" Devuelve {identificador: (audio mono float64, fs en Hz)}
    Entradas:
        semilla: semilla del generador aleatorio
        cantidad: cantidad de canciones
    Salidas:
        diccionario {"sintetica_k": (audio de 12 s, 22050)}
"""
# La tasa de muestreo fija la escala del eje temporal y de los bins.
def generar_catalogo_sintetico(semilla=2026, cantidad=4):
    fs = 22050
    # El catálogo separa las canciones conocidas de las consultas externas.
    rng = np.random.default_rng(semilla)
    catalogo = {}
    # Cada vuelta procesa una entrada o condición de la preparación del catálogo y las consultas con los mismos criterios.
    for numero in range(1, cantidad + 1):
        # Todas las canciones sintéticas duran lo mismo para comparar fragmentos equivalentes.
        audio = np.zeros(12 * fs)
        inicio = 0
        # Cada vuelta procesa una entrada o condición de la preparación del catálogo y las consultas con los mismos criterios.
        while inicio < audio.size:
            # La última nota se recorta al espacio disponible para mantener los 12 segundos.
            largo = min(round(rng.uniform(0.22, 0.43) * fs), audio.size - inicio)
            # Elegimos una nota MIDI entre 48 y 79 y la pasamos a Hz (la nota 69 es 440 Hz)
            nota = int(rng.integers(48, 80))
            # Convertimos la nota MIDI a Hz usando La 440 y semitonos de razón constante.
            f = 440 * 2 ** ((nota - 69) / 12)
            fase = 2 * np.pi * f * np.arange(largo) / fs
            # La envolvente seno al cuadrado evita clics al empezar y terminar la nota
            envolvente = np.sin(np.pi * np.arange(largo) / largo) ** 2
            # Sumamos una quinta o una octava para que cada nota deje mas de un pico
            tono = np.cos(fase) + 0.6 * np.cos(fase * rng.choice([1.5, 2.0]))
            audio[inicio : inicio + largo] = 0.5 * tono * envolvente
            # Un silencio de largo variable separa las notas y diversifica su patrón de tiempo.
            inicio += largo + round(rng.uniform(0.025, 0.09) * fs)
        catalogo[f"sintetica_{numero}"] = (audio, fs)
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
    return catalogo

""" Retorna una copia del fragmento y su instante real tras redondear a muestra
    Entradas:
        x: señal 1D
        fs: frecuencia de muestreo en Hz
        inicio_s: inicio del fragmento en s
        duracion_s: duracion del fragmento en s
    Salidas:
        fragmento: copia de las muestras pedidas
        inicio: instante real del fragmento en s, tras redondear a una muestra
"""
def extraer_fragmento(x, fs, inicio_s, duracion_s):
    # Ajustamos a muestras enteras para poder comparar el inicio estimado con el inicio real.
    inicio = round(inicio_s * fs)
    largo = round(duracion_s * fs)
    # Esta condición decide si se puede continuar por el camino habitual de la preparación del catálogo y las consultas.
    if inicio_s < 0 or largo <= 0 or inicio + largo > len(x):
        raise ValueError("El fragmento debe estar contenido en la señal y tener largo positivo.")
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
    return x[inicio : inicio + largo].copy(), inicio / fs

""" Suma ruido blanco reproducible escalado al SNR indicado en dB
    Entradas:
        x: señal 1D
        snr_db: relacion señal a ruido pedida en dB
        semilla: semilla del ruido, para repetir el mismo ruido
    Salidas:
        arreglo del mismo largo que x con el ruido sumado
"""
def agregar_ruido_blanco(x, snr_db, semilla):
    # La semilla permite recrear la misma realización de ruido en experimentos distintos.
    ruido = np.random.default_rng(semilla).standard_normal(x.size)
    # Escalamos el ruido para que 20 log10(|x| / |ruido|) sea justo el SNR pedido
    escala = np.linalg.norm(x) / (np.linalg.norm(ruido) * 10 ** (snr_db / 20))
    return x + escala * ruido

""" Archivo de solo lectura que pide por HTTP Range los bytes que se leen
    Atributos:
        url: direccion del archivo remoto
        posicion: byte desde donde sigue la proxima lectura
        largo: tamano total del archivo en bytes
"""
class _ArchivoRemoto(io.RawIOBase):

    """ Consulta con HEAD el largo del archivo y si el servidor acepta rangos
        Entradas:
            url: direccion del archivo remoto
        Salidas:
            ninguna (RuntimeError si el servidor no acepta descargas parciales)
    """
    # Aislamos esta parte de la preparación del catálogo y las consultas para poder usarla y comprobarla por separado.
    def __init__(self, url):
        self.url = url
        # Estos valores se usan juntos en el flujo de la preparación del catálogo y las consultas.
        self.posicion = 0
        # HEAD trae solo las cabeceras: el largo del zip y si el servidor acepta rangos
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as respuesta:
            if respuesta.headers.get("Accept-Ranges") != "bytes":
                raise RuntimeError(f"El servidor no admite descargas parciales: {url}")
            # El lector ZIP necesita el largo para buscar el directorio de miembros al final.
            self.largo = int(respuesta.headers["Content-Length"])

    """ Indica a io que el archivo se puede leer
        Entradas:
            ninguna
        Salidas:
            True
    """
    def readable(self):
        return True

    """Indica a io que se puede mover la posicion de lectura (zipfile lo necesita)
        Entradas:
            ninguna
        Salidas:
            True
    """
    def seekable(self):
        return True

    """ Devuelve la posicion actual de lectura
        Entradas:
            ninguna
        Salidas:
            posicion en bytes desde el inicio del archivo
    """
    def tell(self):
        return self.posicion

    """ Mueve la posicion de lectura, igual que seek de un archivo local
        Entradas:
            desplazamiento: bytes a mover
            desde: io.SEEK_SET (inicio), io.SEEK_CUR (posicion actual) o io.SEEK_END (final)
        Salidas:
            nueva posicion en bytes
    """
    def seek(self, desplazamiento, desde=io.SEEK_SET):
        # ZIP puede pedir desplazamientos relativos al inicio, a la posición actual o al final.
        origen = {io.SEEK_SET: 0, io.SEEK_CUR: self.posicion, io.SEEK_END: self.largo}[desde]
        self.posicion = origen + desplazamiento
        # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
        return self.posicion

    """ Descarga con HTTP Range los bytes que caben en destino
        Entradas:
            destino: buffer que se llena (bytearray o memoryview)
        Salidas:
            cantidad de bytes leidos (0 al llegar al final)
    """
    # Aislamos esta parte de la preparación del catálogo y las consultas para poder usarla y comprobarla por separado.
    def readinto(self, destino):
        if self.posicion >= self.largo:
            # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
            return 0
        # Pedimos solo los bytes que zipfile quiere leer desde la posicion actual
        fin = min(self.posicion + len(destino), self.largo) - 1
        pedido = urllib.request.Request(self.url, headers={"Range": f"bytes={self.posicion}-{fin}"})
        # El contexto cierra el recurso al terminar, incluso si la operación produce un error.
        with urllib.request.urlopen(pedido) as respuesta:
            datos = respuesta.read()
        # Cumplimos el contrato de readinto y avanzamos solo por los bytes recibidos.
        destino[: len(datos)] = datos
        self.posicion += len(datos)
        # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
        return len(datos)

""" Extrae del zip `cantidad` pistas validas elegidas con la semilla y devuelve sus rutas
    Entradas:
        archivo_zip: zipfile.ZipFile abierto de fma_small
        destino: carpeta donde se guardan las pistas
        cantidad: cantidad de pistas validas que se quieren
        semilla: semilla con que se baraja el orden de las pistas
        duracion_minima: duracion minima en s para aceptar una pista
    Salidas:
        lista de rutas (Path) de las pistas guardadas
"""
# El directorio de destino permite reutilizar los resultados en otra ejecución.
def extraer_pistas(archivo_zip, destino, cantidad, semilla=2026, duracion_minima=10):
    destino = Path(destino)
    # Los nombres de columna identifican cada métrica al exportarla o graficarla.
    nombres = sorted(
        nombre for nombre in archivo_zip.namelist()
        # Esta condición decide si se puede continuar por el camino habitual de la preparación del catálogo y las consultas.
        if PurePosixPath(nombre).suffix.lower() in FORMATOS_AUDIO
    )
    # El manifiesto verifica el contenido y el orden con semilla permite repetir la selección.
    sumas = _leer_checksums(archivo_zip)
    # Barajamos con semilla para que todos descarguen las mismas canciones
    orden = np.random.default_rng(semilla).permutation(len(nombres))
    rutas = []
    # Cada vuelta procesa una entrada o condición de la preparación del catálogo y las consultas con los mismos criterios.
    for i in orden:
        if len(rutas) == cantidad:
            # Estos valores se usan juntos en el flujo de la preparación del catálogo y las consultas.
            break
        nombre = nombres[i]
        # Quitamos el prefijo raíz del ZIP para usar la misma ruta que aparece en checksums.
        relativa = PurePosixPath(*PurePosixPath(nombre).parts[1:])
        ruta = destino / relativa
        # Reutilizamos las pistas guardadas y consultamos el ZIP solo para las faltantes.
        if not ruta.exists():
            contenido = archivo_zip.read(nombre)
            # Estos valores se usan juntos en el flujo de la preparación del catálogo y las consultas.
            esperada = sumas.get(relativa.as_posix())
            # Cuando existe una suma publicada, descartamos el contenido que no coincide.
            if esperada is not None and esperada != hashlib.sha1(contenido).hexdigest():
                raise ValueError(f"La suma SHA-1 de {nombre} no coincide con checksums.")
            # El archivo de salida se prepara en su carpeta para que se pueda volver a usar al ejecutar el laboratorio.
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_bytes(contenido)
        # La pista debe servir para las consultas más largas antes de contarla en el catálogo.
        if _duracion_valida(ruta, duracion_minima):
            rutas.append(ruta)
        # Este caso usa datos o condiciones distintos a los de la rama anterior.
        else:
            # Algunas pistas de FMA vienen truncadas, asi que las descartamos
            ruta.unlink()
    # Una selección incompleta deja el experimento sin el tamaño solicitado.
    if len(rutas) < cantidad:
        raise ValueError(f"Solo se obtuvieron {len(rutas)} pistas válidas de {cantidad}.")
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
    return rutas

""" Lee el archivo checksums del zip, si existe
    Entradas:
        archivo_zip: zipfile.ZipFile abierto
    Salidas:
        diccionario {ruta relativa: suma SHA-1}; vacio si el zip no trae checksums
"""
# Aislamos esta parte de la preparación del catálogo y las consultas para poder usarla y comprobarla por separado.
def _leer_checksums(archivo_zip):
    nombre = next((n for n in archivo_zip.namelist() if PurePosixPath(n).name == "checksums"), None)
    # El valor ausente se trata de forma explícita antes de usar el dato.
    if nombre is None:
        return {}
    # Estos valores se usan juntos en el flujo de la preparación del catálogo y las consultas.
    lineas = archivo_zip.read(nombre).decode("utf-8").splitlines()
    # Cada línea del manifiesto separa la suma del nombre una vez, aun si el nombre tiene espacios.
    return {ruta: suma for suma, ruta in (linea.split(maxsplit=1) for linea in lineas if linea)}

""" Revisa que la pista se pueda decodificar y dure al menos lo pedido
    Entradas:
        ruta: archivo de audio
        duracion_minima: duracion minima en s
    Salidas:
        True si la pista sirve, False si no
"""
# Aislamos esta parte de la preparación del catálogo y las consultas para poder usarla y comprobarla por separado.
def _duracion_valida(ruta, duracion_minima):
    try:
        # Las muestras de audio se mantienen junto con su tasa para interpretarlas en segundos.
        audio, fs = leer_audio(ruta)
    # Un archivo que no se puede decodificar se descarta de esta selección.
    except ValueError:
        return False
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
    return len(audio) >= duracion_minima * fs

""" Descarga `cantidad` pistas de fma_small sin bajar el zip completo de 7,7 GB
    Entradas:
        destino: carpeta donde se guardan las pistas
        cantidad: cantidad de pistas que se quieren
        semilla: semilla con que se eligen las pistas
        url: direccion del zip de fma_small
    Salidas:
        lista de rutas de las pistas, las que ya estaban o las recien descargadas
"""
# El directorio de destino permite reutilizar los resultados en otra ejecución.
def descargar_fma(destino, cantidad=40, semilla=2026, url=URL_FMA_SMALL):
    destino = Path(destino)
    # Estos valores se usan juntos en el flujo de la preparación del catálogo y las consultas.
    existentes = sorted(r for r in destino.rglob("*") if r.suffix.lower() in FORMATOS_AUDIO)
    # Si ya hay suficientes pistas no usamos la red (de la segunda corrida en adelante)
    if len(existentes) >= cantidad:
        print(f"Se reutilizan {len(existentes)} pistas de {destino}.")
        # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
        return existentes
    print(f"Descargando {cantidad} pistas de FMA en {destino} ...")
    # El buffer agrupa las lecturas chicas de zipfile en pedidos de 1 MiB
    remoto = io.BufferedReader(_ArchivoRemoto(url), buffer_size=2**20)
    with remoto, zipfile.ZipFile(remoto) as archivo_zip:
        # Devolvemos el resultado en el formato que recibe la siguiente etapa de la preparación del catálogo y las consultas.
        return extraer_pistas(archivo_zip, destino, cantidad, semilla)
