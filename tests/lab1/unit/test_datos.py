# Estas dependencias pertenecen a la preparación del módulo para la reproducibilidad y la integridad de las pistas.
import hashlib
import io
# Estas dependencias pertenecen a la preparación del módulo para la reproducibilidad y la integridad de las pistas.
import zipfile

# Las rutinas numéricas permiten trabajar con señales completas y comparar sus resultados.
import numpy as np
import pytest
# Las rutinas numéricas permiten trabajar con señales completas y comparar sus resultados.
from scipy.io import wavfile

from psi_lab.lab1 import datos
from psi_lab.lab1.datos import agregar_ruido_blanco, descargar_fma, extraer_pistas


# Aislamos esta parte de la reproducibilidad y la integridad de las pistas para poder usarla y comprobarla por separado.
def _wav(segundos, fs=8000):
    buffer = io.BytesIO()
    # El eje temporal expresa cada muestra en segundos.
    t = np.arange(round(segundos * fs)) / fs
    wavfile.write(buffer, fs, (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la reproducibilidad y la integridad de las pistas.
    return buffer.getvalue()


# Aislamos esta parte de la reproducibilidad y la integridad de las pistas para poder usarla y comprobarla por separado.
def _zip_de_prueba(pistas, sumas=None):
    """Arma un zip con la misma estructura de fma_small: carpeta raiz y checksums."""
    # Estos datos permiten comprobar la reproducibilidad y la integridad de las pistas con entradas conocidas.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archivo:
        # Cada vuelta procesa una entrada o condición de la reproducibilidad y la integridad de las pistas con los mismos criterios.
        lineas = []
        for nombre, contenido in pistas.items():
            # Estos datos permiten comprobar la reproducibilidad y la integridad de las pistas con entradas conocidas.
            archivo.writestr(f"fma_small/{nombre}", contenido)
            suma = (sumas or {}).get(nombre, hashlib.sha1(contenido).hexdigest())
            # Estos datos permiten comprobar la reproducibilidad y la integridad de las pistas con entradas conocidas.
            lineas.append(f"{suma}  {nombre}")
        archivo.writestr("fma_small/checksums", "\n".join(lineas))
    # Devolvemos el resultado en el formato que recibe la siguiente etapa de la reproducibilidad y la integridad de las pistas.
    buffer.seek(0)
    return buffer


# Esta prueba fija un caso de la repetibilidad con los mismos datos que debe seguir funcionando tras cambiar la implementación.
def test_extraer_pistas_descarta_cortas_y_es_reproducible(tmp_path):
    pistas = {f"00{i}/{i}.wav": _wav(2) for i in range(4)}
    # Estos datos permiten comprobar la repetibilidad con los mismos datos con entradas conocidas.
    pistas["009/corta.wav"] = _wav(0.5)
    rutas = []
    # Cada vuelta procesa una entrada o condición de la repetibilidad con los mismos datos con los mismos criterios.
    for carpeta in ("a", "b"):
        with zipfile.ZipFile(_zip_de_prueba(pistas)) as archivo:
            # Esta condición forma parte de la referencia que la prueba exige para la repetibilidad con los mismos datos.
            rutas.append(extraer_pistas(archivo, tmp_path / carpeta, 4, semilla=3, duracion_minima=1))
    assert [r.relative_to(tmp_path / "a") for r in rutas[0]] == [
        r.relative_to(tmp_path / "b") for r in rutas[1]
    ]
    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    assert len(rutas[0]) == 4
    assert not (tmp_path / "a" / "009" / "corta.wav").exists()


# Una suma incorrecta debe abortar antes de guardar la pista extraída.
def test_extraer_pistas_rechaza_suma_incorrecta(tmp_path):
    zip_malo = _zip_de_prueba({"000/0.wav": _wav(2)}, sumas={"000/0.wav": "0" * 40})
    # Estos datos permiten comprobar el rechazo de entradas fuera del contrato con entradas conocidas.
    with zipfile.ZipFile(zip_malo) as archivo, pytest.raises(ValueError, match="SHA-1"):
        extraer_pistas(archivo, tmp_path, 1, duracion_minima=1)


# Esta prueba fija un caso de la reproducibilidad y la integridad de las pistas que debe seguir funcionando tras cambiar la implementación.
def test_extraer_pistas_falla_si_no_alcanzan(tmp_path):
    zip_chico = _zip_de_prueba({"000/0.wav": _wav(2)})
    # Estos datos permiten comprobar la reproducibilidad y la integridad de las pistas con entradas conocidas.
    with zipfile.ZipFile(zip_chico) as archivo, pytest.raises(ValueError, match="1 pistas"):
        extraer_pistas(archivo, tmp_path, 2, duracion_minima=1)


# Aislamos esta parte de la reproducibilidad y la integridad de las pistas para poder usarla y comprobarla por separado.
class _RespuestaFalsa(io.BytesIO):
    def __init__(self, contenido, cabeceras):
        # Estos datos permiten comprobar la reproducibilidad y la integridad de las pistas con entradas conocidas.
        super().__init__(contenido)
        self.headers = cabeceras


# El servidor simulado entrega trozos del ZIP y permite comprobar las lecturas parciales.
def test_descargar_fma_lee_el_zip_por_rangos(tmp_path, monkeypatch):
    remoto = _zip_de_prueba({f"00{i}/{i}.wav": _wav(2) for i in range(3)}).getvalue()
    # Simulamos el servidor para probar la descarga parcial sin usar la red
    rangos = []

    # Aislamos esta parte de la reproducibilidad y la integridad de las pistas para poder usarla y comprobarla por separado.
    def urlopen_falso(pedido):
        if pedido.get_method() == "HEAD":
            # El origen determina qué porción del registro se usa en la operación.
            return _RespuestaFalsa(b"", {"Accept-Ranges": "bytes", "Content-Length": len(remoto)})
        inicio, fin = map(int, pedido.get_header("Range").removeprefix("bytes=").split("-"))
        # Devolvemos el resultado en el formato que recibe la siguiente etapa de la reproducibilidad y la integridad de las pistas.
        rangos.append((inicio, fin))
        return _RespuestaFalsa(remoto[inicio : fin + 1], {})

    # Estos datos permiten comprobar la reproducibilidad y la integridad de las pistas con entradas conocidas.
    monkeypatch.setattr(datos.urllib.request, "urlopen", urlopen_falso)
    monkeypatch.setattr(datos, "_duracion_valida", lambda ruta, minima: True)
    # La forma esperada detecta muestras o dimensiones de más aunque los primeros valores coincidan.
    rutas = descargar_fma(tmp_path, cantidad=2, url="http://falso/fma_small.zip")
    assert len(rutas) == 2 and rangos
    # Cada vuelta procesa una entrada o condición de la reproducibilidad y la integridad de las pistas con los mismos criterios.
    with zipfile.ZipFile(io.BytesIO(remoto)) as original:
        for ruta in rutas:
            # Esta condición forma parte de la referencia que la prueba exige para la reproducibilidad y la integridad de las pistas.
            nombre = "fma_small/" + ruta.relative_to(tmp_path).as_posix()
            assert ruta.read_bytes() == original.read(nombre)


# Un catálogo ya completo debe funcionar sin consultar la red.
def test_descargar_fma_reutiliza_pistas_existentes(tmp_path, monkeypatch):
    for i in range(3):
        # Estos datos permiten comprobar la reproducibilidad y la integridad de las pistas con entradas conocidas.
        (tmp_path / f"{i}.mp3").touch()

    def sin_red(pedido):
        raise AssertionError("No deberia usar la red")

    monkeypatch.setattr(datos.urllib.request, "urlopen", sin_red)
    assert len(descargar_fma(tmp_path, cantidad=3)) == 3


@pytest.mark.parametrize("snr_db", [10, 0, -5])
# Medimos la potencia del ruido añadido sobre la señal que se usó como referencia.
def test_ruido_blanco_respeta_el_snr(snr_db):
    x = np.sin(2 * np.pi * 5 * np.arange(1000) / 100)
    # El agregado resume los valores medidos en la misma condición y conserva su escala.
    ruido = agregar_ruido_blanco(x, snr_db, semilla=1) - x
    medido = 10 * np.log10(np.sum(x**2) / np.sum(ruido**2))
    # El margen numérico deja que el cálculo use otro orden de operaciones sin alterar el resultado esperado.
    assert medido == pytest.approx(snr_db)
