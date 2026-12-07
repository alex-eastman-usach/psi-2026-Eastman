import hashlib
import io
import zipfile

import numpy as np
import pytest
from scipy.io import wavfile

from psi_lab.lab1 import datos
from psi_lab.lab1.datos import agregar_ruido_blanco, descargar_fma, extraer_pistas


def _wav(segundos, fs=8000):
    buffer = io.BytesIO()
    t = np.arange(round(segundos * fs)) / fs
    wavfile.write(buffer, fs, (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    return buffer.getvalue()


def _zip_de_prueba(pistas, sumas=None):
    """Arma un zip con la misma estructura de fma_small: carpeta raiz y checksums."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archivo:
        lineas = []
        for nombre, contenido in pistas.items():
            archivo.writestr(f"fma_small/{nombre}", contenido)
            suma = (sumas or {}).get(nombre, hashlib.sha1(contenido).hexdigest())
            lineas.append(f"{suma}  {nombre}")
        archivo.writestr("fma_small/checksums", "\n".join(lineas))
    buffer.seek(0)
    return buffer


def test_extraer_pistas_descarta_cortas_y_es_reproducible(tmp_path):
    pistas = {f"00{i}/{i}.wav": _wav(2) for i in range(4)}
    pistas["009/corta.wav"] = _wav(0.5)
    rutas = []
    for carpeta in ("a", "b"):
        with zipfile.ZipFile(_zip_de_prueba(pistas)) as archivo:
            rutas.append(extraer_pistas(archivo, tmp_path / carpeta, 4, semilla=3, duracion_minima=1))
    assert [r.relative_to(tmp_path / "a") for r in rutas[0]] == [
        r.relative_to(tmp_path / "b") for r in rutas[1]
    ]
    assert len(rutas[0]) == 4
    assert not (tmp_path / "a" / "009" / "corta.wav").exists()


def test_extraer_pistas_rechaza_suma_incorrecta(tmp_path):
    zip_malo = _zip_de_prueba({"000/0.wav": _wav(2)}, sumas={"000/0.wav": "0" * 40})
    with zipfile.ZipFile(zip_malo) as archivo, pytest.raises(ValueError, match="SHA-1"):
        extraer_pistas(archivo, tmp_path, 1, duracion_minima=1)


def test_extraer_pistas_falla_si_no_alcanzan(tmp_path):
    zip_chico = _zip_de_prueba({"000/0.wav": _wav(2)})
    with zipfile.ZipFile(zip_chico) as archivo, pytest.raises(ValueError, match="1 pistas"):
        extraer_pistas(archivo, tmp_path, 2, duracion_minima=1)


class _RespuestaFalsa(io.BytesIO):
    def __init__(self, contenido, cabeceras):
        super().__init__(contenido)
        self.headers = cabeceras


def test_descargar_fma_lee_el_zip_por_rangos(tmp_path, monkeypatch):
    remoto = _zip_de_prueba({f"00{i}/{i}.wav": _wav(2) for i in range(3)}).getvalue()
    # Simulamos el servidor para probar la descarga parcial sin usar la red
    rangos = []

    def urlopen_falso(pedido):
        if pedido.get_method() == "HEAD":
            return _RespuestaFalsa(b"", {"Accept-Ranges": "bytes", "Content-Length": len(remoto)})
        inicio, fin = map(int, pedido.get_header("Range").removeprefix("bytes=").split("-"))
        rangos.append((inicio, fin))
        return _RespuestaFalsa(remoto[inicio : fin + 1], {})

    monkeypatch.setattr(datos.urllib.request, "urlopen", urlopen_falso)
    monkeypatch.setattr(datos, "_duracion_valida", lambda ruta, minima: True)
    rutas = descargar_fma(tmp_path, cantidad=2, url="http://falso/fma_small.zip")
    assert len(rutas) == 2 and rangos
    with zipfile.ZipFile(io.BytesIO(remoto)) as original:
        for ruta in rutas:
            nombre = "fma_small/" + ruta.relative_to(tmp_path).as_posix()
            assert ruta.read_bytes() == original.read(nombre)


def test_descargar_fma_reutiliza_pistas_existentes(tmp_path, monkeypatch):
    for i in range(3):
        (tmp_path / f"{i}.mp3").touch()

    def sin_red(pedido):
        raise AssertionError("No deberia usar la red")

    monkeypatch.setattr(datos.urllib.request, "urlopen", sin_red)
    assert len(descargar_fma(tmp_path, cantidad=3)) == 3


@pytest.mark.parametrize("snr_db", [10, 0, -5])
def test_ruido_blanco_respeta_el_snr(snr_db):
    x = np.sin(2 * np.pi * 5 * np.arange(1000) / 100)
    ruido = agregar_ruido_blanco(x, snr_db, semilla=1) - x
    medido = 10 * np.log10(np.sum(x**2) / np.sum(ruido**2))
    assert medido == pytest.approx(snr_db)
