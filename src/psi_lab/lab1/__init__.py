"""Reexportaciones de funciones y clases del laboratorio 1."""

# Estos componentes exponen etapas del reconocimiento de audio para utilizarlas por separado.
from psi_lab.lab1.caso_audio import (
    Reconocimiento,
    construir_indice,
    convertir_mono,
    decidir,
    detectar_picos,
    extraer_huella,
    generar_huellas,
    preprocesar_audio,
    reconocer,
    remuestrear_audio,
    stft,
    votar_desfases,
)
# Se reutilizan componentes del laboratorio para mantener las mismas convenciones de cálculo.
from psi_lab.lab1.convolucion import convolucion_directa, convolucion_fft
from psi_lab.lab1.dft import dft, espectro, idft
# El paquete deja accesibles las operaciones de muestreo y filtrado de la parte común.
from psi_lab.lab1.filtros import (
    filtrar,
    fir_pasaaltos,
    fir_pasabajos,
    fir_pasabanda,
    fir_rechazabanda,
    respuesta_frecuencia,
)
# El paquete deja accesibles las operaciones de muestreo y filtrado de la parte común.
from psi_lab.lab1.muestreo import frecuencia_alias, muestrear

# Esta lista define qué nombres forman parte de la interfaz pública del laboratorio.
__all__ = [
    "Reconocimiento",
    # Los nombres de la lista se pueden importar directamente desde psi_lab.lab1.
    "construir_indice",
    "convertir_mono",
    # Los nombres de la lista se pueden importar directamente desde psi_lab.lab1.
    "convolucion_directa",
    "convolucion_fft",
    # Los nombres de la lista se pueden importar directamente desde psi_lab.lab1.
    "decidir",
    "detectar_picos",
    # Los nombres de la lista se pueden importar directamente desde psi_lab.lab1.
    "dft",
    "espectro",
    "extraer_huella",
    "filtrar",
    "fir_pasaaltos",
    "fir_pasabajos",
    "fir_pasabanda",
    "fir_rechazabanda",
    "frecuencia_alias",
    "generar_huellas",
    # Los nombres de la lista se pueden importar directamente desde psi_lab.lab1.
    "idft",
    "muestrear",
    "preprocesar_audio",
    "reconocer",
    "remuestrear_audio",
    "respuesta_frecuencia",
    # Los nombres de la lista se pueden importar directamente desde psi_lab.lab1.
    "stft",
    "votar_desfases",
]
