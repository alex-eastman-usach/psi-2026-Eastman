# PSI 2-2026 · Procesamiento de Señales e Imágenes (13318)

[![CI](https://github.com/alex-eastman-usach/psi-2026-Eastman/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/alex-eastman-usach/psi-2026-Eastman/actions/workflows/ci.yml)

Repositorio de laboratorios del curso **Procesamiento de Señales e Imágenes (13318)** de la Universidad de Santiago de Chile (USACH). Incluye la infraestructura reproducible de la **Actividad 1** y el desarrollo del **Laboratorio 1 (Unidades 1–2: Del muestreo al filtrado)**.

## Integrantes

- Alexander Eastman (`alexander.eastman@usach.cl`)
- Juan Campos (`juan.campos.a@usach.cl`)
- Francisco Briones (`francisco.briones.g@usach.cl`)

---

## 1. Instalación y uso local (sin Docker)

Requisitos: Python $\ge 3.11$ y `git`.

```powershell
# Crear y activar entorno virtual (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# En Linux / macOS:
# python3 -m venv .venv && source .venv/bin/activate

# Instalar el paquete con las herramientas de prueba y estilo
python -m pip install ".[dev]"
```

Para instalar solo las dependencias de ejecución, usa `python -m pip install .`.

### Ejecutar pruebas y revisión de estilo

```powershell
pytest -v
ruff check .
```

### Comandos de consola disponibles

- **Experimentos de la parte común (`psi-lab1`)**. Ejecuta muestreo y aliasing, DFT y fuga espectral, convolución y filtros FIR. Guarda las figuras y tablas generadas en `out/lab1/`.
  ```powershell
  psi-lab1 -o out/lab1
  ```

El comando genera las figuras 1 a 9 y cuatro tablas en la carpeta de salida:

- `tabla_aliasing.csv` registra frecuencias teóricas y medidas en Hz.
- `tabla_tiempos_dft.csv` registra tamaño de la señal y medianas en segundos.
- `tabla_tiempos_convolucion.csv` registra largos de señal y filtro y medianas en segundos.
- `tabla_filtros_fir.csv` registra ancho de transición y atenuación de rechazo.

Para comparar los tiempos se usan entradas con semilla fija, un lote de calentamiento y la
mediana por llamada de cinco lotes. Solo el módulo de medición llama a `np.fft.fft`
para cronometrar la referencia pedida en la tarea 2.2. El enunciado también reserva
`np.fft` para pruebas en su regla general. La ubicación del benchmark en los experimentos
del CLI es una decisión de implementación pendiente de confirmación docente.

---

## 2. Ejecución con Docker y Docker Compose

El proyecto cuenta con un `Dockerfile` multi-etapa (`base`, `dev`, `runtime`) y un archivo `compose.yaml` (basados en la infraestructura reproducible de la Actividad 1) que permiten correr pruebas y regenerar todos los resultados en un contenedor aislado:

```powershell
# Construir las imagenes de los servicios
docker compose build

# Correr la suite completa de pruebas unitarias
docker compose run --rm tests

# Regenerar las figuras y tablas de los experimentos en ./out/lab1/
docker compose run --rm lab1
```

---

## 3. Documentación de la Interfaz Pública del Paquete (`psi_lab.lab1`)

### Parte Común Laboratorio 1 (`psi_lab.lab1`)

#### 1 · Muestreo y aliasing (`psi_lab.lab1.muestreo`)

- **`muestrear(fun, fs, duracion)`**
  - **Parámetros**:
    - `fun` (`callable`): función continua `fun(t)` que recibe un arreglo 1D de tiempos en segundos $[\text{s}]$ y retorna el arreglo de valores de la señal.
    - `fs` (`float`): frecuencia de muestreo en $[\text{Hz}]$.
    - `duracion` (`float`): duración total del intervalo de observación en $[\text{s}]$.
  - **Retorno**: tupla `(t, x)` de dos `np.ndarray` 1D (`float`) de largo $N = \text{round}(f_s \cdot \text{duracion})$, evaluados en $t_n = n / f_s$ para $n = 0, \dots, N-1$.

- **`frecuencia_alias(f, fs)`**
  - **Parámetros**:
    - `f` (`float` o `np.ndarray`): frecuencia real de la senoidal continua en $[\text{Hz}]$.
    - `fs` (`float`): frecuencia de muestreo en $[\text{Hz}]$.
  - **Retorno**: frecuencia aparente plegada en la primera zona de Nyquist $[0, f_s / 2]$ en $[\text{Hz}]$ (`float` si `f` es escalar, `np.ndarray` si `f` es arreglo).

En estas funciones, $f_s$ debe ser una frecuencia positiva y finita. La duración se expresa
en segundos y debe ser finita y no negativa. El número de muestras se redondea al entero más
cercano, con empate al par. Si el conteo es cero se devuelven dos arreglos vacíos. La función
vectorizada debe producir muestras reales y finitas con la misma forma que el eje de tiempos.
El alias describe la frecuencia aparente y la recuperación de la original exige información
adicional, como conocer que está estrictamente por debajo de Nyquist.

#### 2 · DFT, resolución y fuga espectral (`psi_lab.lab1.dft`)

- **`dft(x)`**
  - **Parámetros**:
    - `x` (`array_like` 1D de largo $N$): señal discreta real o compleja en el dominio del tiempo.
  - **Retorno**: `np.ndarray` 1D (`complex`) de largo $N$ con los coeficientes $X[k] = \sum_{n=0}^{N-1} x[n] e^{-j 2\pi k n / N}$ calculados por definición en $O(N^2)$.

- **`idft(X)`**
  - **Parámetros**:
    - `X` (`array_like` 1D de largo $N$): coeficientes espectrales complejos $X[k]$.
  - **Retorno**: `np.ndarray` 1D (`complex`) de largo $N$ con la secuencia temporal reconstruida $x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k] e^{+j 2\pi k n / N}$.

- **`espectro(x, fs, ventana="rect", nfft=None)`**
  - **Parámetros**:
    - `x` (`array_like` 1D de largo $N$): señal discreta real en el tiempo.
    - `fs` (`float`): frecuencia de muestreo en $[\text{Hz}]$.
    - `ventana` (`str`, opcional): tipo de ventana temporal en `{"rect", "hann", "hamming"}` (por defecto `"rect"`).
    - `nfft`. Con `None` se usa $N$. Un valor explícito debe ser un entero positivo y al menos $N$. Los ceros se agregan después de aplicar la ventana.
  - **Retorno**. `(freqs, amp)` son dos arreglos 1D de largo $\lfloor M/2\rfloor+1$ para una señal no vacía, con $M$ igual al largo de la DFT. Se devuelven dos arreglos vacíos si la señal está vacía.

La señal de entrada debe ser real y finita y $f_s$ positiva y finita. La frecuencia del bin
$k$ es $kf_s/M$ en Hz. Se divide el módulo de la DFT por la suma de la ventana aplicada a
las $N$ muestras. La duplicación se aplica a los bins con par conjugado, por lo que DC y Nyquist
para $M$ par conservan su amplitud sin duplicar. Para $M$ impar, el último bin está por debajo
de Nyquist y se duplica. El resultado expresa amplitud en las unidades de la señal. Hann con
dos muestras se rechaza porque la suma de la ventana es cero.


#### 3 · Convolución (`psi_lab.lab1.convolucion`)

- **`convolucion_directa(x, h)`**
  - **Parámetros**:
    - `x` (`array_like` 1D de largo $N_x$): señal de entrada.
    - `h` (`array_like` 1D de largo $N_h$): respuesta al impulso del filtro.
  - **Retorno**: `np.ndarray` 1D (`float`) de largo $L = N_x + N_h - 1$ con la convolución lineal completa calculada por definición directa en $O(N_x \cdot N_h)$.

- **`convolucion_fft(x, h)`**
  - **Parámetros**:
    - `x` (`array_like` 1D de largo $N_x$): señal de entrada.
    - `h` (`array_like` 1D de largo $N_h$): respuesta al impulso del filtro.
  - **Retorno**: `np.ndarray` 1D (`float`) de largo $L = N_x + N_h - 1$ con la convolución lineal calculada mediante el teorema de la convolución y algoritmo FFT radix-2 propio con relleno de ceros hasta $M = 2^{\lceil \log_2 L \rceil}$ en $O(M \log_2 M)$.

- **`convolucion_circular_fft(x, h)`** devuelve un arreglo real de un período $M$, igual a la menor
  potencia de dos mayor o igual que ambos largos. Los operandos reales 1D se completan con
  ceros hasta $M$. Si $M<N_x+N_h-1$, la cola de la convolución lineal se suma módulo $M$.
  Las tres convoluciones devuelven un arreglo vacío si algún operando es vacío.

#### 4 · Filtros FIR por ventana (`psi_lab.lab1.filtros`)

- **`fir_pasabajos(fc, fs, n_coef, ventana="hamming")`** devuelve un arreglo 1D real de `n_coef`
  coeficientes simétricos, normalizados para que su suma sea 1. `fc` es la frecuencia de corte
  y debe cumplir $0 < f_c < f_s/2$. `fs` y `fc` se expresan en Hz. Admite longitudes pares e impares.
- **`fir_pasaaltos(fc, fs, n_coef, ventana="hamming")`** devuelve el complemento espectral del
  pasabajos como arreglo 1D real. Requiere `n_coef` impar para situar el impulso unitario en una muestra central.
- **`fir_pasabanda(f1, f2, fs, n_coef, ventana="hamming")`** devuelve, como arreglo 1D real, la
  diferencia del pasabajos de corte `f2` y el de corte `f1`. Las frecuencias de corte se expresan
  en Hz y deben cumplir $0 < f_1 < f_2 < f_s/2$. Admite longitudes pares e impares.
- **`fir_rechazabanda(f1, f2, fs, n_coef, ventana="hamming")`** devuelve el complemento espectral
  del pasabanda como arreglo 1D real y requiere `n_coef` impar por el impulso central.
- **`respuesta_frecuencia(h, fs, n=4096)`** evalúa la DTFT de `h`, un arreglo 1D finito y no vacío
  de coeficientes reales o complejos. Devuelve `(freqs, H)` con `n` puntos uniformes entre 0 y
  $f_s/2$ inclusive, en Hz, y la respuesta compleja en esos puntos. Con `n=1` evalúa solo DC.
  La longitud de la malla puede ser menor que la de `h` y siempre se usan todos los coeficientes.
- **`filtrar(x, h)`** toma dos arreglos 1D reales y finitos. Devuelve un arreglo de largo
  `len(x)`, incluso si `h` es más largo que `x`. Recorta la convolución completa con origen en
  la muestra central de `h`, compensando el retardo de un FIR simétrico. `h` debe tener largo
  positivo e impar, porque un FIR simétrico par tiene retardo de media muestra. Se da por
  hecho que la señal vale cero fuera del intervalo observado.

En los diseños, `fs` debe ser positiva y finita, `n_coef` un entero positivo y `ventana`
una de `rect`, `hann` o `hamming`. Con dos coeficientes, Hann da una ventana nula y el
pasabajos no se puede normalizar. `respuesta_frecuencia` también exige `fs` positiva y finita
y `n` entero positivo.

El comando genera `fig8_respuestas_fir.png`, `tabla_filtros_fir.csv` y
`fig9_chirp_filtrado_fir.png`. La tabla mide el ancho entre el cruce descendente de −1 dB
más próximo al corte por debajo y el de −20 dB más próximo por encima, con interpolación
lineal en dB. Si falta un cruce, el ancho queda vacío. La atenuación de rechazo en dB es el
negativo del máximo de la respuesta en la banda fija de 200 a 500 Hz.

Consulta el [mínimo de la Actividad 1](informe/Checklist_ACT1.md) para los requisitos de entrega del repositorio.
