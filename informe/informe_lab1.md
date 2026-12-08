---
lang: es
---

<div class="portada">
<p class="portada-titulo">Laboratorio 1</p>
<p class="portada-subtitulo">“Del muestreo al filtrado Caso B Mini-Shazam”</p>
<div class="portada-pie">
Procesamiento de señales e imágenes (13318)<br>
Integrantes:<br><br>
Alexander Eastman<br>
Juan Campos<br>
Francisco Briones 21.938.133-6<br>
Nicolás Orellana 21.976.319-0
</div>
</div>

## 1. Objetivo

Implementar desde cero, solo con NumPy, las herramientas de las Unidades 1-2 (muestreo, DFT, convolución y filtros
FIR), validarlas con señales sintéticas cuyo resultado se conoce por teoría y usarlas para construir un reconocedor de
canciones, evaluado con música real del Free Music Archive (FMA).

**Reproducción.** Todas las figuras y tablas salen de `docker compose run --rm lab1` en `out/lab1/`, y cada tabla
indica el archivo del que sale. Las 195 pruebas de `pytest` verifican el código contra referencias (`np.fft`,
`np.convolve`) y propiedades conocidas.

**Tiempos.** Los tiempos de ejecución (Fig. 2 y Fig. 7,
Tabla 2 y Tabla 3) solo son referencias, puesto que dependen del equipo
en el que se haya ejecutado el programa. Como contexto, los datos fueron obtenidos en el siguiente equipo: AMD Ryzen 7
9800X3D, 64 GB de RAM, Windows 11 con Docker Desktop (WSL2) e imagen `python:3.12-slim`. Los valores temporales de
las tablas son para poder representar la tendencia de los diferentes experimentos.

**Bibliotecas auxiliares.** La parte común usa solo NumPy (`np.fft` aparece únicamente en las pruebas y como
referencia de tiempos en la Tarea 2.2). El caso B usa `scipy.ndimage` (máximos locales de la constelación),
`scipy.signal.resample_poly` (solo para audio a 48 kHz, después del FIR propio), `np.fft.rfft` (FFT de cada trama de
la STFT), `scipy.io.wavfile` y FFmpeg (lectura de audio). Matplotlib dibuja las figuras.

## 2. Parte común

### 2.1 Muestreo y aliasing (Tarea 1)

Se muestrearon cosenos de 3, 7, 13 y 23 Hz a $f_s=10$ Hz y se midió su frecuencia aparente en el espectro. Una
senoidal muestreada no cambia si su frecuencia se desplaza en múltiplos de $f_s$, y $f$ y $-f$ dan las mismas
muestras, por lo que toda frecuencia termina en la banda $[0,f_s/2]$ según

$$f_{\text{alias}}(f,f_s)=\begin{cases} r, & r\le f_s/2\\ f_s-r, & r>f_s/2\end{cases}\qquad r=|f| \bmod f_s$$

::: tabla

**Tabla 1.** Frecuencias aparentes (Tarea 1) · `out/lab1/tabla_aliasing.csv`. Columnas: frecuencia real del coseno, tasa de muestreo, alias predicho por `frecuencia_alias` y frecuencia del máximo de `espectro` medido sobre las muestras.

| `f_real_Hz` | `fs_Hz` | `f_alias_predicha_Hz` | `f_espectro_medida_Hz` |
|---|---|---|---|
| 3,0 | 10,0 | 3,0 | 3,0 |
| 7,0 | 10,0 | 3,0 | 3,0 |
| 13,0 | 10,0 | 3,0 | 3,0 |
| 23,0 | 10,0 | 3,0 | 3,0 |

:::

En la Tabla 1 las cuatro frecuencias aparecen en 3 Hz, tanto en la predicción como en la medición.
Esto no es un error, puesto que las frecuencias fueron elegidas para crear este mismo fenómeno que fue explicado
anteriormente. 7 Hz se refleja sobre Nyquist ($10-7=3$), mientras que 13 y 23 Hz se trasladan uno y dos múltiplos
de $f_s$. Además, una prueba con $f$ y $f_s$ aleatorios confirma que el máximo del espectro cae siempre donde predice
la fórmula.

<div class="sola"><figure><img src="../out/lab1/fig1_aliasing_tiempo.png"><figcaption>Fig. 1. 3 y 7 Hz muestreadas a 10 Hz: mismas muestras y mismo espectro.</figcaption></figure></div>

La Fig. 1 muestra lo mismo en el tiempo: las senoidales de 3 y 7 Hz son distintas, pero pasan
por las mismas muestras y dan el mismo espectro, así que con solo las muestras no se puede saber cuál era la original.

### 2.2 DFT, resolución y fuga espectral (Tarea 2)

Se implementó la DFT por su definición, $X[k]=\sum_n x[n]\,e^{-j2\pi kn/N}$, y con ella un espectro de amplitud con
ventana y relleno con ceros opcionales.

::::: figtab

<figure><img src="../out/lab1/fig2_complejidad_dft.png"><figcaption>Fig. 2. Tiempo de la DFT propia y de la FFT de NumPy (log-log).</figcaption></figure>

::: tabla

**Tabla 2.** Tiempos DFT vs FFT (Tarea 2.2) · `out/lab1/tabla_tiempos_dft.csv`. Columnas: largo $N$, mediana del tiempo por llamada de la `dft` propia y de la FFT de referencia, en segundos.

| `n` | `dft_mediana_s` | `fft_numpy_mediana_s` |
|---|---|---|
| 16 | 7,85e-06 | 2,35e-06 |
| 32 | 1,63e-05 | 2,39e-06 |
| 64 | 8,23e-05 | 3,60e-06 |
| 128 | 3,35e-04 | 4,15e-06 |
| 256 | 1,29e-03 | 5,48e-06 |
| 512 | 4,81e-03 | 6,17e-06 |
| 1024 | 2,14e-02 | 9,71e-06 |
| 2048 | 8,59e-02 | 1,56e-05 |
| 4096 | 3,23e-01 | 3,09e-05 |

:::

:::::

Para comparar su costo con el de la FFT de NumPy se midió el tiempo de ambas para $N$ de 16 a 4096, tomando la
mediana de 5 mediciones con la misma señal (Fig. 2 y Tabla 2). La DFT tiene
pendiente 2,00 en escala log-log, que es el 2 de $O(N^2)$: con $N=4096$ tarda 323 ms, contra
31 µs de la FFT. La pendiente de la FFT (0,56) queda bajo 1, puesto que a estos tamaños pesa más el
costo fijo de cada llamada que el cálculo mismo: de $N=16$ a $N=128$ su tiempo solo pasa de 2,3 a
4,1 µs.

<div class="fila"><figure><img src="../out/lab1/fig3_resolucion_espectral.png"><figcaption>Fig. 3. 50 y 52 Hz con T = 0,25; 0,5; 1 y 2 s.</figcaption></figure><figure><img src="../out/lab1/fig4_relleno_ceros.png"><figcaption>Fig. 4. Relleno con ceros (T = 0,25 s): grilla más fina, mismos lóbulos.</figcaption></figure></div>

En cuanto a la resolución, dos tonos de 50 y 52 Hz se observaron durante 0,25 a 2 s
(Fig. 3). La resolución de la DFT es $\Delta f=1/T$, así que para separarlos hace falta un
$\Delta f$ menor que 2 Hz. Con 0,25 s ($\Delta f=4$ Hz) forman un solo pico, con 0,5 s ($\Delta f=2$ Hz) caen en bins
vecinos sin valle entre ellos, y recién desde 1 s aparece un valle en 51 Hz que los separa.

Cabe preguntarse si rellenar con ceros logra lo mismo sin observar más tiempo. La Fig. 4 muestra
que no: con 0,25 s y relleno hasta 8 veces el largo, la grilla pasa de 4 a 0,5 Hz, pero los tonos siguen juntos. El
relleno solo calcula más puntos del mismo espectro, mientras que el ancho de cada pico depende de la duración
observada; es decir, mejora la apariencia, pero no la resolución.

<div class="sola"><figure><img src="../out/lab1/fig5_fuga_y_ventanas.png"><figcaption>Fig. 5. Fuga: el tono de −60 dB solo se ve con Hann.</figcaption></figure></div>

Por último, para estudiar la fuga se observó un tono fuerte de 50 Hz junto a uno débil de 80 Hz (−60 dB) durante
0,51 s (Fig. 5). Esa duración se eligió para que el tono fuerte no complete un número entero de
ciclos (25,5), como pasa en una medición real, y así se produzca fuga. Con ventana rectangular los lóbulos laterales
del tono fuerte tapan al débil, mientras que con Hann la fuga baja (su primer lóbulo lateral está en −31 dB, contra
−13 dB de la rectangular) y el tono de 80 Hz se ve, a cambio de picos más anchos.

### 2.3 Convolución (Tarea 3)

Se implementó la convolución lineal, $y[n]=\sum_k h[k]\,x[n-k]$, de dos formas: directa, sumando productos, y por
FFT, multiplicando espectros con una FFT radix-2 propia. Para que la FFT entregue la convolución lineal, ambas señales
se rellenan con ceros hasta un largo $M$ de al menos $L=N_x+N_h-1$ muestras.

<div class="fila"><figure><img src="../out/lab1/fig6_convolucion_circular_vs_lineal.png"><figcaption>Fig. 6. Convolución circular (M = 64) y lineal; la franja marca el plegado.</figcaption></figure><figure><img src="../out/lab1/fig7_tiempos_convolucion.png"><figcaption>Fig. 7. Tiempo de la convolución directa y por FFT según N_h.</figcaption></figure></div>

Si ese relleno falta ($M<L$), el resultado es una convolución circular: la parte final de la salida no cabe y se suma
sobre el comienzo. En la Fig. 6 ($N_x=64$, $N_h=25$, $M=64$) la franja marca los
índices 0 a 23 que reciben esa cola, y justo ahí la curva circular se separa de la lineal.

::: tabla

**Tabla 3.** Tiempos de convolución (Tarea 3) · `out/lab1/tabla_tiempos_convolucion.csv`. Columnas: largo de la señal, largo del filtro y mediana del tiempo de `convolucion_directa` y de `convolucion_fft`, en segundos.

| `n_x` | `n_h` | `directa_mediana_s` | `fft_propia_mediana_s` |
|---|---|---|---|
| 4096 | 4 | 7,79e-06 | 1,13e-03 |
| 4096 | 8 | 1,42e-05 | 1,10e-03 |
| 4096 | 16 | 2,81e-05 | 1,16e-03 |
| 4096 | 32 | 5,47e-05 | 1,12e-03 |
| 4096 | 64 | 1,09e-04 | 1,23e-03 |
| 4096 | 128 | 2,21e-04 | 1,15e-03 |
| 4096 | 256 | 4,38e-04 | 1,10e-03 |
| 4096 | 512 | 8,82e-04 | 1,12e-03 |
| 4096 | 1024 | 1,73e-03 | 1,13e-03 |
| 4096 | 2048 | 3,53e-03 | 1,13e-03 |

:::

En cuanto a los tiempos, con una señal de 4096 muestras y filtros de 4 a 2048 coeficientes
(Fig. 7 y Tabla 3), la directa crece en proporción al largo del
filtro, mientras que la FFT se mantiene casi constante, puesto que siempre usa $M=8192$. En este equipo, la FFT
conviene desde $N_h=$ 1024 coeficientes.

### 2.4 Filtros FIR por ventana (Tarea 4)

El pasabajos se diseña truncando la respuesta ideal (una sinc) con una ventana y normalizando la ganancia en DC:
$h[n]=h_i[n]\,w[n]/\sum_k h_i[k]\,w[k]$. A partir de él, el pasaaltos se obtiene restándolo a un impulso centrado, el
pasabanda como resta de dos pasabajos y el rechazabanda como complemento del pasabanda. Estos complementos necesitan
un número impar de coeficientes, para que el impulso caiga en el centro. Además, `filtrar` compensa el retardo del
filtro, de $(L-1)/2$ muestras, para que la salida quede alineada con la entrada.

::::: figtab

<figure><img src="../out/lab1/fig8_respuestas_fir.png"><figcaption>Fig. 8. Pasabajos de 21 a 201 coeficientes con tres ventanas.</figcaption></figure>

::: tabla

**Tabla 4.** Pasabajos por ventana, $f_c=100$ Hz, $f_s=1000$ Hz (Tarea 4) · `out/lab1/tabla_filtros_fir.csv`. Columnas: ventana, número de coeficientes, corte, ancho de transición de −1 a −20 dB y atenuación mínima en la banda de rechazo fija de 200 a 500 Hz.

| `ventana` | `n_coef` | `fc_Hz` | `ancho_transicion_Hz` | `atenuacion_rechazo_dB` |
|---|---|---|---|---|
| rect | 21 | 100 | 39,5 | 28,2 |
| hamming | 21 | 100 | 90,2 | 51,1 |
| hann | 21 | 100 | 97,6 | 44,4 |
| rect | 51 | 100 | 18,4 | 36,9 |
| hamming | 51 | 100 | 35,9 | 61,7 |
| hann | 51 | 100 | 38,1 | 68,2 |
| rect | 101 | 100 | 8,6 | 42,4 |
| hamming | 101 | 100 | 17,9 | 65,1 |
| hann | 101 | 100 | 19,1 | 86,2 |
| rect | 201 | 100 | 4,3 | 48,5 |
| hamming | 201 | 100 | 8,9 | 70,6 |
| hann | 201 | 100 | 9,5 | 104,3 |

:::

:::::

Para caracterizarlos se diseñaron pasabajos de 100 Hz ($f_s=1000$ Hz) con 21, 51, 101 y 201 coeficientes y tres
ventanas, y se midió el ancho de transición (de −1 a −20 dB) y el rechazo entre 200 y 500 Hz
(Fig. 8 y Tabla 4). Más coeficientes dan una transición más angosta en las tres
ventanas (con Hamming, de 90,2 Hz con 21 a 8,9 Hz con 201), y la rectangular da la transición más
angosta pero el peor rechazo (con 21: 39,5 Hz y 28,2 dB). En resumen, el largo fija el ancho de la
transición y la ventana fija el rechazo.

Sin embargo, hay un resultado que parece contradecir la teoría. Según la tabla de ventanas de Oppenheim y Schafer,
Hamming rechaza más que Hann (≈ 53 contra ≈ 44 dB), y eso se cumple con 21 coeficientes (51,1 frente a
44,4 dB), pero con 201 gana Hann (104,3 contra 70,6 dB). Esto se debe a que la cifra
teórica se refiere a los lóbulos pegados al corte: con 201 coeficientes la transición es angosta y la banda medida
queda lejos del corte, donde los lóbulos de Hann ya cayeron mucho más que los de Hamming. Por lo tanto, conviene
Hamming si importa rechazar justo después del corte, y Hann si importa lejos de él.

<div class="sola"><figure><img src="../out/lab1/fig9_chirp_filtrado_fir.png"><figcaption>Fig. 9. Chirp antes y después del pasabajos de 100 Hz.</figcaption></figure></div>

Finalmente, se filtró un chirp que sube de 0 a 500 Hz en 2 s con el pasabajos Hamming de 101 coeficientes
(Fig. 9). Como la frecuencia crece con el tiempo, el eje temporal funciona como eje de
frecuencia, y la salida se apaga al cruzar el corte, en $t=$ 0,40 s. La franja naranja marca la transición del
filtro (91,26–109,13 Hz, es decir, 0,365–0,437 s), y las franjas grises marcan los bordes, donde el
filtro ve ceros fuera de la señal.

## 3. Caso B: mini-Shazam

El reconocedor sigue la idea de Wang (2003): se calcula el espectrograma de cada canción, se guardan sus picos más
fuertes (la constelación), se forman pares de picos como huellas y se guardan en un índice. Luego, un fragmento se
reconoce buscando sus huellas en el índice y votando por la canción y la posición donde más coinciden.

### 3.1 Datos

Se descargaron 40 pistas de `fma_small` (FMA, licencias Creative Commons), elegidas con una semilla fija. De ellas,
30 forman el catálogo que se indexa y las otras 10 quedan como externas: no se indexan y sirven para medir si el
sistema "reconoce" canciones que no conoce. Las pruebas automáticas, en cambio, usan canciones sintéticas y no
descargan nada.

### 3.2 Análisis espectral y parámetros

::::: figtab

<figure><img src="../out/lab1/fig16_audio_espectro_musica.png"><figcaption>Fig. 10. Espectro promedio de las 30 canciones, con 4800 Hz y Nyquist marcados.</figcaption></figure>

::: tabla

**Tabla 5.** Energía acumulada de las 30 canciones del catálogo · `out/lab1/tabla_audio_energia_musica.csv`. Columnas: frecuencia límite, porcentaje de energía bajo esa frecuencia (mediana entre canciones) y el de la canción con menos energía en graves.

| `hasta_Hz` | `energia_mediana_pct` | `energia_minima_pct` |
|---|---|---|
| 1000,0 | 92,43 | 12,85 |
| 2000,0 | 97,41 | 14,77 |
| 4800,0 | 99,21 | 18,67 |
| 5512,5 | 99,40 | 19,33 |

:::

:::::

Lo primero fue decidir a qué tasa trabajar, para lo cual se midió dónde está la energía de las canciones del catálogo
(Fig. 10 y Tabla 5). La mediana entre canciones acumula
92,4 % bajo 1 kHz, 99,2 % bajo 4800 Hz y 99,4 % bajo 5512,5 Hz, por lo que se decidió trabajar a
11 025 Hz (Nyquist 5512,5 Hz). Así se conserva casi toda la energía y cada espectrograma procesa la cuarta parte de
las muestras que a 44,1 kHz. El costo es que la canción con menos energía en graves solo tiene 18,7 % bajo
4800 Hz, así que pierde la mayor parte de su información.

::: tabla

**Tabla 6.** FIR antialiasing por tasa de origen (B1) · `out/lab1/tabla_audio_fir.csv`. Columnas: tasa de origen y de destino, coeficientes, corte, desviación máxima de la ganancia en 0–4300 Hz y atenuación mínima desde Nyquist de destino (5512,5 Hz).

| `fs_origen_Hz` | `fs_destino_Hz` | `n_coef` | `corte_Hz` | `desviacion_max_0_4300_dB` | `atenuacion_min_desde_nyquist_dB` |
|---|---|---|---|---|---|
| 22050 | 11025 | 125 | 4800 | 0,0161 | 58,11 |
| 44100 | 11025 | 249 | 4800 | 0,0174 | 58,71 |
| 48000 | 11025 | 271 | 4800 | 0,0174 | 58,71 |

:::

Ahora bien, al bajar la tasa todo lo que esté sobre 5512,5 Hz se plegaría (Tarea 1), así que antes se aplica el
pasabajos Hamming propio (B1). Su corte se fijó en 4800 Hz, lo que deja 712,5 Hz de margen hasta Nyquist para la
transición del filtro y conserva el 99,2 % de la energía. Su largo es el impar
$L=\lceil 4f_{s,\text{origen}}/712{,}5\rceil$ (125, 249 y 271 coeficientes para 22,05, 44,1 y
48 kHz), puesto que el pico central de la respuesta de Hamming mide $4f_s/L$ de ancho y con este largo la transición
cabe en el margen. Se escogió Hamming porque rechaza más cerca del corte (Tarea 4). La Tabla 6
confirma el diseño en las tres tasas: la ganancia hasta 4300 Hz se desvía a lo más 0,017 dB y todo lo que se
plegaría se atenúa al menos 58,1 dB.

::::: figtab

<figure><img src="../out/lab1/fig10_audio_aliasing.png"><figcaption>Fig. 11. Diezmado de 44,1 kHz a 11 025 Hz con y sin FIR.</figcaption></figure>

::: tabla

**Tabla 7.** Diezmado de 44,1 kHz a 11 025 Hz con y sin FIR (B1) · `out/lab1/tabla_audio_aliasing.csv`. Columnas: tono generado, frecuencia donde aparece tras diezmar, amplitud antes de diezmar, sin FIR y con FIR, y la atenuación del FIR en dB.

| `tono_Hz` | `aparente_Hz` | `amp_original` | `amp_sin_fir` | `amp_con_fir` | `atenuacion_dB` |
|---|---|---|---|---|---|
| 1000 | 1000 | 1,0000 | 1,0000 | 0,999657 | 0,003 |
| 7000 | 4025 | 1,0000 | 1,0000 | 0,000216 | 73,300 |

:::

:::::

Para probarlo con señales, un tono de 1000 Hz y otro de 7000 Hz a 44,1 kHz se bajaron a 11 025 Hz con y sin el FIR
(Fig. 11 y Tabla 7). Sin filtro, el de 7000 Hz aparece como un tono falso
en 4025 Hz con amplitud 1,00; con el FIR baja a 2,16e-04 (73,3 dB menos), y el de 1000 Hz conserva su
amplitud (0,9997).

::::: figtab

<figure><img src="../out/lab1/fig11_audio_stft.png"><figcaption>Fig. 12. Espectrogramas con N = 1024, 2048 y 4096.</figcaption></figure>

::: tabla

**Tabla 8.** Parámetros de la STFT (B2) · `out/lab1/tabla_audio_stft.csv`. Columnas: largo de trama y salto en muestras, resolución en frecuencia, duración de trama y de salto, solapamiento, número de máximos y su ubicación entre 430 y 465 Hz en la señal de prueba con tonos de 440 y 455 Hz.

| `n_fft` | `salto` | `delta_f_Hz` | `ventana_ms` | `salto_ms` | `solapamiento_pct` | `n_picos_430_465_Hz` | `picos_430_465_Hz` |
|---|---|---|---|---|---|---|---|
| 1024 | 256 | 10,77 | 92,9 | 23,2 | 75 | 1 | 441,43 |
| 2048 | 512 | 5,38 | 185,8 | 46,4 | 75 | 2 | 441.43 457.58 |
| 4096 | 1024 | 2,69 | 371,5 | 92,9 | 75 | 2 | 438.74 454.89 |

:::

:::::

Con la señal ya preparada, se calcula el espectrograma (B2): la DFT de tramas cortas con ventana de Hann, desplazadas
en $H$ muestras, $Z[k,m]=\sum_n x[n+mH]\,w[n]\,e^{-j2\pi kn/N}$. Una trama más larga separa mejor en frecuencia, pero
ubica peor en el tiempo, así que se probaron tres largos con una señal que tiene dos tonos cercanos, de 440 y 455 Hz
(Fig. 12 y Tabla 8). Con $N=1024$ se ve 1 pico y con $N=2048$ se ven
2. $N=4096$ también los separa, pero su trama dura 371,5 ms y su salto se duplica, lo que empeora
la precisión con que se estima el inicio del fragmento. Por eso se eligió $N=2048$ con $H=512$, es decir,
5,38 Hz entre bins y saltos de 46,4 ms.

<div class="fila"><figure><img src="../out/lab1/fig13_audio_pares.png"><figcaption>Fig. 13. Constelación de una consulta sintética y pares de sus primeros picos.</figcaption></figure><figure><img src="../out/lab1/fig17_audio_constelacion_real.png"><figcaption>Fig. 14. Constelación de una canción real: no hay picos sobre ~4,8 kHz (corte del FIR).</figcaption></figure></div>

A partir del espectrograma se arma la constelación y las huellas (B3 y B4). Un pico es el punto más fuerte de su
vecindad, y se guardan hasta 6 por trama. Cada pico (ancla) se empareja con hasta 8 picos posteriores cercanos, y cada
par forma una huella: (frecuencia 1, frecuencia 2, distancia en tiempo). Como la huella usa distancias y no tiempos
absolutos, un fragmento tomado de cualquier punto de la canción produce las mismas huellas. La
Fig. 13 muestra los picos de una consulta sintética y los pares que forman, mientras que en una
canción real (Fig. 14) no hay picos sobre unos 4,8 kHz, puesto que el FIR de B1 eliminó
esa banda.

Continuando, sobre la vecindad, se usaron ±4 bins y ±2 tramas (±21,53 Hz y ±92,88 ms). Con la ventana de Hann, un
tono ocupa unos ±2 bins y su primer lóbulo lateral queda dentro de ±4, así que cada tono deja un solo pico. Del mismo
modo, como las tramas se solapan en 75 %, un mismo sonido aparece en unas 4 tramas seguidas, y ±2 tramas lo reducen a
un pico. En cambio, el umbral de −35 dB, los 6 picos por trama y los 8 pares por ancla son valores iniciales (Wang usa
del orden de 10 pares por ancla) que no se ajustaron por separado, sino que la evaluación de la Sección 3.4 los valida
en conjunto.

<div class="sola"><figure><img src="../out/lab1/fig14_audio_votos.png"><figcaption>Fig. 15. Votos por desfase: la canción correcta concentra sus votos.</figcaption></figure></div>

Para reconocer (B5), cada huella que coincide propone un desfase entre la canción y el fragmento. En la canción
correcta muchas coincidencias proponen el mismo desfase, mientras que en las demás las coincidencias son casuales y se
reparten. En la consulta de la Fig. 15, por ejemplo, la canción correcta reúne 3 votos en
un desfase que estima un inicio de 2,554 s, para un inicio real de 2,529 s.

Con esto, la regla de decisión acepta la canción más votada si tiene al menos 3 votos y al menos el doble que la
segunda; si no, el sistema se abstiene en vez de arriesgar una respuesta. El mínimo de 3 lo fijó el grupo para que una
o dos coincidencias sueltas no decidan. El doble, en cambio, responde a que los votos casuales crecen con la duración
del fragmento, así que un mínimo fijo no basta; este valor se eligió con el experimento que se presenta al final de
la Sección 3.4.

### 3.3 Pruebas con canciones sintéticas (B7)

::: tabla

**Tabla 9.** Reconocimiento con el catálogo sintético (B7) · `out/lab1/tabla_audio_reconocimiento.csv`. Columnas: canción de la consulta y la reconocida, inicio real y estimado, duración del fragmento, SNR (vacío = sin ruido), acierto, votos del desfase ganador y error absoluto del inicio.

| `cancion_real` | `cancion_predicha` | `inicio_real_s` | `inicio_estimado_s` | `duracion_s` | `snr_dB` | `acierto` | `votos` | `error_abs_ms` |
|---|---|---|---|---|---|---|---|---|
| sintetica_1 | sintetica_1 | 0,000 | 0,000 | 3 | — | True | 7 | 0,0 |
| sintetica_1 | sintetica_1 | 2,529 | 2,554 | 3,5 | — | True | 3 | 25,2 |
| sintetica_1 | sintetica_1 | 5,117 | 5,108 | 3,2 | 15 | True | 7 | 8,6 |
| sintetica_2 | sintetica_2 | 0,000 | 0,000 | 3 | — | True | 7 | 0,0 |
| sintetica_2 | sintetica_2 | 2,646 | 2,647 | 3,5 | — | True | 6 | 1,1 |
| sintetica_2 | sintetica_2 | 5,700 | 5,712 | 3,2 | 15 | True | 3 | 12,1 |
| sintetica_3 | sintetica_3 | 0,000 | 0,000 | 3 | — | True | 7 | 0,0 |
| sintetica_3 | sintetica_3 | 2,763 | 2,786 | 3,5 | — | True | 3 | 23,4 |
| sintetica_3 | sintetica_3 | 6,283 | 6,269 | 3,2 | 15 | True | 3 | 13,6 |
| sintetica_4 | sintetica_4 | 0,000 | 0,000 | 3 | — | True | 7 | 0,0 |
| sintetica_4 | sintetica_4 | 2,880 | 2,879 | 3,5 | — | True | 8 | 0,7 |
| sintetica_4 | sintetica_4 | 6,866 | 6,873 | 3,2 | 15 | True | 7 | 7,1 |

:::

Antes de usar música real, el sistema se probó con 4 canciones sintéticas (secuencias de notas generadas con una
semilla). Las 12 consultas, desplazadas, de distinto largo y algunas con ruido, se reconocieron todas (12/12),
con un error de inicio medio de 7,66 ms y máximo de 25,22 ms, menor que un salto de trama
(Tabla 9). Las pruebas de integración repiten esto con otra semilla y además comprueban
que se rechazan consultas vacías, de silencio o de canciones que no están en el índice.

### 3.4 Evaluación con música real (B6)

::: captabla

**Tabla 10.** Resultados por condición con la regla elegida (resumen de `out/lab1/tabla_audio_b6.csv`).

:::

| Duración | SNR | Exactitud | Abstenciones | Equivocadas | Inicio a < 0,1 s | Error mediano | Error máximo |
|---|---|---|---|---|---|---|---|
| 2 s | 10 dB | 100,0 % | 0 | 0 | 87,8 % | 11,5 ms | 22,0 s |
| 2 s | 0 dB | 96,7 % | 3 | 0 | 82,8 % | 11,6 ms | 22,0 s |
| 2 s | -5 dB | 92,2 % | 7 | 0 | 80,7 % | 11,6 ms | 22,0 s |
| 5 s | 10 dB | 100,0 % | 0 | 0 | 92,2 % | 12,2 ms | 20,0 s |
| 5 s | 0 dB | 100,0 % | 0 | 0 | 91,1 % | 12,2 ms | 22,5 s |
| 5 s | -5 dB | 100,0 % | 0 | 0 | 91,1 % | 12,2 ms | 22,5 s |
| 10 s | 10 dB | 100,0 % | 0 | 0 | 95,6 % | 13,6 ms | 11,0 s |
| 10 s | 0 dB | 100,0 % | 0 | 0 | 90,0 % | 14,7 ms | 12,0 s |
| 10 s | -5 dB | 100,0 % | 0 | 0 | 91,1 % | 13,6 ms | 15,2 s |

De cada canción del catálogo se tomaron 3 fragmentos de 2, 5 y 10 s en posiciones al azar, y cada uno se probó con
ruido blanco a 10, 0 y −5 dB, con lo que se obtienen 1080 consultas en total (Tabla 10). La exactitud es
la fracción de consultas con la canción correcta, y abstenerse cuenta como fallo.

<div class="sola"><figure><img src="../out/lab1/fig15_audio_b6.png"><figcaption>Fig. 16. Exactitud y aciertos con inicio a menos de 0,1 s por condición.</figcaption></figure></div>

Como muestra la Fig. 16, el sistema nunca devolvió una canción equivocada (0 en total):
cuando no está seguro, se abstiene. Las abstenciones están solo en fragmentos de 2 s con ruido de 0 y −5 dB, donde
sobreviven menos picos, y con 5 y 10 s acierta todo. El error mediano del inicio (11,5–14,7 ms) es menor
que medio salto, aunque el error máximo llega a segundos, lo que se analiza en la Sección 4.

::: captabla

**Tabla 11.** Exactitud y falsos positivos según la razón exigida (resumen de `out/lab1/tabla_audio_b6_sensibilidad.csv`).

:::

| Razón mínima | Exactitud 2 s | FP 2 s | FP 5 s | FP 10 s |
|---|---|---|---|---|
| 1,0 | 98,5 % | 46,7 % | 55,6 % | 66,7 % |
| 1,5 | 97,4 % | 11,1 % | 6,7 % | 5,6 % |
| 2,0 | 96,3 % | 0,0 % | 1,1 % | 1,1 % |
| 3,0 | 86,7 % | 0,0 % | 0,0 % | 0,0 % |

Para elegir la regla, las mismas consultas, más las de las 10 canciones externas, se decidieron exigiendo que la
ganadora tenga de 1 a 3 veces los votos de la segunda (Tabla 11, donde FP es el porcentaje de consultas externas
que el sistema "reconoce" por error). Con razón 1, que equivale a la regla original del grupo (3 votos y sin empate),
el sistema reconoce canciones que no tiene en 46,7–66,7 % de los casos, y más mientras más largo es
el fragmento. Con razón 3 ya no hay falsos positivos, pero la exactitud en 2 s baja a 86,7 %. Por eso se eligió
la razón 2, que deja los falsos positivos en ≤ 1,1 % con 96,3 % de exactitud en 2 s. Como limitación,
la razón se eligió con las mismas consultas que se evalúan; lo correcto habría sido separar unas canciones para
ajustar y otras para evaluar.

## 4. Discusión crítica

El resultado más llamativo es el error máximo del inicio, que llega a 22,5 s aun con la canción correcta. De
los 800 aciertos, 86 tienen error ≥ 0,1 s, y 2 canciones concentran 41 de ellos. En esas
dos, los errores valen 5,5; 11,0; 16,5 y 22,0 s (múltiplos de 5,5 s) en una y 2,5; 5,0; 10,0; 12,5; 20,0 y 22,5 s (múltiplos de 2,5 s) en la otra, que es justo lo que produce un loop o un estribillo:
el fragmento aparece varias veces en la canción y el sistema elige otra repetición. Por eso se reporta la mediana y
no el promedio.

Por otro lado, los fragmentos cortos y ruidosos son el punto débil: a 2 s y −5 dB hay 7 abstenciones de
90. Además, solo se probó ruido blanco, y un ruido concentrado donde está la energía de la música (voces, un
bar) no se evaluó y podría afectar más. Tampoco hay invariancia a tono ni a tempo, puesto que las huellas usan bins y
tramas exactos, y una versión acelerada o transpuesta no coincidiría.

En cuanto a las decisiones de diseño, bajar a 11 025 Hz hace perder información a las canciones con mucha energía en
agudos, aunque a cambio el espectrograma es 4 veces más barato y en estas mediciones no hubo ninguna canción
equivocada. Asimismo, el umbral de picos, los picos por trama y los pares por ancla no se barrieron uno por uno, y un
ajuste fino podría bajar las abstenciones en 2 s. Finalmente, la prueba opcional con una grabación de celular no se
realizó.

## 5. Conclusiones

En la parte común se decidió medir cada fenómeno con un experimento diseñado para provocarlo: frecuencias que se
confunden al muestrear, tonos a 2 Hz de distancia, una duración que no completa ciclos enteros y una convolución sin
relleno suficiente. En el caso B se decidió trabajar a 11 025 Hz con un antialiasing Hamming de corte 4800 Hz,
espectrogramas de 2048 muestras con saltos de 512, una vecindad de picos de ±4 bins y ±2 tramas, y exigir el doble de
votos que la segunda canción. Con eso, el mini-Shazam acierta en al menos 92,2 % de las consultas de música
real en las nueve condiciones, sin respuestas equivocadas.

Más allá de los números, el laboratorio dejó varios aprendizajes. El primero es que varios resultados no fueron los
que la teoría hace esperar a primera vista: rellenar con ceros da un espectro más suave pero no más resolución, la FFT
no mostró la pendiente de $N\log N$ porque a estos tamaños manda el costo fijo de cada llamada, y Hann rechazó más que
Hamming con filtros largos, al revés de la tabla teórica. En los tres casos la explicación apareció al mirar qué medía realmente cada
experimento, y no al repetir la teoría.

También cometimos errores que obligaron a corregir el trabajo. La primera versión de la figura de convolución
circular casi no mostraba el plegado, y hubo que cambiar la señal de prueba para que la cola cayera de forma visible
sobre el comienzo. Las primeras mediciones de tiempo usaban una sola ejecución y cambiaban de una corrida a otra, y
aprendimos a descartar una primera ejecución de calentamiento y a tomar la mediana de varias repeticiones. El error
más importante fue la regla original de votos: parecía razonable, pero con canciones externas reconoce entre
46,7 y 66,7 % de canciones que no están en el catálogo. Ese problema solo aparece al medir falsos
positivos, y por eso la regla final exige el doble de votos.

Por último, reconocemos lo que quedó pendiente. La razón 2 se eligió con las mismas consultas que se evalúan, varios
parámetros de la constelación no se ajustaron uno por uno, solo se probó ruido blanco y no se hizo la prueba con una
grabación real. La principal lección es que un sistema que funciona con señales sintéticas no está listo hasta que se
prueba con datos reales y con casos que deberían fallar.

**Referencias.** A. Wang, "An Industrial-Strength Audio Search Algorithm", ISMIR 2003. A. V. Oppenheim y R. W.
Schafer, *Discrete-Time Signal Processing*, 3.ª ed., Pearson, 2010. M. Defferrard et al., "FMA: A Dataset for Music
Analysis", ISMIR 2017.
