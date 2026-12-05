# Informe Laboratorio 1 · Unidades 1–2: Del Muestreo al Filtrado

**Curso:** Procesamiento de Señales e Imágenes (13318) · 2-2026  
**Universidad de Santiago de Chile (USACH)**  
**Integrantes:** Alexander Eastman, Juan Campos, Francisco Briones  

---

## 1. Objetivo

Desarrollar desde cero, utilizando exclusivamente operaciones vectoriales y matriciales en `NumPy`, las herramientas fundamentales de procesamiento digital de señales de la parte común del Laboratorio 1.
1. **Muestreo uniforme y fenómeno de aliasing** en el dominio del tiempo y de la frecuencia.
2. **Transformada Discreta de Fourier (DFT / IDFT)** por definición $O(N^2)$, análisis de complejidad computacional frente a la FFT $O(N \log N)$, límite físico de resolución espectral, interpolación por relleno con ceros (*zero-padding*) y control de fuga espectral mediante funciones de ventana.
3. **Convolución lineal discreta** implementada tanto de forma directa en el dominio del tiempo $O(N_x \cdot N_h)$ como en el dominio de la frecuencia vía el teorema de la convolución y un algoritmo FFT radix-2 propio $O(M \log_2 M)$, contrastando el efecto del *aliasing* temporal (convolución circular) cuando se omite el relleno con ceros.

4. **Filtros FIR por ventana**, con caracterización en frecuencia y aplicación a un chirp.

---

## 2. Parte Común 1 · Muestreo y Aliasing

### 2.1 Deducción y justificación matemática de `frecuencia_alias(f, fs)`

Considérese una señal senoidal continua de frecuencia real $f \ge 0$ muestreada uniformemente a una tasa $f_s = 1 / T_s$ en los instantes $t_n = n / f_s$ ($n = 0, 1, \dots, N-1$):

$$x[n] = \cos(2\pi f t_n) = \cos\left(2\pi \frac{f}{f_s} n\right)$$

En tiempo discreto, las frecuencias están definidas módulo $f_s$ debido a la periodicidad de los armónicos discretos ($\cos(2\pi (f \pm k f_s) n / f_s) = \cos(2\pi f n / f_s \pm 2\pi k n) = \cos(2\pi f n / f_s)$ para todo $k \in \mathbb{Z}$). Para un coseno de fase cero, la paridad del coseno hace equivalentes las frecuencias discretas de signo opuesto. Para una senoide con fase arbitraria, la reflexión también cambia el signo de la fase en su representación.

Sea el residuo modular en el primer período $[0, f_s)$:

$$r = |f| \bmod f_s \in [0, f_s)$$

- **Caso 1 ($0 \le r \le f_s / 2$):** El residuo ya es una frecuencia en la primera zona de Nyquist y $f_{\mathrm{alias}}=r$.
- **Caso 2 ($f_s / 2 < r < f_s$):** La componente supera la frecuencia de Nyquist $f_s / 2$. Al escribir $r = f_s - (f_s - r)$, tenemos:
  $$\cos\left(2\pi \frac{r}{f_s} n\right) = \cos\left(2\pi n - 2\pi \frac{f_s - r}{f_s} n\right) = \cos\left(2\pi \frac{f_s - r}{f_s} n\right)$$
  donde $0 < f_s - r < f_s / 2$. Por lo tanto, la frecuencia se refleja especularmente (plegado o *folding*) respecto a $f_s / 2$, de acuerdo con la expresión implementada por el paquete.

$$f_{\text{alias}}(f, f_s) = \begin{cases} r, & \text{si } r \le \dfrac{f_s}{2} \\[6pt] f_s - r, & \text{si } r > \dfrac{f_s}{2} \end{cases}, \quad \text{con } r = |f| \bmod f_s$$

### 2.2 Decisiones de implementación en `muestreo.py`

Se usa $N=\operatorname{round}(f_s T)$, con empate al entero par. Si $f_s T$ no es entero, la duración efectiva del registro es $N/f_s$. Los tiempos son $n/f_s$, desde cero hasta $(N-1)/f_s$ para un registro no vacío, con separación nominal $1/f_s$. Se admite duración cero. La función vectorizada debe devolver un arreglo 1D real y finito de la misma forma que el eje temporal.

La frecuencia aparente identifica una clase de frecuencias equivalentes por el muestreo. Recuperar la frecuencia original exige información adicional, como conocer de antemano que está estrictamente por debajo de Nyquist. En Nyquist, una senoide puede perder información de fase y el tono seno $\sin(\pi n)$ se anula en todas las muestras. Para $N$ muestras con DFT de largo $N$, el bin más próximo a una frecuencia interior queda a lo sumo a medio paso $f_s/N$. El máximo de un espectro finito también depende de la fuga y de la proximidad a DC o Nyquist. La prueba aleatoria admite un paso para el máximo observado. Otra prueba genera tonos coherentes y comprueba que el pico cae en el bin exacto.

### 2.3 Resultados experimentales: Tabla de frecuencias aparentes y gráfico temporal

Al muestrear senoidales de frecuencias $f \in \{3, 7, 13, 23\}\text{ Hz}$ con una frecuencia de muestreo $f_s = 10\text{ Hz}$ (frecuencia de Nyquist $f_N = f_s / 2 = 5\text{ Hz}$), todas ellas se pliegan exactamente sobre la misma frecuencia aparente de $3.0\text{ Hz}$:

| Frecuencia real $f$ $[\text{Hz}]$ | Frecuencia de muestreo $f_s$ $[\text{Hz}]$ | Residuo $r = f \bmod f_s$ $[\text{Hz}]$ | $f_{\text{alias}}$ predicha $[\text{Hz}]$ | $f_{\text{pico}}$ medida en espectro $[\text{Hz}]$ | Explicación física del plegado |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $3.0$ | $10.0$ | $3.0$ | $3.00$ | $3.00$ | Cumple Nyquist ($f < 5\text{ Hz}$), sin aliasing. |
| $7.0$ | $10.0$ | $7.0$ | $3.00$ | $3.00$ | Reflexión sobre Nyquist: $f_s - r = 10 - 7 = 3\text{ Hz}$. |
| $13.0$ | $10.0$ | $3.0$ | $3.00$ | $3.00$ | Traslación de $1\cdot f_s$: $13 - 10 = 3\text{ Hz}$. |
| $23.0$ | $10.0$ | $3.0$ | $3.00$ | $3.00$ | Traslación de $2\cdot f_s$: $23 - 20 = 3\text{ Hz}$. |

En la **Figura 1** (`out/lab1/fig1_aliasing_tiempo.png`) se observa cómo las señales continuas $\cos(2\pi \cdot 3t)$ y $\cos(2\pi \cdot 7t)$ oscilan a velocidades distintas entre los instantes de muestreo, pero se intersectan exactamente en cada instante $t_n = n / 10\text{ s}$, produciendo secuencias discretas idénticas al nivel de precisión de máquina (`np.allclose(x1, x2) == True`) y el mismo espectro unilateral con pico en $3\text{ Hz}$.

La tabla se vuelve a generar en [tabla_aliasing.csv](../out/lab1/tabla_aliasing.csv).

![Figura 1: Aliasing en el tiempo y en el espectro](../out/lab1/fig1_aliasing_tiempo.png)

---

## 3. Parte Común 2 · DFT, Resolución y Fuga Espectral

### 3.1 Formulación y decisiones de diseño en `dft.py`

La Transformada Discreta de Fourier (DFT) directa e inversa de una secuencia finita de largo $N$ están definidas por:

$$X[k] = \sum_{n=0}^{N-1} x[n] \, e^{-j \frac{2\pi}{N} k n}, \qquad x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k] \, e^{+j \frac{2\pi}{N} k n}$$


La DFT y su inversa evalúan la definición con productos matriz-vector por bloques de filas. Ambas conservan el coste $O(N^2)$. Para $N=4096$ cada bloque contiene hasta $2^{20}$ elementos complejos. La inversa cambia el signo del exponente y divide por $N$. Parseval se verifica sobre la DFT bilateral como $\sum_n |x[n]|^2=\sum_k |X[k]|^2/N$.

El espectro de amplitud de una señal real transforma $x[n]w[n]$, con relleno hasta $M$ si se pide. Los bins se ubican en $kf_s/M$. Se divide el módulo por $\sum w[n]$ para compensar la ganancia coherente $\sum w[n]/N$. Para una ventana rectangular el divisor es $N$. Los pares conjugados se representan duplicando la amplitud de cada bin positivo interior. DC y el bin de Nyquist, cuando $M$ es par, se toman una vez. La suma de la ventana se calcula sobre las muestras observadas y se conserva al añadir ceros. Esta escala expresa amplitudes en las unidades de la señal. La amplitud estimada de un tono entre bins sigue siendo sensible a la ventana y a la fuga.

### 3.2 Complejidad computacional y comparación de tiempos

Se comparan ambos métodos para $N=2^4,\ldots,2^{12}$ con las mismas señales por tamaño y semilla fija. Tras un lote de calentamiento se mide la mediana del tiempo por llamada de cinco lotes, con una llamada por lote para la DFT propia y 32 para la referencia rápida. El CLI guarda las medianas en segundos en [tabla_tiempos_dft.csv](../out/lab1/tabla_tiempos_dft.csv) y muestra pendientes empíricas ajustadas desde $N=128$. La DFT por definición tiene coste cuadrático. La FFT tiene coste $O(N\log N)$, por lo que su pendiente logarítmica no es una constante exacta. El entorno y los tamaños medidos también influyen.

La regla general del enunciado reserva la FFT de NumPy para pruebas, y la tarea 2.2 pide medirla. Para permitir la regeneración por CLI y Compose, la referencia se llama desde el módulo de medición y se usa solo para cronometrar. La DFT, el espectro y las convoluciones emplean sus algoritmos propios. Esta decisión de implementación queda sujeta a confirmación docente.

![Figura 2: Complejidad temporal DFT vs FFT](../out/lab1/fig2_complejidad_dft.png)

### 3.3 Resolución espectral ($\Delta f = 1/T$) y separación de dos tonos cercanos

Se analizó la suma de dos tonos puros de igual amplitud en $f_1 = 50\text{ Hz}$ y $f_2 = 52\text{ Hz}$ ($\Delta f_{\text{tonos}} = 2\text{ Hz}$) muestreados a $f_s = 1000\text{ Hz}$ con duraciones $T \in \{0.25, 0.5, 1.0, 2.0\}\text{ s}$:

1. **$T = 0.25\text{ s}$ ($N = 250$, $\Delta f = 1/T = 4.0\text{ Hz}$):** Como el espaciamiento de la grilla espectral ($\Delta f = 4\text{ Hz}$) es el doble de la separación entre tonos ($2\text{ Hz}$), los lóbulos principales de ambos tonos se fusionan en un único pico ancho entre $48$ y $52\text{ Hz}$. **No es posible resolverlos.**
2. **$T = 0.50\text{ s}$ ($N = 500$, $\Delta f = 1/T = 2.0\text{ Hz}$):** Estamos exactamente en el límite de Rayleigh ($\Delta f = 2\text{ Hz}$). Los tonos caen en dos bins adyacentes ($50\text{ Hz}$ y $52\text{ Hz}$) sin un bin intermedio que forme un valle entre ellos.
3. **$T = 1.0\text{ s}$ ($\Delta f = 1.0\text{ Hz}$) y $T = 2.0\text{ s}$ ($\Delta f = 0.5\text{ Hz}$):** Con $\Delta f \le 1.0\text{ Hz}$, existe al menos un bin intermedio ($51\text{ Hz}$) donde la amplitud cae a cero, **separándose nítidamente ambos picos**. En este experimento aparece un valle visible desde 1 s con la grilla sin relleno. La duración requerida depende de la ventana, la relación entre tonos y el criterio de separación.

![Figura 3: Resolución espectral en función de la duración T](../out/lab1/fig3_resolucion_espectral.png)

### 3.4 Relleno con ceros (*Zero-Padding*): ¿Mejora la resolución o solo la apariencia?

Al repetir el experimento con $T = 0.25\text{ s}$ ($N = 250$) pero rellenando con ceros hasta `nfft = 8N = 2000` (**Figura 4**), el paso entre muestras en frecuencia disminuye de $4\text{ Hz}$ a $f_s / \text{nfft} = 0.5\text{ Hz}$. Sin embargo, **los dos tonos de $50$ y $52\text{ Hz}$ siguen fundidos en una sola campana y no se separan**.

El registro de $N$ muestras con ventana rectangular tiene un lóbulo principal de ancho entre primeros ceros $2f_s/N=2/T=8$ Hz. El relleno toma más muestras de la misma DTFT y deja intacto ese ancho.

![Figura 4: Efecto del relleno con ceros en T = 0.25 s](../out/lab1/fig4_relleno_ceros.png)

### 3.5 Fuga espectral (*Spectral Leakage*) y comparación de ventanas (Rectangular vs Hann)

Se sintetizó una señal compuesta por un tono fuerte en $f_1 = 50\text{ Hz}$ de amplitud $A_1 = 1.0$ ($0\text{ dB}$) y un tono débil en $f_2 = 80\text{ Hz}$ de amplitud $A_2 = 10^{-3}$ ($-60\text{ dB}$), muestreada a $f_s = 1000\text{ Hz}$ durante $T = 0.51\text{ s}$ ($N = 510$ muestras, de modo que el tono de $50\text{ Hz}$ contiene $25.5$ ciclos no enteros en la ventana, situación típica en adquisiciones reales no sincronizadas).

La rectangular produce un lóbulo principal más angosto y lóbulos laterales más altos. Hann reduce la fuga del tono de 50 Hz y deja visible el tono débil cerca de 80 Hz, a costa de un lóbulo principal más ancho. La figura usa $20\log_{10}(\mathrm{amp})$ respecto de una unidad de amplitud, con el espectro calibrado por la suma de cada ventana. El nivel nominal del tono débil es −60 dB. El valor de la mezcla en el bin próximo a 80 Hz incluye la fuga residual y el error de muestreo en frecuencia.

![Figura 5: Fuga espectral y detección de tono débil con ventana de Hann](../out/lab1/fig5_fuga_y_ventanas.png)

---

## 4. Parte Común 3 · Convolución Directa y por FFT

### 4.1 Métodos de resolución y decisiones de implementación en `convolucion.py`

Dadas una señal $x[n]$ de largo $N_x$ y una respuesta al impulso $h[n]$ de largo $N_h$, su convolución lineal completa tiene largo $L = N_x + N_h - 1$:

$$y[n] = (x * h)[n] = \sum_{k=0}^{N_h - 1} h[k] \, x[n - k], \qquad n = 0, 1, \dots, N_x + N_h - 2$$

1. **Convolución directa (`convolucion_directa`):** Se implementó acumulando para cada coeficiente $h[k]$ la versión desplazada y escalada `y[k : k + n_x] += h[k] * x`. Esto ejecuta exactamente $N_x \cdot N_h$ multiplicaciones y sumas ($O(N_x \cdot N_h)$) aprovechando la vectorización en memoria contigua de `NumPy` sobre $x$.
2. **Convolución por FFT (`convolucion_fft`):** Se implementó desde cero el algoritmo **Cooley-Tukey radix-2 iterativo (`_fft_radix2`)** en `NumPy` puro. La permutación inicial de inversión de bits (*bit-reversal*) se resuelve remodelando el arreglo en $p = \log_2 M$ ejes binarios `(2, 2, ..., 2)` y transponiéndolo con `.T`, seguido de $p$ etapas vectorizadas de mariposas que alcanzan complejidad $O(M \log_2 M)$. Para obtener la convolución lineal mediante el teorema de la convolución, ambos vectores se rellenan con ceros hasta $M = 2^{\lceil \log_2(N_x + N_h - 1) \rceil}$, se calcula $Y[k] = \text{FFT}(x_{\text{pad}}) \cdot \text{FFT}(h_{\text{pad}})$, se aplica la IFFT y se recortan las primeras $L$ muestras reales.

### 4.2 Convolución circular vs lineal: ¿Qué ocurre si no se rellena con ceros?

El producto punto a punto de dos DFTs de tamaño $M$ calcula la **convolución circular** módulo $M$:

$$y_{\text{circ}}[n] = \sum_{k=0}^{M-1} x[k] \, h[(n - k) \bmod M]$$

El auxiliar usa $M=2^{\lceil\log_2\max(N_x,N_h)\rceil}$ para poder aplicar radix-2 y devuelve las $M$ muestras de un período. La relación con la salida lineal de largo $L$ es $y_{\rm circ}[n]=\sum_{q\in\mathbb{Z}} y[n+qM]$. Cuando $M<L$, se suman los índices de la cola que tienen el mismo residuo módulo $M$. En la Figura 6, $N_x=64$, $N_h=25$ y $M=64$. La franja indica los índices $0$ a $L-1-M=23$ que pueden recibir términos de la cola. El plegado efectivo depende de qué muestras de la cola sean distintas de cero.

![Figura 6: Convolución circular vs lineal](../out/lab1/fig6_convolucion_circular_vs_lineal.png)

### 4.3 Comparación de tiempos de ejecución en función del largo del filtro $N_h$

Se mantiene $N_x=4096$ y se prueban filtros de 4 a 2048 coeficientes en potencias de dos. Se usa semilla fija, una llamada de calentamiento y la mediana de cinco llamadas por algoritmo y tamaño. El CLI guarda tamaños y medianas en segundos en [tabla_tiempos_convolucion.csv](../out/lab1/tabla_tiempos_convolucion.csv).

Con $N_x$ fijo el costo de la directa crece linealmente en $N_h$. Todos los tamaños ensayados usan $M=8192$ en la FFT propia. Los valores de la Figura 7 permiten acotar el cruce entre tamaños consecutivos si cambia el ganador. Ese intervalo depende de la máquina, las implementaciones y las condiciones de ejecución.

![Figura 7: Comparación de tiempos de convolución según el largo del filtro](../out/lab1/fig7_tiempos_convolucion.png)

---

## 5. Parte Común 4 · Filtros FIR por ventana (sección provisional)

### 5.1 Diseño y compensación de retardo

Sea $L$ el número de coeficientes y $M=(L-1)/2$ el centro del filtro. Con la convención
$\operatorname{sinc}(u)=\sin(\pi u)/(\pi u)$ y $r=2f_c/f_s$, se calcula un prototipo ideal
$h_i[n]=r\operatorname{sinc}(r(n-M))$, con $n=0,\ldots,L-1$. La ventana simétrica $w[n]$
trunca y pondera ese prototipo. El pasabajos de ganancia unitaria en DC queda dado por

$$h_{\mathrm{PB}}[n]=\frac{h_i[n]w[n]}{\sum_{k=0}^{L-1}h_i[k]w[k]}.$$

Con la misma ventana y longitud, las demás respuestas se construyen como

$$\begin{aligned}
h_{\mathrm{PA}}[n] &= \delta[n-M]-h_{\mathrm{PB},f_c}[n],\\
h_{\mathrm{PBa}}[n] &= h_{\mathrm{PB},f_2}[n]-h_{\mathrm{PB},f_1}[n],\\
h_{\mathrm{RBa}}[n] &= \delta[n-M]-h_{\mathrm{PBa}}[n].
\end{aligned}$$

En los complementos, $M$ debe ser entero para situar $\delta[n-M]$ en una muestra. Además,
un FIR simétrico de longitud par tiene un cero en Nyquist, incompatible con la banda de paso
de los complementos. Los diseños pasabajos y pasabanda admiten longitudes pares. Para aplicar
un FIR simétrico impar, se calcula la convolución lineal completa $y_{\mathrm{full}}=x*h$ y se
devuelve $y[n]=y_{\mathrm{full}}[n+M]$ para $0\leq n<\operatorname{len}(x)$. Así se cancela el
retardo entero del FIR. Con longitud par el retardo es semientero y un recorte en muestras
enteras no lo compensa. En los bordes se usa extensión de la señal con ceros.

### 5.2 Caracterización de magnitud

Se evalúa la DTFT compleja $H(f)=\sum_{n=0}^{L-1}h[n]\exp(-j2\pi fn/f_s)$ con el esquema de
Horner sobre 4096 puntos uniformes de 0 a $f_s/2$. Para $f_s=1000$ Hz y $f_c=100$ Hz se cruzan
las longitudes 21, 51, 101 y 201 con las ventanas rectangular, Hamming y Hann. La magnitud se
expresa como $20\log_{10}|H(f)|$ respecto de la unidad.

El ancho de transición se toma entre el último cruce descendente de −1 dB a una frecuencia
menor o igual que $f_c$ y el primer cruce descendente de −20 dB a una frecuencia mayor o igual
que $f_c$. Se interpolan los cruces linealmente en dB. Si falta alguno, la celda de ancho en el
CSV queda vacía. Se mide el peor rechazo en una banda común alejada del corte, de 200 a 500 Hz,
como $-\max_{f\in[200,500]}20\log_{10}|H(f)|$ en la grilla. Así se comparan todas las
configuraciones sobre el mismo intervalo.

![Figura 8. Respuesta de los pasabajos según longitud y ventana](../out/lab1/fig8_respuestas_fir.png)

El comando genera las doce filas en [tabla_filtros_fir.csv](../out/lab1/tabla_filtros_fir.csv).
Aumentar la longitud estrecha la transición con cualquiera de las tres ventanas. Para las
longitudes evaluadas, la rectangular produce la transición más angosta y el menor rechazo
en la banda medida. El orden entre Hann y Hamming en esa banda depende de la longitud.

### 5.3 Chirp lineal

Para $T=2$ s se construye $x(t)=\cos(2\pi\,(500/T)\,t^2/2)$, cuya frecuencia instantánea
es $f(t)=(500/T)t$. Se aplica el pasabajos Hamming de 101 coeficientes con corte a 100 Hz.
El chirp cruza el corte nominal a los 0,40 s. La franja naranja traslada los cruces de −1 y
−20 dB de la DTFT al eje temporal mediante $t=f/(500/T)$, como referencia para interpretar
el cambio de amplitud. Las franjas grises indican las primeras y últimas 50 muestras afectadas
por la extensión con ceros. La salida ya está alineada por compensación del retardo de 50 muestras.
En esta configuración, los dos cruces ocurren a 91,26 y 109,13 Hz, que corresponden a
0,365 y 0,437 s en el chirp.

![Figura 9. Chirp original y filtrado con un detalle alrededor del corte](../out/lab1/fig9_chirp_filtrado_fir.png)

---

## 6. Caso B · Mini-Shazam con señales sintéticas (provisional)

### 6.1 Preprocesamiento y antialiasing (B1)

Para audio multicanal se promedian los $C$ canales en cada muestra,
$x[n]=C^{-1}\sum_c x_c[n]$. El PCM entero se convierte a punto flotante con el
semirrango de su tipo como divisor. Para PCM sin signo se resta antes ese
semirrango. El reconocedor usa una tasa común de 11025 Hz y Nyquist de 5512,5 Hz.

Antes de reducir la tasa, se usa el pasabajos FIR de la parte común con Hamming,
corte $f_c=4800$ Hz y margen de 712,5 Hz hasta Nyquist de destino. El número de
coeficientes se toma como el entero impar obtenido al redondear hacia arriba
$4f_{s,\mathrm{origen}}/712{,}5$ y, si resulta par, sumar uno. Así se obtienen
125, 249 y 271 coeficientes para 22050, 44100 y 48000 Hz. Por convención
experimental se mide la banda útil hasta 4300 Hz, el margen de transición entre
4300 y 5512,5 Hz y el rechazo desde Nyquist de destino. La DTFT muestreada
verifica una desviación máxima menor de 0,018 dB en la banda útil y una
atenuación mínima de 58,1 dB en rechazo para las tres tasas.

El FIR simétrico se aplica mediante la convolución de la parte común y se
compensa su retardo de $(L-1)/2$ muestras por recorte central. La extensión con
ceros afecta solo los extremos de la convolución centrada. Para tasas
22050 y 44100 Hz se toma una muestra de cada 2 y 4 respectivamente. Para
48000 Hz se usa el remuestreo racional $147/640$ con el filtro Kaiser auxiliar
por defecto de scipy.signal.resample_poly después del FIR propio. Con una
entrada ya a 11025 Hz se conserva la señal mono. Una entrada de $N$ muestras
produce $\lceil N f_{s,\mathrm{destino}}/f_{s,\mathrm{origen}}\rceil$ muestras y
la diferencia de duración nominal queda por debajo de una muestra de salida.

Se generan dos cosenos de amplitud unitaria a 1000 y 7000 Hz, muestreados a
44100 Hz. El plegado calculado para 7000 Hz al diezmar es 4025 Hz. El espectro
de la Figura 10 se mide en el segundo central y usa una ventana rectangular.
Los tonos ocupan bins enteros en la ventana de observación. El FIR conserva
una amplitud de 0,99966 para 1000 Hz y reduce la componente plegada a 0,0002163,
una atenuación de 73,30 dB frente al diezmado directo.

![Figura 10. Diezmado con y sin filtro antialiasing](../out/lab1/fig10_audio_aliasing.png)

[Mediciones de aliasing](../out/lab1/tabla_audio_aliasing.csv) ·
[Respuesta del FIR de audio](../out/lab1/tabla_audio_fir.csv)

### 6.2 STFT y elección inicial de parámetros (B2)

Se forma la matriz compleja unilateral evaluando la FFT real de NumPy por trama

$$ Z[k,m]=\sum_{n=0}^{N-1}x[mH+n]w[n]e^{-2\pi i kn/N}. $$

La fila $k$ corresponde a $k f_s/N$ Hz y la columna $m$ al centro
$(mH+N/2)/f_s$ s. La magnitud se obtiene tomando el módulo de $Z$ y en las
figuras se muestra $20\log_{10}(|Z|/\max|Z|)$ con referencia por panel.
Se usa Hann simétrica y la escala propia de la FFT. El preprocesamiento y el
catálogo comparten la misma convención. Una señal corta no vacía se rellena hasta
una trama para visualizarla. Las colas incompletas se descartan si hay tramas
completas.

Para $N=2048$, $H=512$ y $f_s=11025$ Hz, el salto en frecuencia es 5,38 Hz,
la duración de trama 185,76 ms, el salto temporal 46,44 ms y el solapamiento
75 %. En la señal de prueba, el tramo central con tonos de 440 y 455 Hz
muestra un máximo con 1024 muestras y dos con 2048. Con 4096 sus picos se
ubican más cerca de las frecuencias generadas, aunque la duración de la
trama y el salto se duplican frente a 2048. La capacidad de separar
componentes también depende del ancho del lóbulo principal de la ventana,
de la duración observada y de los tonos presentes. Se elige 2048/512 como
punto de partida para el catálogo de desarrollo.

![Figura 11. Espectrogramas con tres tamaños de trama](../out/lab1/fig11_audio_stft.png)

[Resoluciones y máximos medidos](../out/lab1/tabla_audio_stft.csv)

### 6.3 Constelación y huella (B3 y B4)

Se buscan máximos de $|Z|$ con una vecindad de radio 2 tramas y 4 bins,
aproximadamente ±92,88 ms y ±21,53 Hz. Un máximo debe alcanzar el umbral
relativo de −35 dB. Esto limita la
fuga y máximos débiles en el catálogo sintético. Una meseta conectada
conserva la menor trama y luego el menor bin. Se conservan hasta seis
picos por trama dando preferencia a los de mayor magnitud. Se excluyen
matrices uniformes. SciPy aporta el máximo local y el etiquetado de mesetas.

Con cada pico $(t_1,f_1)$ se emparejan hasta ocho picos posteriores en
la zona objetivo $1\leq t_2-t_1\leq20$ y $|f_2-f_1|\leq160$, en índices
discretos. Equivale a 46,44–928,80 ms y una diferencia frecuencial máxima
de 861,33 Hz con la grilla inicial. Se toman primero las tramas más
tempranas y, en una misma trama, los bins menores. La clave es la tupla
entera $(f_1,f_2,t_2-t_1)$. El índice invertido en memoria guarda un conjunto
de pares $(\mathrm{canción},t_1)$ por clave. Desplazar la constelación un
número entero de tramas conserva las claves y desplaza las anclas.

![Figura 12. Constelación de una consulta](../out/lab1/fig12_audio_constelacion.png)

![Figura 13. Pares de picos usados en la huella](../out/lab1/fig13_audio_pares.png)

### 6.4 Votación, posición y pruebas sintéticas (B5 y B7)

Una coincidencia propone el desfase

$$d=t_{\mathrm{canción}}-t_{\mathrm{fragmento}},\qquad
\widehat{t}_{\mathrm{inicio}}=dH/f_s.$$

Cada trama ancla de la consulta puede votar una sola vez por canción y
desfase, aunque varias de sus claves coincidan. Se exige un mínimo de
tres tramas ancla a un mismo desfase no negativo. Se elige la canción
con mayor apoyo. Ante un empate entre canciones se devuelve una abstención.
Un empate de desfases de la misma canción se resuelve con el menor.
El conteo mide evidencia alineada. Como la posición se informa en pasos
de 46,44 ms y se comparan dos grillas de tramas, la tolerancia de las
pruebas de integración es un salto, incluso con fragmentos fuera de grilla.

El catálogo de desarrollo contiene cuatro señales de 12 s a 22050 Hz
generadas por semilla. Cada señal tiene sucesiones de notas de longitud
variable, parciales, envolventes suaves y pausas. El experimento produce
tres consultas por canción con posiciones y duraciones distintas, una de
ellas con ruido blanco a 15 dB. La identidad y el instante real se usan
para calcular el acierto y el error temporal después de reconocer. El
error se informa para los aciertos. Las pruebas de integración incluyen
dos semillas, consultas fuera de grilla, entradas cortas y vacías,
señales sin coincidencias y repetibilidad.

En la ejecución de desarrollo se reconocieron las 12 consultas, incluidas
las cuatro con ruido a 15 dB. En los aciertos, el error absoluto medio fue
7,66 ms y el máximo 25,22 ms. En la consulta de la Figura 14, la canción
correcta recibió tres votos al estimar 2,554 s para un inicio de 2,529 s.
Estas mediciones describen el catálogo sintético y las consultas evaluadas.

![Figura 14. Histograma de votos por desfase y canción](../out/lab1/fig14_audio_votos.png)

[Predicciones y errores por consulta](../out/lab1/tabla_audio_reconocimiento.csv)

Las llamadas a la FFT real pertenecen a la STFT del caso aplicado. En esta
etapa se evalúa el funcionamiento con señales sintéticas. La evaluación
sobre música real y las nueve condiciones de B6 quedan pendientes.

---

## 7. Conclusiones

1. El muestreo puede producir las mismas muestras a partir de frecuencias continuas distintas. El plegado predice la frecuencia aparente bajo la convención de banda base.
2. La duración, la ventana y las características de los tonos afectan su separación. El relleno con ceros densifica la grilla. En el experimento de fuga, Hann permite distinguir el tono débil.
3. Para obtener la convolución lineal por FFT, el período debe ser al menos $N_x+N_h-1$. El cruce de rendimiento se determina con las medianas de cada ejecución.
4. En los FIR, la longitud y la ventana determinan el compromiso entre transición y rechazo. Para coeficientes simétricos de largo impar, el recorte central compensa el retardo entero.
