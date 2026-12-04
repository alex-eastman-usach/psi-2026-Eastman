# Lista de chequeo: el mínimo de todo laboratorio del curso

Al terminar la actividad, su repositorio debe cumplir con todo lo siguiente. Esta misma lista es el piso de cada laboratorio del curso: un laboratorio que no la cumple no está terminado, por correcto que sea su procesamiento de señales.

- [ ] **Repositorio:** alojado en GitHub o GitLab, con `.gitignore` (sin entornos virtuales, cachés ni salidas generadas), trabajo en ramas integrado mediante PR/MR y mensajes de commit descriptivos.
- [ ] **Paquete instalable:** `pyproject.toml` con dependencias declaradas, código en `src/`, instalable con `pip install .` en un entorno limpio y, si corresponde, un comando de consola.
- [ ] **Pruebas:** `pytest` pasa, con pruebas unitarias (cada función por separado) y de integración (el flujo completo, de la entrada al resultado). Verifican propiedades que la teoría garantiza (picos, amplitudes, simetrías), no números copiados de una ejecución anterior.
- [ ] **Docker:** `Dockerfile`, `.dockerignore` y `compose.yaml`; `docker compose run --rm tests` pasa y el resultado principal se reproduce con un solo comando de Compose.
- [ ] **CI:** pipeline en verde en `main` (estilo, pruebas y construcción de la imagen), con su badge en el README.
- [ ] **README:** explica cómo instalar, probar y ejecutar, con y sin Docker, y documenta la interfaz pública del paquete (funciones, argumentos, unidades y resultados), de modo que otra persona lo reproduzca y lo use sin preguntarles nada.

## Preguntas para pensar

No se entregan; sirven para comprobar que entendieron el porqué de cada pieza y no solo los comandos.

- **(a)** ¿Qué problema resuelve cada una de las cuatro herramientas (git, `pyproject.toml`, Docker, CI) que las otras no resuelven?
- **(b)** ¿Por qué las pruebas verifican una propiedad teórica del espectro en vez de comparar contra un arreglo guardado?
- **(c)** ¿Qué capas de la imagen se reconstruyeron al cambiar `senales.py` y por qué? (Tarea 3)
- **(d)** ¿Qué mostró el CI en el PR/MR `ci-roto`? ¿En qué momento del flujo de trabajo habrían detectado ese error sin CI?
