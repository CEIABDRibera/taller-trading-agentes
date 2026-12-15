# Mesa de trading multiagente · Taller de LangChain y LangGraph (plan B)

Taller de unas 2 a 2,5 horas. Cada alumno construye con LangGraph una mesa de trading de agentes de IA
(analista técnico, analista de noticias, trader y gestor de riesgos) que analiza un valor y propone una
operación **simulada**, y después le añade herramientas, memoria y la aprobación de un comité humano.

> ⚠️ Material docente. Nada de lo que produce este sistema es asesoramiento financiero. Solo dinero simulado.
> No lo conectes a un broker real.

Está pensado para gastar poca cuota del modelo: el flujo es fijo y cada agente hace una sola petición.

## Contenido

| Carpeta o fichero | Qué es |
| --- | --- |
| `notebooks/` | Los 3 notebooks del taller, con teoría, código y ejercicios; la solución de cada ejercicio va debajo en una celda plegada («💡 Ver solución») |
| `taller_trading/` | Código de apoyo: modelo (con caché y freno), datos, indicadores, salidas estructuradas, herramientas y la mesa de la sesión 1 |
| `presentacion/` | Presentación de la charla inicial (PowerPoint y PDF) |
| `.devcontainer/` | Configuración del Codespace |

| Notebook | Bloque | Tiempo | Peticiones |
| --- | --- | --- | --- |
| `00_configuracion` | Entorno, primera llamada y salida estructurada | 15 min | 2 |
| `01_sesion1_multiagente` | Contratos Pydantic, estado y reductores, nodos en paralelo, arista condicional, reglas en código | 60 min | ~6 (+ ejercicios ~20) |
| `02_sesion2_control` | Tool calling con `create_agent`, checkpointer, `interrupt()` y `Command(resume=...)` | 60 min | ~10 (+ ejercicios ~15) |

## Puesta en marcha

### En un Codespace

Al crear el Codespace se instalan las dependencias y se crea `.env`. Guarda tu clave como secreto del
Codespace (`GROQ_API_KEY`) o escríbela en `.env`, y abre `notebooks/00_configuracion.ipynb`.

### En tu equipo

```bash
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # y rellena PROVEEDOR y la clave
jupyter lab                        # o abre la carpeta en VS Code
```

Hace falta Python 3.11 o superior.

## Modelos

| `PROVEEDOR` | Modelo por defecto | Clave | Notas |
| --- | --- | --- | --- |
| `groq` (recomendado) | `openai/gpt-oss-120b` | `GROQ_API_KEY`, gratuita en console.groq.com | Rápido; reserva automática `openai/gpt-oss-20b` |
| `gemini` | `gemini-3.5-flash` | `GOOGLE_API_KEY`, gratuita en aistudio.google.com | Solo pruebas sueltas: gratis da 5 peticiones/min y 20 al día por modelo |
| `ollama` | `qwen3:8b` | Ninguna | Local; lento sin GPU |
| `compatible` | el de `LLM_MODEL` | `LLM_BASE_URL` y `LLM_API_KEY` | Cualquier API compatible con OpenAI |

Los nombres y los límites gratuitos cambian a menudo: compruébalos la semana del taller.

Con Groq hay además un **modelo de reserva** (`MODELO_RESERVA`, por defecto `openai/gpt-oss-20b`): cada modelo
tiene su propia cuota diaria y, si el principal la agota, el paquete pasa solo al de reserva y lo avisa por
pantalla (también en `consumo()`). `MODELO_RESERVA=no` lo desactiva.

### Cuota del plan gratuito

El plan gratuito de Groq permite unas **100 peticiones al día y 10 por minuto** por cuenta. Cada alumno usa
su propia clave. El paquete `taller_trading` trae:

- **Caché en disco** (`cache_llm.sqlite`, no se sube al repositorio): repetir una petición idéntica no gasta
  cuota. `CACHE=no` en `.env` la desactiva; `obtener_llm(cache=False)` la salta para un modelo concreto.
- **Freno** de 8 peticiones por minuto con Groq y 4 con Gemini (`PETICIONES_POR_MINUTO` en `.env`).
- **Contador**: `print(consumo())` muestra las peticiones reales y las ahorradas.
- **Esquemas JSON compactos** en los prompts y `reasoning_effort=low` con gpt-oss, para gastar menos tokens.

Una pasada completa de los tres notebooks hace unas 20 peticiones; con todos los ejercicios, unas 50 a 60.

## Datos de mercado

Los precios y titulares vienen de Yahoo Finance (`yfinance`, sin clave). Si Yahoo no responde o limita las
peticiones (puede pasar si toda la clase descarga a la vez), se usan **datos sintéticos** marcados como tales y
el taller sigue igual.
