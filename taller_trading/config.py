"""Configuración del modelo de lenguaje.

Se elige en el fichero .env (nunca en el código):

    PROVEEDOR   groq (recomendado), gemini, ollama o compatible
    MODELO      opcional: otro modelo del mismo proveedor
    CACHE       si/no: caché de respuestas en disco (ver taller_trading/cache.py)
    MODELO_RESERVA  solo groq: modelo al que se pasa si el principal agota su cuota diaria
                    (vacío = openai/gpt-oss-20b; "no" = sin reserva)
    PETICIONES_POR_MINUTO   freno; vacío = 8 con groq, 4 con gemini, sin freno con el resto

Con PROVEEDOR=compatible se usa cualquier API compatible con OpenAI (LM Studio, vLLM,
OpenRouter...) con LLM_BASE_URL, LLM_API_KEY y LLM_MODEL.

Las claves (GROQ_API_KEY, GOOGLE_API_KEY) llegan como secretos de Codespaces o desde .env.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.globals import set_llm_cache
from langchain_core.rate_limiters import InMemoryRateLimiter

from taller_trading.cache import CacheSQLite
from taller_trading.rutas import RAIZ

load_dotenv(RAIZ / ".env")

# Caché de respuestas en disco: repetir una petición idéntica no gasta cuota.
CACHE = CacheSQLite(RAIZ / "cache_llm.sqlite",
                    grabacion=RAIZ / "grabacion" / "cache_taller.sqlite",
                    activa=os.getenv("CACHE", "si").strip().lower() not in ("no", "0", "false"))
set_llm_cache(CACHE)

# Nombres comprobados en diciembre de 2026: confírmalos la semana del taller.
MODELOS_POR_DEFECTO = {
    "groq": "groq:openai/gpt-oss-120b",          # necesita GROQ_API_KEY
    "gemini": "google_genai:gemini-3.5-flash",   # necesita GOOGLE_API_KEY
    "ollama": "ollama:qwen3:8b",                 # sin clave; Ollama en marcha en el equipo
    "compatible": None,                          # LLM_BASE_URL + LLM_API_KEY + LLM_MODEL
}
CLAVES = {"groq": "GROQ_API_KEY", "gemini": "GOOGLE_API_KEY"}
_POR_DEFECTO_POR_MINUTO = {"groq": 8, "gemini": 4}   # Gemini gratis: 5/min y 20/día
_freno = None


def _proveedor() -> str:
    proveedor = os.getenv("PROVEEDOR", "groq").strip().lower()
    if proveedor not in MODELOS_POR_DEFECTO:
        raise ValueError(f"PROVEEDOR={proveedor!r} no válido. Usa uno de: {', '.join(MODELOS_POR_DEFECTO)}")
    return proveedor


def nombre_modelo() -> str:
    """Identificador del modelo que se va a usar."""
    proveedor = _proveedor()
    if proveedor == "compatible":
        return os.getenv("LLM_MODEL", "")
    modelo = os.getenv("MODELO", "").strip()
    if not modelo:
        return MODELOS_POR_DEFECTO[proveedor]
    prefijo = MODELOS_POR_DEFECTO[proveedor].split(":", 1)[0]
    return modelo if modelo.startswith(prefijo + ":") else f"{prefijo}:{modelo}"


def comprobar_configuracion(mostrar: bool = True) -> bool:
    """Comprueba que el proveedor elegido tiene lo que necesita. Nunca imprime la clave."""
    proveedor = _proveedor()
    if proveedor == "compatible":
        necesarias = ["LLM_BASE_URL", "LLM_MODEL"]
    else:
        necesarias = [CLAVES[proveedor]] if proveedor in CLAVES else []
    faltan = [v for v in necesarias if not os.environ.get(v)]
    if mostrar:
        print("Configuración del LLM")
        print("---------------------")
        print(f"PROVEEDOR : {proveedor}")
        print(f"MODELO    : {nombre_modelo() or '(sin definir)'}")
        for v in necesarias:
            valor = os.environ.get(v)
            oculto = "CLAVE" in v or "KEY" in v
            print(f"{v:<13}: " + ("(sin definir)" if not valor else
                                   f"definida ({len(valor)} caracteres)" if oculto else valor))
        print(f"CACHE     : {'activada' if CACHE.activa else 'desactivada'}")
        if faltan:
            print("\nFaltan: " + ", ".join(faltan) + ". En Codespaces, añade la clave como secreto "
                  "(github.com → Settings → Codespaces → Secrets) y reconstruye el codespace, "
                  "o escríbela en el fichero .env.")
        else:
            print("\nTodo listo.")
    return not faltan


def _freno_compartido():
    """Un único freno de peticiones por minuto para todos los modelos del notebook."""
    global _freno
    por_minuto = float(os.getenv("PETICIONES_POR_MINUTO", "").strip()
                       or _POR_DEFECTO_POR_MINUTO.get(_proveedor(), 0))
    if por_minuto <= 0:
        return None
    if _freno is None:
        _freno = InMemoryRateLimiter(requests_per_second=por_minuto / 60, max_bucket_size=2)
    return _freno


def obtener_llm(temperatura: float | None = None, **kwargs):
    """Devuelve un modelo de chat de LangChain listo para usar.

    `temperatura` por defecto 0.2. `cache=False` obliga a preguntar al modelo aunque la
    petición ya esté en la caché (útil para ver cómo varían las respuestas).
    """
    if not comprobar_configuracion(mostrar=False):
        comprobar_configuracion(mostrar=True)
        raise RuntimeError("El LLM no está configurado. Revisa el fichero .env o los secretos.")
    if temperatura is None:
        temperatura = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    kwargs.setdefault("max_retries", 3)            # reintenta si el proveedor limita peticiones
    if (freno := _freno_compartido()) is not None:
        kwargs.setdefault("rate_limiter", freno)

    if _proveedor() == "compatible":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(base_url=os.environ["LLM_BASE_URL"],
                          api_key=os.environ.get("LLM_API_KEY") or "no-necesaria",
                          model=os.environ["LLM_MODEL"], temperature=temperatura,
                          timeout=kwargs.pop("timeout", 120), **kwargs)

    from langchain.chat_models import init_chat_model
    nombre = nombre_modelo()
    if nombre.startswith("groq:") and _ChatGroqReserva is not None:
        modelo = _cambio["a"] or nombre.split(":", 1)[1]
        if "gpt-oss" in modelo:
            kwargs.setdefault("reasoning_effort", "low")   # razona menos: gasta menos tokens de la cuota
        return _ChatGroqReserva(model=modelo, temperature=temperatura, **kwargs)
    return init_chat_model(nombre, temperature=temperatura, **kwargs)


# Modelo de reserva de Groq: cada modelo tiene su propia cuota diaria. Si el principal la agota
# (error 429 «per day»), se cambia solo al de reserva y se avisa. MODELO_RESERVA=no la desactiva.
# No uses qwen/qwen3.8-27b: en el plan gratuito solo admite 1000 tokens de salida por minuto.
_RESERVA_POR_DEFECTO = "openai/gpt-oss-20b"
_cambio = {"de": None, "a": None}   # se rellena si ha habido cambio a la reserva


def nombre_reserva() -> str | None:
    """Modelo de reserva de Groq (sin prefijo) o None si no hay."""
    if _proveedor() != "groq":
        return None
    valor = os.getenv("MODELO_RESERVA", "").strip().removeprefix("groq:")
    if valor.lower() == "no":
        return None
    reserva = valor or _RESERVA_POR_DEFECTO
    return reserva if reserva != nombre_modelo().split(":", 1)[1] else None


def _crear_chat_groq_reserva():
    """ChatGroq que, si Groq responde 429 «per day», pasa al modelo de reserva en esa petición y
    en todas las siguientes (también en los modelos ya creados) y lo avisa por pantalla."""
    try:
        import groq
        from langchain_groq import ChatGroq
    except ImportError:
        return None

    class ChatGroqReserva(ChatGroq):
        def _pasar_a_reserva(self):
            self.model_name = _cambio["a"]
            if "gpt-oss" not in self.model_name:
                self.reasoning_effort = None

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if _cambio["a"] and self.model_name == _cambio["de"]:
                self._pasar_a_reserva()   # otro objeto ya detectó la cuota agotada
            try:
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except groq.RateLimitError as e:
                reserva = nombre_reserva()
                if "per day" not in str(e) or not reserva or self.model_name == reserva:
                    raise
                _cambio["de"], _cambio["a"] = self.model_name, reserva
                print(f"⚠️ {self.model_name} ha agotado su cuota diaria en Groq. Sigo con el modelo de "
                      f"reserva {reserva} (MODELO_RESERVA en .env).")
                self._pasar_a_reserva()
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    return ChatGroqReserva


_ChatGroqReserva = _crear_chat_groq_reserva()


def consumo() -> str:
    """Peticiones reales al proveedor en esta sesión y las que ha ahorrado la caché."""
    texto = CACHE.resumen()
    if _cambio["a"]:
        texto += f" · ⚠️ usando el modelo de reserva {_cambio['a']} ({_cambio['de']} agotó su cuota diaria)"
    return texto
