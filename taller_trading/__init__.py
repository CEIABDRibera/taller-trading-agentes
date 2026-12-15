"""Utilidades del taller de agentes: mesa de trading multiagente (plan B del taller).

Contiene las piezas "aburridas" (configuración del LLM con caché y freno, datos de mercado,
indicadores técnicos, salidas estructuradas y herramientas) para que los notebooks se
centren en los agentes y en el grafo de LangGraph.

AVISO: material docente. Nada de lo que produce este sistema es asesoramiento
financiero. Solo dinero simulado.
"""

from .config import comprobar_configuracion, consumo, nombre_modelo, obtener_llm
from .datos import descargar_precios, obtener_noticias
from .indicadores import calcular_indicadores
from .llm_utils import invocar_estructurado

__all__ = [
    "obtener_llm",
    "comprobar_configuracion",
    "consumo",
    "nombre_modelo",
    "descargar_precios",
    "obtener_noticias",
    "calcular_indicadores",
    "invocar_estructurado",
]
