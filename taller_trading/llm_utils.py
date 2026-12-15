"""Salidas estructuradas que funcionan con cualquier modelo.

Muchos modelos locales no soportan bien `with_structured_output` (tool calling o
JSON schema). Aquí usamos el método más portable:

1. Le pedimos al modelo que responda SOLO con un JSON que siga un esquema.
2. Validamos la respuesta con Pydantic.
3. Si falla, le devolvemos el error y le pedimos que lo corrija (reintento).

Es el "contrato" entre agentes: cada agente entrega un objeto con campos fijos,
no texto libre.
"""

from __future__ import annotations

import json
import re
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


def _extraer_json(texto: str) -> str:
    """Quita bloques ```json y texto alrededor; devuelve el primer objeto {...}."""
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL)  # modelos "razonadores"
    bloque = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", texto, flags=re.DOTALL)
    if bloque:
        return bloque.group(1)
    inicio, fin = texto.find("{"), texto.rfind("}")
    if inicio == -1 or fin == -1:
        raise ValueError("La respuesta no contiene ningún objeto JSON.")
    return texto[inicio : fin + 1]


def instrucciones_formato(modelo: type[BaseModel]) -> str:
    # JSON compacto (sin sangría): el esquema viaja en cada petición y así gasta menos tokens.
    esquema = json.dumps(modelo.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    return (
        "Responde ÚNICAMENTE con un objeto JSON válido que cumpla este esquema JSON. "
        "No añadas texto antes ni después, ni comentarios.\n\n"
        f"Esquema:\n{esquema}"
    )


def invocar_estructurado(
    llm: BaseChatModel,
    sistema: str,
    usuario: str,
    modelo: type[M],
    reintentos: int = 2,
    verbose: bool = False,
) -> M:
    """Llama al LLM y devuelve una instancia validada de `modelo` (Pydantic)."""
    mensajes = [
        SystemMessage(content=f"{sistema}\n\n{instrucciones_formato(modelo)}"),
        HumanMessage(content=usuario),
    ]
    ultimo_error: Exception | None = None
    for intento in range(reintentos + 1):
        respuesta = llm.invoke(mensajes)
        texto = respuesta.content if isinstance(respuesta.content, str) else str(respuesta.content)
        if verbose:
            print(f"--- respuesta bruta (intento {intento + 1}) ---\n{texto}\n")
        try:
            return modelo.model_validate_json(_extraer_json(texto))
        except (ValueError, ValidationError) as error:
            ultimo_error = error
            mensajes += [
                AIMessage(content=texto),
                HumanMessage(
                    content=(
                        "Tu respuesta no es válida para el esquema. Error:\n"
                        f"{error}\n\nDevuelve de nuevo SOLO el JSON corregido."
                    )
                ),
            ]
    raise RuntimeError(f"El modelo no devolvió un JSON válido tras {reintentos + 1} intentos: {ultimo_error}")
