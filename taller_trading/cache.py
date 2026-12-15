"""Caché de respuestas del modelo en disco (SQLite) y contador de peticiones.

Con la caché activada, si se repite exactamente la misma petición (mismo modelo, mismos mensajes y
mismas herramientas), la respuesta sale del disco y no se gasta cuota del proveedor. Así:

- re-ejecutar una celda no cuesta nada;
- si dos notebooks hacen la misma investigación, la segunda vez sale gratis;
- una ejecución grabada (grabacion/cache_taller.sqlite) permite seguir el taller sin cuota.

Ojo: con caché, repetir una celda da siempre la misma respuesta. Para obligar al modelo a
contestar de nuevo, pon CACHE=no en .env o borra el fichero cache_llm.sqlite.
"""
import json
import sqlite3
import threading
import warnings
from pathlib import Path

from langchain_core.caches import BaseCache
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk

# Solo se reconstruyen respuestas del modelo, nunca otros objetos (la grabación viene de un fichero).
_PERMITIDOS = [ChatGeneration, ChatGenerationChunk, AIMessage, AIMessageChunk]
warnings.filterwarnings("ignore", message="The function `loads` is in beta")


_METADATOS = {"usage_metadata", "response_metadata", "id"}   # "id" en forma de lista es el tipo de mensaje: se conserva


def _clave(prompt: str) -> str:
    """Quita de los mensajes los metadatos que cambian entre ejecuciones (tokens, tiempos, ids).

    Así, una respuesta que salió de la caché no cambia la petición siguiente del agente.
    """
    def limpiar(x):
        if isinstance(x, dict):
            return {k: limpiar(v) for k, v in x.items()
                    if not (k in _METADATOS and not isinstance(v, list))}
        if isinstance(x, list):
            return [limpiar(v) for v in x]
        return x
    try:
        return json.dumps(limpiar(json.loads(prompt)), ensure_ascii=False, sort_keys=True)
    except ValueError:
        return prompt


class CacheSQLite(BaseCache):
    """Guarda cada respuesta del modelo en una tabla SQLite y cuenta las peticiones reales."""

    def __init__(self, fichero: Path, grabacion: Path | None = None, activa: bool = True):
        self.fichero = Path(fichero)
        self.grabacion = Path(grabacion) if grabacion and Path(grabacion).exists() else None
        self.activa = activa
        self.peticiones = 0      # respuestas que han venido del proveedor (gastan cuota)
        self.ahorradas = 0       # respuestas que han salido de la caché (gratis)
        self._cerrojo = threading.Lock()   # los analistas en paralelo comparten la caché
        with sqlite3.connect(self.fichero) as con:
            con.execute("CREATE TABLE IF NOT EXISTS respuestas "
                        "(prompt TEXT, llm TEXT, respuesta TEXT, PRIMARY KEY (prompt, llm))")

    @staticmethod
    def _buscar(fichero: Path, prompt: str, llm_string: str):
        prompt = _clave(prompt)
        with sqlite3.connect(f"file:{fichero}?mode=ro", uri=True) as con:
            fila = con.execute("SELECT respuesta FROM respuestas WHERE prompt = ? AND llm = ?",
                               (prompt, llm_string)).fetchone()
        return None if fila is None else [loads(g, allowed_objects=_PERMITIDOS) for g in fila[0].split("\n␞\n")]

    def lookup(self, prompt: str, llm_string: str):
        if not self.activa:
            return None
        for fichero in (self.fichero, self.grabacion):
            if fichero is None:
                continue
            respuesta = self._buscar(fichero, prompt, llm_string)
            if respuesta is not None:
                with self._cerrojo:
                    self.ahorradas += 1
                return respuesta
        return None

    def update(self, prompt: str, llm_string: str, return_val) -> None:
        with self._cerrojo:
            self.peticiones += 1
            if not self.activa:
                return
            with sqlite3.connect(self.fichero) as con:
                con.execute("INSERT OR REPLACE INTO respuestas VALUES (?, ?, ?)",
                            (_clave(prompt), llm_string, "\n␞\n".join(dumps(g) for g in return_val)))

    def clear(self, **kwargs) -> None:
        with self._cerrojo, sqlite3.connect(self.fichero) as con:
            con.execute("DELETE FROM respuestas")

    def resumen(self) -> str:
        return (f"📊 Peticiones al proveedor en esta sesión: {self.peticiones} · "
                f"ahorradas por la caché: {self.ahorradas}")
