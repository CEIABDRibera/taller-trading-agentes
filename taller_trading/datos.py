"""Obtención de datos de mercado y noticias.

Usa Yahoo Finance (yfinance). Si no hay conexión o Yahoo limita las peticiones
(pasa a menudo cuando toda una clase descarga a la vez), se generan datos
SINTÉTICOS claramente marcados para que el taller pueda continuar.
"""

from __future__ import annotations

import hashlib
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def _semilla(ticker: str) -> int:
    return int(hashlib.sha256(ticker.upper().encode()).hexdigest()[:8], 16)


def _precios_sinteticos(ticker: str, dias: int = 180) -> pd.DataFrame:
    """Paseo aleatorio reproducible (misma serie para el mismo ticker)."""
    rng = np.random.default_rng(_semilla(ticker))
    fechas = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=dias)
    rendimientos = rng.normal(loc=0.0004, scale=0.018, size=dias)
    cierre = 100 * np.exp(np.cumsum(rendimientos))
    apertura = cierre * (1 + rng.normal(0, 0.004, dias))
    maximo = np.maximum(apertura, cierre) * (1 + np.abs(rng.normal(0, 0.006, dias)))
    minimo = np.minimum(apertura, cierre) * (1 - np.abs(rng.normal(0, 0.006, dias)))
    volumen = rng.integers(1_000_000, 5_000_000, dias)
    df = pd.DataFrame(
        {"Open": apertura, "High": maximo, "Low": minimo, "Close": cierre, "Volume": volumen},
        index=fechas,
    )
    df.attrs["fuente"] = "SINTÉTICA"
    return df


def descargar_precios(ticker: str, periodo: str = "1y", permitir_sinteticos: bool = True) -> pd.DataFrame:
    """Devuelve un DataFrame diario con columnas Open, High, Low, Close, Volume.

    `df.attrs["fuente"]` indica si los datos son de "Yahoo Finance" o "SINTÉTICA".
    """
    try:
        import yfinance as yf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = yf.Ticker(ticker).history(period=periodo, auto_adjust=True)
        if df is None or df.empty:
            raise ValueError("Yahoo Finance no devolvió datos")
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.attrs["fuente"] = "Yahoo Finance"
        return df
    except Exception as error:  # sin red, ticker inválido, límite de peticiones...
        if not permitir_sinteticos:
            raise
        print(f"[datos] No se pudieron descargar precios de {ticker} ({error}). Uso datos SINTÉTICOS.")
        return _precios_sinteticos(ticker)


def _normalizar_noticia(item: dict) -> dict | None:
    """yfinance ha cambiado el formato de las noticias varias veces; aceptamos ambos."""
    contenido = item.get("content", item)
    titulo = contenido.get("title")
    if not titulo:
        return None
    resumen = contenido.get("summary") or contenido.get("description") or ""
    proveedor = contenido.get("provider", {})
    fuente = proveedor.get("displayName") if isinstance(proveedor, dict) else None
    fuente = fuente or contenido.get("publisher") or "desconocida"
    fecha = contenido.get("pubDate") or contenido.get("displayTime")
    if not fecha and contenido.get("providerPublishTime"):
        fecha = datetime.fromtimestamp(contenido["providerPublishTime"], tz=timezone.utc).isoformat()
    return {"titulo": titulo, "resumen": resumen[:500], "fuente": fuente, "fecha": fecha or ""}


_NOTICIAS_EJEMPLO = [
    ("{t} presenta resultados trimestrales por encima de lo esperado", "Los ingresos crecen y la empresa mantiene sus previsiones para el año."),
    ("Analistas advierten de la presión regulatoria sobre el sector de {t}", "Varios reguladores estudian nuevas normas que podrían afectar a los márgenes."),
    ("{t} anuncia un programa de recompra de acciones", "El consejo aprueba destinar parte de la caja a recomprar títulos."),
    ("La volatilidad del mercado aumenta ante la reunión del banco central", "Los inversores esperan señales sobre la evolución de los tipos de interés."),
    ("Un competidor de {t} lanza un producto rival", "El nuevo producto compite directamente con la línea principal de la empresa."),
]


def obtener_noticias(ticker: str, maximo: int = 8, permitir_sinteticos: bool = True) -> list[dict]:
    """Devuelve una lista de noticias recientes: titulo, resumen, fuente, fecha.

    Si no hay noticias reales, devuelve titulares de EJEMPLO marcados como tales
    (fuente = "EJEMPLO SINTÉTICO"). No son noticias reales.
    """
    try:
        import yfinance as yf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            brutas = yf.Ticker(ticker).news or []
        noticias = [n for n in (_normalizar_noticia(i) for i in brutas) if n]
        if not noticias:
            raise ValueError("sin noticias")
        return noticias[:maximo]
    except Exception as error:
        if not permitir_sinteticos:
            raise
        print(f"[datos] No se pudieron obtener noticias de {ticker} ({error}). Uso titulares de EJEMPLO.")
        hoy = datetime.now(timezone.utc).date().isoformat()
        return [
            {"titulo": t.format(t=ticker.upper()), "resumen": r, "fuente": "EJEMPLO SINTÉTICO", "fecha": hoy}
            for t, r in _NOTICIAS_EJEMPLO
        ][:maximo]
