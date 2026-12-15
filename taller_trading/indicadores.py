"""Indicadores técnicos calculados con pandas.

Idea clave del taller: los números los calcula el código, no el LLM.
El agente recibe estos valores ya calculados y se dedica a interpretarlos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(cierre: pd.Series, periodo: int = 14) -> pd.Series:
    delta = cierre.diff()
    subidas = delta.clip(lower=0).ewm(alpha=1 / periodo, adjust=False).mean()
    bajadas = (-delta.clip(upper=0)).ewm(alpha=1 / periodo, adjust=False).mean()
    rs = subidas / bajadas.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def _atr(df: pd.DataFrame, periodo: int = 14) -> pd.Series:
    cierre_prev = df["Close"].shift()
    rango = pd.concat(
        [df["High"] - df["Low"], (df["High"] - cierre_prev).abs(), (df["Low"] - cierre_prev).abs()],
        axis=1,
    ).max(axis=1)
    return rango.ewm(alpha=1 / periodo, adjust=False).mean()


def calcular_indicadores(df: pd.DataFrame) -> dict:
    """Devuelve un diccionario con los indicadores del último día disponible."""
    if len(df) < 60:
        raise ValueError("Se necesitan al menos 60 sesiones de datos para calcular los indicadores.")

    cierre = df["Close"]
    sma20 = cierre.rolling(20).mean()
    sma50 = cierre.rolling(50).mean()
    ema12 = cierre.ewm(span=12, adjust=False).mean()
    ema26 = cierre.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    senal_macd = macd.ewm(span=9, adjust=False).mean()
    rsi = _rsi(cierre)
    atr = _atr(df)
    rend = cierre.pct_change()

    ultimo = float(cierre.iloc[-1])
    ventana = df.tail(60)

    def r(x: float, n: int = 2) -> float:
        return round(float(x), n)

    return {
        "fuente_datos": df.attrs.get("fuente", "desconocida"),
        "fecha": str(df.index[-1].date()),
        "precio_cierre": r(ultimo),
        "variacion_5d_pct": r((ultimo / cierre.iloc[-6] - 1) * 100),
        "variacion_20d_pct": r((ultimo / cierre.iloc[-21] - 1) * 100),
        "sma20": r(sma20.iloc[-1]),
        "sma50": r(sma50.iloc[-1]),
        "precio_sobre_sma20": bool(ultimo > sma20.iloc[-1]),
        "precio_sobre_sma50": bool(ultimo > sma50.iloc[-1]),
        "sma20_sobre_sma50": bool(sma20.iloc[-1] > sma50.iloc[-1]),
        "rsi14": r(rsi.iloc[-1], 1),
        "macd": r(macd.iloc[-1], 3),
        "macd_senal": r(senal_macd.iloc[-1], 3),
        "macd_histograma": r(macd.iloc[-1] - senal_macd.iloc[-1], 3),
        "atr14": r(atr.iloc[-1]),
        "volatilidad_anual_pct": r(rend.tail(20).std() * np.sqrt(252) * 100, 1),
        "maximo_60d": r(ventana["High"].max()),
        "minimo_60d": r(ventana["Low"].min()),
        "volumen_relativo_20d": r(df["Volume"].iloc[-1] / df["Volume"].tail(20).mean()),
    }
