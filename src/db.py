"""Conexión de solo lectura a la copia local celeste_ml.

El usuario ml_lector solo tiene SELECT: aunque un notebook se equivoque,
la base no se puede modificar desde aquí.
"""
import os

import pandas as pd
from sqlalchemy import create_engine, text

# En Docker la base es otro contenedor, así que la dirección llega por variable de entorno
URL = os.environ.get('CELESTE_ML_URL', "mysql+pymysql://ml_lector@127.0.0.1:3306/celeste_ml?charset=utf8mb4")
engine = create_engine(URL)


def q(sql: str, **params) -> pd.DataFrame:
    """Ejecuta un SELECT y devuelve un DataFrame."""
    with engine.connect() as con:
        return pd.read_sql(text(sql), con, params=params)
