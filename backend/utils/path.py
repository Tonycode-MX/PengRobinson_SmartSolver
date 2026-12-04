import os
import sys


def obtener_ruta(ruta_relativa: str) -> str:
    """Obtiene la ruta absoluta al recurso, compatible con desarrollo y PyInstaller."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        ruta_base = meipass
    else:
        # backend/utils/path.py -> backend/utils -> backend -> raíz del proyecto
        ruta_base = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )

    return os.path.join(ruta_base, ruta_relativa)
