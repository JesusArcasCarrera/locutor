"""Normalización de texto para TTS en español: números, %, ordinales, horas.

F5/otros leen mal los dígitos ('5' -> ruido). Convertimos a palabras antes de
sintetizar. Si num2words no está instalado, devuelve el texto sin tocar (no rompe).
"""
from __future__ import annotations

import re

try:
    from num2words import num2words

    def _w(n: int) -> str:
        return num2words(n, lang="es")

    _OK = True
except Exception:  # sin num2words: no normaliza, pero no rompe
    _OK = False

    def _w(n: int) -> str:  # noqa: D401
        return str(n)


_MESES = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre"


def normalize_numbers(text: str) -> str:
    if not _OK:
        return text

    # porcentajes: 20% -> veinte por ciento
    text = re.sub(r"(\d+)\s*%", lambda m: f"{_w(int(m.group(1)))} por ciento", text)

    # ordinales: 5º/5ª/1er -> quinto/quinta/primero
    def _ord(m):
        n = int(m.group(1))
        g = m.group(2)
        fem = "ª" in g
        try:
            return num2words(n, lang="es", to="ordinal", gender="f" if fem else "m")
        except Exception:
            return num2words(n, lang="es", to="ordinal")
    text = re.sub(r"(\d+)\s*(º|ª|er|os|as)\b", _ord, text)

    # horas HH:MM -> "diez y media"? mejor literal claro: "diez cero cinco"
    def _hora(m):
        h, mm = int(m.group(1)), int(m.group(2))
        if mm == 0:
            return f"{_w(h)} en punto"
        return f"{_w(h)} {_w(mm)}"
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _hora, text)

    # decimales: 3,5 / 3.5 -> tres coma cinco
    def _dec(m):
        ent, dec = m.group(1), m.group(2)
        dec_words = " ".join(_w(int(d)) for d in dec)
        return f"{_w(int(ent))} coma {dec_words}"
    text = re.sub(r"\b(\d+)[.,](\d+)\b", _dec, text)

    # enteros sueltos (incluye años: 2026 -> dos mil veintiséis)
    text = re.sub(r"\b\d+\b", lambda m: _w(int(m.group(0))), text)
    return text


if __name__ == "__main__":
    import sys
    print(normalize_numbers(" ".join(sys.argv[1:]) or "El 5 de junio de 2026, a las 17:03, subió un 20% y 3,5 grados."))
