#!/usr/bin/env python3
"""TTS local a demanda con Kokoro (onnx, GPU).

Uso:
  hablar.py "texto a locutar"        # locuta ese texto
  echo "hola" | hablar.py            # lee de stdin
  hablar.py                          # locuta mi ÚLTIMA respuesta en este proyecto

Filtra markdown: salta bloques de código, tablas, rutas y URLs — solo prosa.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np

VOICE = os.environ.get("HABLAR_VOICE", "ef_dora")   # ef_dora | em_alex | em_santa
LANG = os.environ.get("HABLAR_LANG", "es")
SPEED = float(os.environ.get("HABLAR_SPEED", "1.1"))
MODEL_DIR = os.environ.get(
    "HABLAR_MODELDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
)
# Dónde Claude Code guarda los transcripts (override con HABLAR_TRANSCRIPTS para
# apuntar al subdirectorio del proyecto concreto, p.ej. ~/.claude/projects/-home-...).
TRANSCRIPT_DIR = os.environ.get(
    "HABLAR_TRANSCRIPTS",
    os.path.expanduser("~/.claude/projects"),
)


# ---------------------------------------------------------------------------
# Limpieza de markdown -> prosa locutable
# ---------------------------------------------------------------------------
def clean_markdown(text: str) -> str:
    # fuera bloques de código ```...```
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    # fuera tablas (líneas con | ... |)
    lines = [ln for ln in text.splitlines() if not re.match(r"\s*\|.*\|\s*$", ln)]
    text = "\n".join(lines)
    # fuera código inline `x`
    text = re.sub(r"`[^`]*`", " ", text)
    # fuera URLs y rutas largas
    text = re.sub(r"https?://\S+", " enlace ", text)
    text = re.sub(r"(/[\w.-]+){2,}", " ruta ", text)
    # quitar marcas md (encabezados, negritas, listas, citas)
    text = re.sub(r"^[#>\-\*\s]+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[\*_~]+", "", text)
    # emojis y símbolos sueltos -> espacio
    text = re.sub(r"[•·→←↔⇒|]+", " ", text)
    # colapsar espacios
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", ". ", text)
    return text.strip()


def last_assistant_message() -> str:
    files = glob.glob(os.path.join(TRANSCRIPT_DIR, "*.jsonl"))
    if not files:
        sys.exit(f"No hay transcripts en {TRANSCRIPT_DIR}")
    # el más reciente = sesión actual
    latest = max(files, key=os.path.getmtime)
    last_text = ""
    with open(latest, encoding="utf-8") as fh:
        for line in fh:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") != "assistant":
                continue
            msg = obj.get("message", {})
            parts = msg.get("content", [])
            chunk = "".join(
                p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"
            )
            if chunk.strip():
                last_text = chunk
    if not last_text:
        sys.exit("No encontré ningún mensaje de texto del asistente.")
    return last_text


def get_text() -> str:
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:])
    if not sys.stdin.isatty():
        data = sys.stdin.read()
        if data.strip():
            return data
    return last_assistant_message()


# ---------------------------------------------------------------------------
# Síntesis
# ---------------------------------------------------------------------------
SOCK = os.environ.get(
    "HABLAR_SOCK",
    os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "hablar.sock"),
)


def send_to_daemon(raw: str) -> bool:
    """Si el daemon está vivo, le mandamos el texto crudo (él limpia) y salimos."""
    import socket

    if not os.path.exists(SOCK):
        return False
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(2)
        s.connect(SOCK)
        s.sendall(raw.encode("utf-8"))
        s.shutdown(socket.SHUT_WR)
        s.close()
        return True
    except OSError:
        return False


def main() -> None:
    raw = get_text()

    # Vía rápida: daemon residente
    if send_to_daemon(raw):
        return

    # Fallback one-shot: cargar modelo en el momento
    text = clean_markdown(raw)
    if not text:
        sys.exit("Nada que locutar tras filtrar markdown.")

    import sounddevice as sd  # solo en el fallback local (la vía socket no lo necesita)
    from synth import make_synth

    synth = make_synth()
    samples, sr = synth.synth(text)
    sd.play(samples, sr)
    sd.wait()


if __name__ == "__main__":
    main()
