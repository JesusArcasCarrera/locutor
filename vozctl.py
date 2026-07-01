#!/usr/bin/env python3
"""Cliente de control del daemon TTS (socket UNIX, protocolo JSON).

Uso:
  vozctl.py pause|resume|stop|next|prev|status
  vozctl.py speed 1.2
  vozctl.py speak "una frase"                 # locuta ya (mode=replace)
  vozctl.py read <fichero.txt|->              # trocea por frases y lee con ids
  vozctl.py events                            # imprime los eventos (para depurar)

Devuelve la respuesta JSON del daemon por stdout. Código de salida !=0 si el
daemon no está activo o responde error.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys

SOCK = os.environ.get(
    "HABLAR_SOCK",
    os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "hablar.sock"),
)


def connect() -> socket.socket:
    if not os.path.exists(SOCK):
        sys.exit("daemon TTS no activo (arráncalo con: voz on)")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    try:
        s.connect(SOCK)
    except OSError as exc:
        sys.exit(f"no pude conectar al daemon: {exc}")
    return s


def send_one(obj: dict) -> dict:
    """Manda una orden y devuelve la primera línea JSON de respuesta."""
    s = connect()
    try:
        s.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        line = buf.split(b"\n", 1)[0]
        if not line.strip():
            return {}
        return json.loads(line)
    finally:
        s.close()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def cmd_read(path: str) -> dict:
    text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    items = [{"id": f"s{i}", "text": s} for i, s in enumerate(split_sentences(text))]
    if not items:
        sys.exit("nada que leer")
    return send_one({"cmd": "speak", "items": items, "mode": "replace"})


def cmd_events() -> None:
    s = connect()
    s.settimeout(None)
    try:
        s.sendall(b'{"cmd":"subscribe"}\n')
        buf = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip():
                    print(line.decode("utf-8", "replace"), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        s.close()


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    simple = {"pause", "resume", "stop", "next", "prev", "status"}
    if cmd in simple:
        resp = send_one({"cmd": cmd})
    elif cmd == "speed":
        if len(sys.argv) < 3:
            sys.exit("uso: vozctl.py speed <factor>  (ej 1.2)")
        resp = send_one({"cmd": "speed", "value": float(sys.argv[2])})
    elif cmd == "speak":
        if len(sys.argv) < 3:
            sys.exit("uso: vozctl.py speak <texto>")
        resp = send_one({"cmd": "speak", "text": " ".join(sys.argv[2:])})
    elif cmd == "read":
        if len(sys.argv) < 3:
            sys.exit("uso: vozctl.py read <fichero|->")
        resp = cmd_read(sys.argv[2])
    elif cmd == "events":
        cmd_events()
        return
    else:
        sys.exit(f"orden desconocida: {cmd}")

    print(json.dumps(resp, ensure_ascii=False))
    if resp.get("error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
