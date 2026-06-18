#!/usr/bin/env python3
"""Daemon TTS: Kokoro residente en GPU + socket UNIX.

Carga el modelo una vez y locuta el texto que reciba por el socket, al instante.
Barge-in: un texto nuevo interrumpe el que se está locutando.
Protocolo: el cliente abre el socket, manda UTF-8 y cierra. Línea "PING" -> "OK".
"""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import queue
import sys

import numpy as np
import soundfile as sf

# Reproductor externo (más robusto que sounddevice: sin underruns por el GIL)
_PLAYER = next((p for p in ("paplay", "pw-play", "aplay", "ffplay") if shutil.which(p)), None)


def _play_cmd(path: str) -> list[str]:
    if _PLAYER == "ffplay":
        return ["ffplay", "-autoexit", "-nodisp", "-loglevel", "quiet", path]
    return [_PLAYER, path]

SOCK = os.environ.get(
    "HABLAR_SOCK",
    os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "hablar.sock"),
)
# Silencio artificial entre trozos: 0 por defecto (F5 ya pausa de forma natural).
# Subir solo si quieres pausas extra; valores altos suenan a corte incómodo.
LEAD_MS = int(os.environ.get("HABLAR_LEAD_MS", "250"))         # silencio inicial (no comerse el arranque)
GAP_SENT = int(os.environ.get("HABLAR_GAP_SENT_MS", "0"))      # pausa tras . ! ?
GAP_COMMA = int(os.environ.get("HABLAR_GAP_COMMA_MS", "0"))    # pausa tras , ; :
# Umbral para trocear F5: por debajo, una sola pasada (prosodia natural).
F5_CHUNK_OVER = int(os.environ.get("HABLAR_F5_CHUNK_OVER", "400"))


def log(m: str) -> None:
    print(f"[tts-daemon] {m}", flush=True)


def clean_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    lines = [ln for ln in text.splitlines() if not re.match(r"\s*\|.*\|\s*$", ln)]
    text = "\n".join(lines)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"https?://\S+", " enlace ", text)
    text = re.sub(r"(/[\w.-]+){2,}", " ruta ", text)
    text = re.sub(r"^[#>\-\*\s]+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[\*_~]+", "", text)
    text = re.sub(r"[•·→←↔⇒|]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", ". ", text)
    try:
        from normaliza import normalize_numbers
        text = normalize_numbers(text)   # 5 -> cinco, 2026 -> dos mil veintiséis...
    except Exception:
        pass
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_for_tts(text: str, max_chars: int = 220) -> list[str]:
    """Trozos manejables para F5: por frase, y si una frase es larga, por comas.
    Evita que F5 estime mal la duración y se coma palabras en textos largos."""
    out: list[str] = []
    for sent in split_sentences(text):
        if len(sent) <= max_chars:
            out.append(sent)
            continue
        buf = ""
        for piece in re.split(r"(?<=,)\s+", sent):
            if len(buf) + len(piece) + 1 <= max_chars:
                buf = f"{buf} {piece}".strip()
            else:
                if buf:
                    out.append(buf)
                buf = piece
        if buf:
            out.append(buf)
    return out


class Speaker:
    """Worker único: locuta frase a frase; un texto nuevo cancela el actual."""

    def __init__(self, synth) -> None:  # noqa: ANN001
        self.synth = synth
        self.q: queue.Queue[str] = queue.Queue()
        self.epoch = 0
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, text: str) -> None:
        with self._lock:
            self.epoch += 1            # invalida lo que se esté locutando
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()  # barge-in: corta el reproductor actual
        self.q.put((self.epoch, text))

    def _play(self, samples, sr, lead_ms: int = 0) -> None:  # noqa: ANN001
        # Escribe a WAV temporal y reproduce con un proceso externo (robusto, sin underruns).
        samples = np.asarray(samples, dtype=np.float32)
        if lead_ms:  # colchón de silencio: evita que el reproductor se coma el inicio
            samples = np.concatenate([np.zeros(int(sr * lead_ms / 1000), dtype=np.float32), samples])
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="hablar_")
        os.close(fd)
        sf.write(path, samples, sr, format="WAV")
        try:
            with self._lock:
                self._proc = subprocess.Popen(_play_cmd(path))
            self._proc.wait()
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _loop(self) -> None:
        while True:
            my_epoch, text = self.q.get()
            # XTTS/F5 reparten el texto internamente y mantienen la prosodia:
            # generarlo entero evita los cortes entre frases. Piper/Kokoro sí se trocean.
            if self.synth.name == "xtts":
                units = [text]                       # XTTS reparte internamente
            elif self.synth.name == "f5":
                # texto normal: una sola pasada (natural). Solo troceamos lo muy largo.
                units = chunk_for_tts(text) if len(text) > F5_CHUNK_OVER else [text]
            else:
                units = split_sentences(text)
            for idx, sent in enumerate(units):
                if my_epoch != self.epoch:   # llegó algo más nuevo
                    break
                try:
                    samples, sr = self.synth.synth(sent)
                except Exception as exc:
                    log(f"error síntesis: {exc}")
                    continue
                if my_epoch != self.epoch:
                    break
                # pausa según la puntuación final del trozo (descanso en . , : ;)
                end = sent.rstrip()[-1:] if sent.rstrip() else ""
                gap_ms = GAP_SENT if end in ".!?…" else (GAP_COMMA if end in ",;:" else 40)
                if gap_ms:
                    samples = np.concatenate(
                        [np.asarray(samples, dtype=np.float32), np.zeros(int(sr * gap_ms / 1000), dtype=np.float32)]
                    )
                # colchón de silencio solo al primer trozo (evita comerse el inicio)
                self._play(samples, sr, lead_ms=LEAD_MS if idx == 0 else 0)


def main() -> None:
    from synth import make_synth

    synth = make_synth()
    log(f"motor {synth.name} · voz {synth.voice_name}")
    synth.synth("listo")  # calienta el modelo
    speaker = Speaker(synth)

    if os.path.exists(SOCK):
        os.unlink(SOCK)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK)
    os.chmod(SOCK, 0o600)
    srv.listen(8)
    log(f"escuchando en {SOCK}")

    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                data = b""
                while chunk := conn.recv(65536):
                    data += chunk
                msg = data.decode("utf-8", "replace")
                if msg.strip() == "PING":
                    continue
                text = clean_markdown(msg)
                if text:
                    log(f"locutando {len(text)} chars")
                    speaker.submit(text)
    finally:
        srv.close()
        if os.path.exists(SOCK):
            os.unlink(SOCK)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("saliendo.")
