#!/usr/bin/env python3
"""Daemon TTS: motor residente (Kokoro/Piper/XTTS/F5) + socket UNIX de control.

Carga el modelo una vez y locuta el texto que reciba, al instante. Además de
locutar, es un **servicio de lectura** con cola de frases, transporte
(pausa/reanuda/stop/siguiente/anterior/velocidad) y eventos de progreso para que
un cliente (Foliate, luna...) resalte la frase que suena.

Protocolo del socket (UNIX stream). Una conexión puede ser:

  · Texto crudo (compat): el cliente manda UTF-8 y cierra -> se locuta ya.
  · "PING\\n" -> "OK\\n".
  · JSON por líneas (una orden por línea, framing por '\\n'):
      {"cmd":"speak","items":[{"id":"c1","text":"..."}],"mode":"replace|enqueue"}
      {"cmd":"speak","text":"..."}          # atajo de una sola frase
      {"cmd":"pause"} {"cmd":"resume"} {"cmd":"stop"}
      {"cmd":"next"} {"cmd":"prev"}         # saltar/rebobinar una frase
      {"cmd":"speed","value":1.2}           # aplica a las frases siguientes
      {"cmd":"status"}                      # devuelve estado actual
      {"cmd":"subscribe"}                   # la conexión pasa a recibir eventos
    Respuestas y eventos van como líneas JSON:
      {"ok":true}  {"error":"..."}
      {"event":"speaking","id":"c1","index":3,"total":10}
      {"event":"state","state":"playing|paused|idle"}
      {"event":"done"}
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import sys

import numpy as np
import soundfile as sf

# Reproductor externo (más robusto que sounddevice: sin underruns por el GIL).
# Debe ser pausable con SIGSTOP/SIGCONT (todos estos lo son).
_PLAYER = next((p for p in ("paplay", "pw-play", "aplay", "ffplay") if shutil.which(p)), None)


def _play_cmd(path: str) -> list[str]:
    if _PLAYER == "ffplay":
        return ["ffplay", "-autoexit", "-nodisp", "-loglevel", "quiet", path]
    return [_PLAYER, path]

SOCK = os.environ.get(
    "HABLAR_SOCK",
    os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "hablar.sock"),
)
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
    """Trozos manejables para F5: por frase, y si una frase es larga, por comas."""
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


# ---------------------------------------------------------------------------
# Bus de eventos: reparte líneas JSON a los clientes suscritos.
# ---------------------------------------------------------------------------
class Client:
    """Conexión con envío serializado (varios hilos escriben en el mismo socket)."""

    def __init__(self, conn: socket.socket) -> None:
        self.conn = conn
        self._lock = threading.Lock()

    def send(self, obj: dict) -> bool:
        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            try:
                self.conn.sendall(line)
                return True
            except OSError:
                return False


class EventHub:
    def __init__(self) -> None:
        self._subs: set[Client] = set()
        self._lock = threading.Lock()

    def add(self, c: Client) -> None:
        with self._lock:
            self._subs.add(c)

    def remove(self, c: Client) -> None:
        with self._lock:
            self._subs.discard(c)

    def emit(self, obj: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for c in subs:
            if not c.send(obj):
                self.remove(c)


# ---------------------------------------------------------------------------
# Motor de reproducción: playlist con índice + transporte.
# ---------------------------------------------------------------------------
class Player:
    """Locuta una lista de frases con id. Un `gen` (generación) se incrementa en
    cualquier orden que deba abortar la reproducción en curso (replace/stop/
    next/prev); pausa/reanuda NO tocan `gen` (paran el proceso con SIGSTOP)."""

    def __init__(self, synth, hub: EventHub) -> None:  # noqa: ANN001
        self.synth = synth
        self.hub = hub
        self.items: list[dict] = []     # [{id, text}]
        self.index = 0
        self.state = "idle"             # idle | playing | paused
        self.speed: float | None = None
        self.gen = 0
        self._proc: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._wake = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    # -- órdenes -----------------------------------------------------------
    def speak_text(self, text: str, mode: str = "replace") -> int:
        """Expande texto suelto en frases (según el motor) con ids automáticos y
        lo carga. Para `voz say` y el atajo {"cmd":"speak","text":...}."""
        units = self._synth_units(text)
        items = [{"id": f"auto{i}", "text": u} for i, u in enumerate(units)]
        self.load(items, mode=mode)
        return len(items)

    def load(self, items: list[dict], mode: str = "replace") -> None:
        with self._lock:
            if mode == "enqueue" and self.items and self.state != "idle":
                self.items.extend(items)
            else:
                self.gen += 1
                self._kill_proc()
                self.items = list(items)
                self.index = 0
            if self.items:
                self.state = "playing"
        self._wake.set()
        self._emit_state()

    def pause(self) -> None:
        with self._lock:
            if self.state != "playing":
                return
            self.state = "paused"
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.send_signal(signal.SIGSTOP)
                except OSError:
                    pass
        self._emit_state()

    def resume(self) -> None:
        with self._lock:
            if self.state != "paused":
                return
            self.state = "playing"
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.send_signal(signal.SIGCONT)
                except OSError:
                    pass
        self._wake.set()
        self._emit_state()

    def stop(self) -> None:
        with self._lock:
            self.gen += 1
            self._resume_proc()   # si estaba STOPeado, hay que continuarlo para poder matarlo
            self._kill_proc()
            self.items = []
            self.index = 0
            self.state = "idle"
        self._emit_state()

    def skip(self, delta: int) -> None:
        with self._lock:
            if not self.items:
                return
            self.gen += 1
            new_index = self.index + delta
            self.index = max(0, min(new_index, len(self.items)))
            self._resume_proc()
            self._kill_proc()
            self.state = "playing" if self.index < len(self.items) else "idle"
        self._wake.set()
        self._emit_state()

    def set_speed(self, value: float) -> None:
        with self._lock:
            self.speed = value if value and value > 0 else None

    def status(self) -> dict:
        with self._lock:
            cur = self.items[self.index] if 0 <= self.index < len(self.items) else None
            return {
                "ok": True,
                "state": self.state,
                "index": self.index,
                "total": len(self.items),
                "id": cur["id"] if cur else None,
                "speed": self.speed,
                "engine": self.synth.name,
            }

    # -- internos ----------------------------------------------------------
    def _kill_proc(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass

    def _resume_proc(self) -> None:
        """Continúa un proceso STOPeado para que terminate() surta efecto."""
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.send_signal(signal.SIGCONT)
            except OSError:
                pass

    def _emit_state(self) -> None:
        self.hub.emit({"event": "state", "state": self.state})

    def _synth_units(self, text: str) -> list[str]:
        # XTTS/F5 mantienen prosodia repartiendo internamente; no los troceamos
        # (salvo F5 muy largo). Piper/Kokoro sí por frase.
        if self.synth.name == "xtts":
            return [text]
        if self.synth.name == "f5":
            return chunk_for_tts(text) if len(text) > F5_CHUNK_OVER else [text]
        return split_sentences(text) or [text]

    def _play(self, samples, sr, lead_ms: int = 0) -> bool:  # noqa: ANN001
        """Reproduce un WAV con proceso externo. True si terminó natural, False si
        se abortó (terminate)."""
        samples = np.asarray(samples, dtype=np.float32)
        if lead_ms:
            samples = np.concatenate([np.zeros(int(sr * lead_ms / 1000), dtype=np.float32), samples])
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="hablar_")
        os.close(fd)
        sf.write(path, samples, sr, format="WAV")
        try:
            with self._lock:
                self._proc = subprocess.Popen(_play_cmd(path))
                proc = self._proc
            rc = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            return rc == 0
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _loop(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                if self.state == "paused":
                    self._wake.clear()
                    continue
                if not self.items or self.index >= len(self.items):
                    if self.items and self.index >= len(self.items):
                        self.items = []
                        self.index = 0
                        self.state = "idle"
                        self.hub.emit({"event": "done"})
                        self._emit_state()
                    self._wake.clear()
                    continue
                my_gen = self.gen
                i = self.index
                item = self.items[i]
                speed = self.speed

            # Síntesis (puede tardar; sin lock para no bloquear controles).
            try:
                samples, sr = self.synth.synth(item["text"], speed)
            except Exception as exc:
                log(f"error síntesis id={item.get('id')}: {exc}")
                with self._lock:
                    if my_gen == self.gen:
                        self.index += 1
                continue

            with self._lock:
                if my_gen != self.gen:
                    continue   # llegó una orden que cambió el rumbo
            self.hub.emit({"event": "speaking", "id": item["id"], "index": i, "total": len(self.items)})

            # pausa según puntuación final del trozo
            end = item["text"].rstrip()[-1:] if item["text"].rstrip() else ""
            gap_ms = GAP_SENT if end in ".!?…" else (GAP_COMMA if end in ",;:" else 40)
            if gap_ms:
                samples = np.concatenate(
                    [np.asarray(samples, dtype=np.float32), np.zeros(int(sr * gap_ms / 1000), dtype=np.float32)]
                )

            finished = self._play(samples, sr, lead_ms=LEAD_MS if i == 0 else 0)

            with self._lock:
                if my_gen != self.gen:
                    continue   # stop/next/prev/replace ya ajustó index
                if finished:
                    self.index += 1
                # si no terminó pero gen no cambió, se repite el mismo trozo


# ---------------------------------------------------------------------------
# Manejo de conexiones
# ---------------------------------------------------------------------------
def _norm_items(msg: dict) -> list[dict]:
    items = msg.get("items")
    if items is None:
        t = msg.get("text", "")
        items = [{"id": "raw", "text": t}] if t else []
    out = []
    for k, it in enumerate(items):
        text = clean_markdown(str(it.get("text", "")))
        if text:
            out.append({"id": str(it.get("id", k)), "text": text})
    return out


def handle_command(client: Client, player: Player, hub: EventHub, line: bytes) -> None:
    try:
        msg = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        client.send({"error": "json inválido"})
        return
    cmd = msg.get("cmd")
    if cmd == "speak":
        mode = msg.get("mode", "replace")
        if msg.get("items") is None:
            # atajo {"cmd":"speak","text":...}: expande en frases internamente
            text = clean_markdown(str(msg.get("text", "")))
            if not text:
                client.send({"error": "nada que locutar"})
                return
            total = player.speak_text(text, mode=mode)
        else:
            # el cliente controla la granularidad (una frase = una unidad resaltable)
            items = _norm_items(msg)
            if not items:
                client.send({"error": "nada que locutar"})
                return
            player.load(items, mode=mode)
            total = len(items)
        log(f"speak {total} frases (mode={mode})")
        client.send({"ok": True, "total": total})
    elif cmd == "pause":
        player.pause(); client.send({"ok": True})
    elif cmd == "resume":
        player.resume(); client.send({"ok": True})
    elif cmd == "stop":
        player.stop(); client.send({"ok": True})
    elif cmd == "next":
        player.skip(1); client.send({"ok": True})
    elif cmd == "prev":
        player.skip(-1); client.send({"ok": True})
    elif cmd == "speed":
        try:
            player.set_speed(float(msg.get("value", 1.0)))
            client.send({"ok": True})
        except (TypeError, ValueError):
            client.send({"error": "value inválido"})
    elif cmd == "status":
        client.send(player.status())
    elif cmd == "subscribe":
        hub.add(client)
        client.send(player.status())
    elif cmd in ("ping", "PING"):
        client.send({"ok": True})
    else:
        client.send({"error": f"cmd desconocido: {cmd!r}"})


def handle_conn(conn: socket.socket, player: Player, hub: EventHub) -> None:
    client = Client(conn)
    try:
        first = conn.recv(65536)
    except OSError:
        conn.close()
        return
    if not first:
        conn.close()
        return

    lead = first.lstrip()[:1]
    if lead == b"{":
        # Modo JSON: órdenes por línea; la conexión puede quedar viva (subscribe).
        buf = first
        try:
            while True:
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    if raw.strip():
                        handle_command(client, player, hub, raw)
                more = conn.recv(65536)
                if not more:
                    break
                buf += more
            if buf.strip():
                handle_command(client, player, hub, buf)
        except OSError:
            pass
        finally:
            hub.remove(client)
            conn.close()
        return

    if first.strip() == b"PING":
        client.send({"ok": True})
        conn.close()
        return

    # Modo compat: texto crudo hasta EOF -> locutar ya.
    data = first
    try:
        while True:
            more = conn.recv(65536)
            if not more:
                break
            data += more
    except OSError:
        pass
    text = clean_markdown(data.decode("utf-8", "replace"))
    if text:
        log(f"locutando {len(text)} chars (texto crudo)")
        player.speak_text(text, mode="replace")
    conn.close()


def main() -> None:
    from synth import make_synth

    synth = make_synth()
    log(f"motor {synth.name} · voz {synth.voice_name}")
    synth.synth("listo")  # calienta el modelo
    hub = EventHub()
    player = Player(synth, hub)

    if os.path.exists(SOCK):
        os.unlink(SOCK)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK)
    os.chmod(SOCK, 0o600)
    srv.listen(16)
    log(f"escuchando en {SOCK}")

    try:
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=handle_conn, args=(conn, player, hub), daemon=True).start()
    finally:
        srv.close()
        if os.path.exists(SOCK):
            os.unlink(SOCK)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("saliendo.")
