#!/usr/bin/env python3
"""Narra un PDF o TXT con el motor TTS configurado (Piper/Kokoro/XTTS/F5).

  leer.py documento.pdf [salida.mp3]      genera un MP3 del documento
  leer.py documento.pdf --pages 12-15     solo esas páginas
  leer.py documento.pdf --pages 12-15 -p  lee esas páginas EN DIRECTO (altavoz)

Opciones:
  --pages/-P SPEC   rango de páginas (1-based): "5", "12-15", "5,8,20-", "-3"
  --play/-p         reproduce en streaming según sintetiza (no genera MP3)

Checkpoints: cada trozo se sintetiza a un WAV cacheado en un workdir; si reanudas,
salta lo ya hecho. En MP3 concatena todo al final (atómico: .tmp -> rename).
El caché se comparte entre --play y MP3 para el mismo documento/rango/voz.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

CHUNK_CHARS = int(os.environ.get("LEER_CHUNK", "350"))   # objetivo por síntesis
GAP_MS = int(os.environ.get("LEER_GAP_MS", "350"))        # silencio entre trozos
WORKROOT = os.path.expanduser("~/.cache/dictado/leer")

# Reproductor externo para el modo --play (mismo criterio que el daemon TTS)
_PLAYER = next((p for p in ("paplay", "pw-play", "aplay", "ffplay") if shutil.which(p)), None)


def log(m: str) -> None:
    print(f"[leer] {m}", flush=True)


def _play_cmd(path: str) -> list[str]:
    if _PLAYER == "ffplay":
        return ["ffplay", "-autoexit", "-nodisp", "-loglevel", "quiet", path]
    return [_PLAYER, path]


# ---------------------------------------------------------------------------
# Selección de páginas
# ---------------------------------------------------------------------------
def parse_pages(spec: str, total: int) -> list[int]:
    """'5', '12-15', '5,8,20-', '-3' -> índices 0-based válidos, en orden, sin duplicar.

    Las páginas son 1-based para el usuario. Rangos abiertos: '20-' = de la 20 al final,
    '-3' = de la 1 a la 3. Recorta a [1, total]."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, _, b = part.partition("-")
            start = int(a) if a.strip() else 1
            end = int(b) if b.strip() else total
        else:
            start = end = int(part)
        for p in range(max(1, start), min(total, end) + 1):
            out.append(p - 1)
    seen: set[int] = set()
    res: list[int] = []
    for p in out:
        if 0 <= p < total and p not in seen:
            seen.add(p)
            res.append(p)
    return res


# ---------------------------------------------------------------------------
# Extracción
# ---------------------------------------------------------------------------
def extract_text(path: str, pages: str | None) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        if pages:
            log("aviso: --pages se ignora en .txt (no tiene páginas); leo el fichero entero")
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        total = len(reader.pages)
        idxs = parse_pages(pages, total) if pages else list(range(total))
        if not idxs:
            sys.exit(f"El rango '{pages}' no selecciona ninguna página (el PDF tiene {total}).")
        texts = [(reader.pages[i].extract_text() or "") for i in idxs]
        tag = f" (rango {pages})" if pages else ""
        log(f"{len(idxs)}/{total} páginas extraídas{tag}")
        return "\n\n".join(texts)
    sys.exit(f"Formato no soportado: {ext} (usa .pdf o .txt)")


def clean_text(text: str) -> str:
    # une palabras cortadas con guion a final de línea:  "exemp-\nlo" -> "ejemplo"
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    # números de página solos en una línea
    text = re.sub(r"\n\s*\d{1,4}\s*\n", "\n", text)
    # URLs ilegibles fuera antes de tocar saltos
    text = re.sub(r"https?://\S+", " ", text)
    # doble (o más) salto = fin de párrafo -> centinela que no aparece en texto de PDF
    text = re.sub(r"\n{2,}", "\x00", text)
    # salto simple dentro de párrafo -> espacio (une líneas sueltas en una frase continua)
    text = re.sub(r"\s*\n\s*", " ", text)
    # restaura el centinela como salto de línea real (frontera de párrafo para el troceado)
    text = text.replace("\x00", "\n")
    # colapsa espacios sobrantes (no toca los saltos de párrafo)
    text = re.sub(r"[ \t]{2,}", " ", text)
    try:
        from normaliza import normalize_numbers
        text = normalize_numbers(text)
    except Exception:
        pass
    return text.strip()


def chunk_text(text: str) -> list[str]:
    """Trocea en unidades de ~CHUNK_CHARS respetando frases."""
    out: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        sentences = re.split(r"(?<=[.!?…])\s+", para)
        buf = ""
        for s in sentences:
            if len(buf) + len(s) + 1 <= CHUNK_CHARS:
                buf = f"{buf} {s}".strip()
            else:
                if buf:
                    out.append(buf)
                # frase sola más larga que el límite: pártela por comas
                if len(s) > CHUNK_CHARS:
                    out.extend(p.strip() for p in re.split(r",\s+", s) if p.strip())
                    buf = ""
                else:
                    buf = s
        if buf:
            out.append(buf)
    return out


# ---------------------------------------------------------------------------
# Síntesis con checkpoint (caché por trozo, compartido entre MP3 y --play)
# ---------------------------------------------------------------------------
def make_ensure(work: str, engine: str):
    """Devuelve ensure(i, ch) -> ruta del WAV del trozo i, sintetizándolo si no está
    cacheado. Carga el motor de forma perezosa: si todo está en caché, ni se carga."""
    holder: dict = {"synth": None}

    def ensure(i: int, ch: str) -> str:
        wav = os.path.join(work, f"{i:05d}.wav")
        if os.path.exists(wav) and os.path.getsize(wav) > 44:
            return wav
        if holder["synth"] is None:
            log(f"cargando motor {engine}...")
            from synth import make_synth
            holder["synth"] = make_synth()
        samples, sr = holder["synth"].synth(ch)
        gap = np.zeros(int(sr * GAP_MS / 1000), dtype=np.float32)
        out = np.concatenate([np.asarray(samples, dtype=np.float32), gap])
        tmp = wav + ".tmp"
        sf.write(tmp, out, sr, format="WAV")
        os.rename(tmp, wav)
        return wav

    return ensure


def play_stream(chunks: list[str], ensure) -> None:  # noqa: ANN001
    """Lee en directo: un hilo sintetiza por delante (prefetch) y el principal
    reproduce en orden, así no hay huecos entre trozos."""
    import queue
    import threading

    if _PLAYER is None:
        sys.exit("No hay reproductor de audio (instala pipewire/pulseaudio o ffmpeg).")

    q: queue.Queue = queue.Queue(maxsize=3)   # prefetch acotado: no sintetiza todo por delante
    err: dict = {}

    def producer() -> None:
        try:
            for i, ch in enumerate(chunks):
                q.put(ensure(i, ch))
        except Exception as exc:  # noqa: BLE001
            err["e"] = exc
        finally:
            q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    n = 0
    while True:
        wav = q.get()
        if wav is None:
            break
        n += 1
        log(f"▶ {n}/{len(chunks)}")
        subprocess.run(_play_cmd(wav))
    if "e" in err:
        raise err["e"]


def concat_mp3(chunks: list[str], work: str, out_mp3: str, ensure) -> None:  # noqa: ANN001
    t0 = time.monotonic()
    for i, ch in enumerate(chunks):
        ensure(i, ch)
        done = i + 1
        if done % 10 == 0 or done == len(chunks):
            el = time.monotonic() - t0
            rate = done / el if el else 0
            eta = (len(chunks) - done) / rate if rate else 0
            log(f"{done}/{len(chunks)} trozos · {rate:.1f}/s · ETA {eta:.0f}s")

    listfile = os.path.join(work, "concat.txt")
    with open(listfile, "w") as fh:
        for i in range(len(chunks)):
            fh.write(f"file '{os.path.join(work, f'{i:05d}.wav')}'\n")
    tmp_mp3 = out_mp3 + ".tmp"
    log("concatenando a MP3...")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", listfile, "-c:a", "libmp3lame", "-q:a", "4", "-f", "mp3", tmp_mp3],
        check=True,
    )
    os.rename(tmp_mp3, out_mp3)
    dur = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nk=1:nw=1", out_mp3],
        capture_output=True, text=True,
    ).stdout.strip()
    log(f"LISTO -> {out_mp3}  ({float(dur or 0)/60:.1f} min)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_argv(argv: list[str]) -> tuple[bool, str | None, list[str]]:
    play = False
    pages: str | None = None
    positional: list[str] = []
    it = iter(argv)
    for a in it:
        if a in ("--play", "-p"):
            play = True
        elif a in ("--pages", "--page", "-P"):
            pages = next(it, None)
            if pages is None:
                sys.exit("--pages requiere un valor, ej: --pages 12-15")
        elif a.startswith("--pages="):
            pages = a.split("=", 1)[1]
        elif a.startswith("-") and a != "-":
            sys.exit(f"opción desconocida: {a}")
        else:
            positional.append(a)
    return play, pages, positional


def main() -> None:
    play, pages, positional = parse_argv(sys.argv[1:])
    if not positional:
        sys.exit("uso: leer.py <documento.pdf|.txt> [salida.mp3] [--pages 12-15] [--play]")
    src = os.path.abspath(positional[0])
    if not os.path.exists(src):
        sys.exit(f"no existe: {src}")

    if len(positional) > 1:
        out_mp3 = positional[1]
    elif pages:
        tag = re.sub(r"[^0-9-]+", "_", pages).strip("_")
        out_mp3 = os.path.splitext(src)[0] + f".p{tag}.mp3"
    else:
        out_mp3 = os.path.splitext(src)[0] + ".mp3"

    text = clean_text(extract_text(src, pages))
    chunks = chunk_text(text)
    if not chunks:
        sys.exit("No se extrajo texto legible del documento (¿PDF escaneado sin OCR?).")

    engine = os.environ.get("HABLAR_ENGINE", "piper")
    voice = os.environ.get("HABLAR_PIPER_VOICE", os.environ.get("HABLAR_VOICE", ""))
    # workdir estable por (fichero, motor, voz, troceado, páginas): permite reanudar
    key = hashlib.sha1(
        f"{src}|{engine}|{voice}|{CHUNK_CHARS}|{pages or 'all'}".encode()
    ).hexdigest()[:12]
    work = os.path.join(WORKROOT, key)
    os.makedirs(work, exist_ok=True)
    mode = "directo" if play else "MP3"
    log(f"{len(chunks)} trozos · motor {engine} · modo {mode} · cache {work}")

    ensure = make_ensure(work, engine)
    if play:
        play_stream(chunks, ensure)
        log("fin.")
    else:
        concat_mp3(chunks, work, out_mp3, ensure)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("interrumpido.")
