# locutor

TTS local multi-motor para Linux: convierte texto en voz **sin servicios en la
nube**. Soporta varios motores (Piper en CPU, Kokoro en GPU, y opcionalmente
clonación XTTS/F5), narra documentos PDF/TXT a MP3 o en directo, y se controla
todo con un único dispatcher: `voz`.

> Es la parte de **lectura/locución** separada del proyecto `dictado` (STT,
> reconocimiento de voz). La **clonación de voz** (F5) vive en otro proyecto
> aparte (`f5`, privado). Aquí solo está el TTS y la lectura de documentos.

## Qué incluye

- **`voz`** — dispatcher único (bash) para todo: locutar, leer documentos,
  cambiar de motor/voz, arrancar/parar el daemon.
- **Daemon TTS residente** (`tts_daemon.py` + `tts-daemon.service`): mantiene el
  modelo cargado en memoria/GPU y locuta al instante por un socket UNIX, con
  *barge-in* (un texto nuevo interrumpe el anterior).
- **Síntesis a demanda** (`hablar.py`): locuta un texto, stdin, o la última
  respuesta del asistente; usa el daemon si está vivo, o carga el modelo al vuelo.
- **Lectura de documentos** (`leer.py`): narra un PDF/TXT a MP3 o en directo,
  con troceado por frases, normalización de números y **checkpoints reanudables**
  (cachea cada trozo; si reanudas, salta lo ya hecho).
- **Motores** (`synth.py`): Piper (CPU, ligero), Kokoro (GPU, onnx), y
  opcionalmente XTTS-v2 / F5 para voz clonada.

## Motores

| Engine   | Coste      | Notas                                              |
|----------|------------|----------------------------------------------------|
| `piper`  | CPU ligero | Por defecto. Voces `.onnx` en `models/piper/`.     |
| `kokoro` | GPU (onnx) | Voces integradas (`ef_dora`, `em_alex`, …).        |
| `xtts`   | GPU pesado | Voz clonada (Coqui XTTS-v2). Opcional.             |
| `f5`     | GPU pesado | Voz clonada (F5-Spanish), máxima fidelidad. Opcional. |

## Instalación

```bash
git clone <este-repo> locutor && cd locutor
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` instala el núcleo + Piper + Kokoro. Los motores de clonación
(XTTS/F5) están comentados: descoméntalos solo si los usas (van mejor en venvs
propios `.venv-xtts` / `.venv-f5` por conflictos de cuDNN).

Binarios externos necesarios (no se instalan con pip):

- `ffmpeg` y `ffprobe` — concatenado a MP3 en `leer.py`.
- Un reproductor de audio: `paplay`, `pw-play`, `aplay` o `ffplay`.

## Descarga de modelos (no van en el repo)

Los modelos pesan cientos de MB y **están en `.gitignore`**. Descárgalos a
`models/`:

**Kokoro** (releases de [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx/releases)):

```bash
mkdir -p models
curl -L -o models/kokoro-v1.0.onnx \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

**Piper** (voces de [Hugging Face](https://huggingface.co/rhasspy/piper-voices)):

```bash
# con el propio piper:
.venv/bin/python -m piper.download_voices es_ES-sharvard-medium --download-dir models/piper
```

Las voces Piper van en `models/piper/<voz>.onnx` (+ su `.json`). Ejemplos en
español: `es_ES-sharvard-medium`, `es_ES-davefx-medium`, `es_MX-claude-high`.

El directorio de modelos se autodetecta como `./models` junto al script; se
puede sobreescribir con `HABLAR_MODELDIR`.

## Uso

```bash
# Locutar
voz say "hola, esto es una prueba"     # texto directo
echo "hola" | voz say                  # desde stdin
voz say                                # locuta la última respuesta del asistente

# Leer documentos
voz leer documento.pdf                 # -> documento.mp3 (reanudable)
voz leer documento.pdf salida.mp3      # nombre de salida explícito
voz leer documento.pdf --pages 12-15   # solo esas páginas
voz leer documento.pdf --pages 12-15 --play   # en directo por altavoz

# Motor y voz
voz engine kokoro ef_dora              # cambia a Kokoro (GPU) con esa voz
voz engine piper es_ES-sharvard-medium # cambia a Piper (CPU) con esa voz
voz voices                             # lista voces disponibles
voz voice                              # perfiles de voz clonada (F5)

# Daemon
voz on | off                           # arranca / apaga el daemon (off libera GPU)
voz status                             # resumen: motor, voz, VRAM
voz tts start|stop|restart|status|logs
```

La configuración persistente (motor/voz activos) se guarda en
`~/.config/dictado/voz.env` y se edita con `voz engine`, `voz set`, etc.

## Daemon como servicio (systemd --user)

Para tener el TTS siempre listo sin recargar el modelo en cada uso:

```bash
mkdir -p ~/.config/systemd/user
cp tts-daemon.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now tts-daemon.service
```

El servicio ejecuta `~/Code/linux/locutor/run-tts-daemon.sh`; ajusta esa ruta en
`tts-daemon.service` si clonas el repo en otro sitio. `voz on/off` lo arranca y
para (apagarlo libera la VRAM).

## Variables de entorno útiles

| Variable             | Para qué                                            |
|----------------------|-----------------------------------------------------|
| `HABLAR_ENGINE`      | `piper` (def) · `kokoro` · `xtts` · `f5`            |
| `HABLAR_MODELDIR`    | Dir de modelos (def: `./models` junto al script)    |
| `HABLAR_VOICE`       | Voz Kokoro (`ef_dora`, …)                            |
| `HABLAR_PIPER_VOICE` | Voz Piper (`es_ES-sharvard-medium`, …)              |
| `HABLAR_SPEED`       | Velocidad (1.0 = normal)                            |
| `HABLAR_TRANSCRIPTS` | Dir de transcripts del asistente para `voz say`     |
| `LEER_CHUNK`         | Tamaño de trozo al leer documentos                  |

## Proyectos relacionados

- **dictado** — STT (reconocimiento de voz), proyecto aparte. El subcomando
  `voz stt` controla su servicio vía systemd.
- **f5** — clonación de voz (XTTS/F5), proyecto privado aparte. Los subcomandos
  `voz clone` / `voz cosecha` / `voz revisar` viven allí; aquí solo avisan.

## Licencia

MIT — ver [LICENSE](LICENSE).
