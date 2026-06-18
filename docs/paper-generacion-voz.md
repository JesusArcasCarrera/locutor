# Generación de voz (TTS): entrenamiento e inferencia

*Paper interno del proyecto `dictado`. Describe cómo se entrena la voz clonada y
cómo se sintetiza en producción. Fiel al código en `synth.py`, `tts_daemon.py`,
`leer.py`, `build_dataset.py`, `cosecha_abby.py` y `train.sh`.*

## 1. Resumen

El sistema sintetiza voz con una arquitectura **multi-motor** (`synth.py`) que
abstrae cuatro backends bajo una misma interfaz `synth(text) -> (samples, sr)`:

| Motor | Coste | Idioma | Uso |
|---|---|---|---|
| **Piper** | CPU, 0 VRAM | mono (es) | default, audiolibros largos (~10× realtime) |
| **Kokoro** | GPU ~644 MiB | multi (`lang` por llamada) | voces sintéticas rápidas |
| **XTTS-v2** | GPU | multi | clonación zero-shot, mantiene timbre cross-lingual |
| **F5-TTS** | GPU | es (fine-tune) | **clonación de máxima fidelidad** |

El motor "de autor" del proyecto es **F5-TTS** con un checkpoint español
(`jpgallegoar/F5-Spanish`) fine-tuneado sobre la voz objetivo ("Abby"). El resto
de este paper se centra en F5, que es donde está el trabajo propio.

## 2. Fundamento: F5-TTS

F5-TTS es un modelo de **flow matching** (no autorregresivo) **char-based**: no usa
G2P, ni text encoder fonémico, ni predictor de duración ni aligner explícito. El
texto entra como **secuencia de caracteres**, se rellena con tokens de relleno
hasta la longitud del audio y se refina con bloques ConvNeXt antes de
concatenarse con la representación de voz. El modelo aprende la relación
grafema→sonido **implícitamente** del dataset.

Consecuencia práctica (relevante para [g2p](idea-g2p-fonemas.md)): el `vocab.txt`
del checkpoint son **2545 caracteres**, no fonemas. Pronuncia bien lo que vio en
español y "a la española" lo que no (palabras inglesas, siglas).

La síntesis es **estocástica**: misma entrada → audio distinto, salvo que se fije
la semilla (`HABLAR_F5_SEED`, default 42).

## 3. Entrenamiento (clonación por fine-tune)

No se entrena desde cero: se **fine-tunea** el checkpoint base español con clips
de la voz objetivo. Pipeline completo, todo idempotente y reanudable:

### 3.1 Cosecha de audio — `cosecha_abby.py` (`voz cosecha`)

Extrae **solo** los fragmentos de la voz objetivo de vídeos con varios hablantes:

```
ffmpeg → Demucs (quita música) → Whisper (segmenta + texto)
       → ECAPA-TDNN (huella de locutor por segmento)
       → coseno vs centroide de la voz objetivo (umbral alto)
       → fusiona en utterances de 3-12 s → wavs/ + metadata.csv
```

El reconocedor de locutor es **SpeechBrain ECAPA-TDNN**
(`speechbrain/spkrec-ecapa-voxceleb`). El enrolamiento usa clips de referencia
limpios (`voces_limpias/*.wav`) para calcular el centroide. `COSECHA_THRESH`
(0.45 por defecto) controla cuánto se descarta. Salida a una carpeta de revisión
(`revisar_cosecha.py`, `voz revisar`) para escuchar y descartar falsos positivos
antes de tocar el dataset.

### 3.2 Construcción del dataset — `build_dataset.py`

Convierte clips a formato F5 (`build_dataset.py:70`):

- `ffmpeg` extrae audio **mono 24 kHz**, con `highpass=f=60` y `loudnorm` (build_dataset.py:30).
- Whisper `large-v3-turbo` transcribe con timestamps (`vad_filter=True`).
- `merge_segments` (build_dataset.py:39) agrupa segmentos consecutivos en
  **utterances de 3-12 s** (constantes `MIN_S`, `MAX_S`).
- Salida: `wavs/abby_NNNN.wav` + `metadata.csv` en formato F5 (`audio_file|text`,
  rutas absolutas), escrito **atómicamente** (`.tmp` + `os.replace`).

### 3.3 Fine-tune — `train.sh`

Lanza `f5_tts/train/finetune_cli.py` vía `accelerate` (1 GPU, fp16):

```
--exp_name F5TTS_Base  --pretrain <F5-Spanish/model_1200000.safetensors>  --finetune
--tokenizer custom --tokenizer_path <dataset>_custom/vocab.txt
--learning_rate 1e-5  --batch_size_per_gpu 2000 --batch_size_type frame
--epochs 300  --num_warmup_updates 100
--save_per_updates 500 --last_per_updates 100 --keep_last_n_checkpoints 3
```

Notas de diseño:

- **LR bajo (1e-5)**: fine-tune suave, no destruye el conocimiento del base.
- **Batch por *frames*** (no por muestras): 2000 frames/GPU, normaliza el cómputo
  frente a clips de longitud variable.
- **Checkpoints frecuentes** (cada 100/500 updates, conserva los 3 últimos):
  cumple la regla de reanudación; un corte no obliga a reentrenar desde 0.
- **Log persistente** con timestamp en `finetune/logs/train-<TS>.log` (tee).
- El **punto dulce** observado: ~3000 updates suenan naturales pero dejan seseo
  residual; más updates lo curan a costa de algo de artefacto. Por eso se
  conservan varios checkpoints y se elige a oído.

El resultado (`model.safetensors` + `vocab.txt`) se guarda como perfil en
`models/f5voices/<nombre>/` junto a `ref.wav` + `ref.txt`. `voz voice <perfil>`
carga el checkpoint propio si existe, o cae al base F5-Spanish (zero-shot).

## 4. Inferencia

### 4.1 Síntesis F5 — `synth.py:110` (`F5Synth`)

Carga `F5TTS(model="F5TTS_Base", ckpt_file=…, vocab_file=…)` y mantiene como
estado el audio de referencia (`ref.wav`) y su transcripción (`ref.txt`). Cada
llamada `infer()` recibe el `gen_text` y reproduce el **timbre** de la referencia.
Mandos de prosodia, todos por entorno (`voz set`):

| Var | Default | Efecto |
|---|---|---|
| `HABLAR_F5_NFE` | 32 | pasos de flow-matching. Latencia: 32≈3.4s, 16≈1.5s, 8≈0.8s |
| `HABLAR_F5_CFG` | 2.0 | classifier-free guidance: +alto = más fiel a la referencia |
| `HABLAR_F5_SPEED` | 1.0 | <1 = más pausado |
| `HABLAR_F5_SWAY` | -1.0 | sway sampling: expresividad |
| `HABLAR_F5_SEED` | 42 | semilla; -1 = aleatorio |

### 4.2 Normalización de texto — `normaliza.py`

Antes de sintetizar, `normalize_numbers` convierte dígitos a palabras
(`5`→cinco, `2026`→dos mil veintiséis, `20%`→veinte por ciento, horas, ordinales,
decimales). F5 lee fatal los dígitos crudos. **Es solo-español** (`num2words(lang="es")`):
en texto inglés diría los números en español — limitación conocida.

### 4.3 Daemon residente — `tts_daemon.py`

Para respuesta instantánea, el modelo queda cargado en un servicio systemd
(`tts-daemon.service`) escuchando en un **socket UNIX**. Protocolo: el cliente
abre, manda UTF-8, cierra; `PING`→noop. Características:

- **Limpieza de markdown** (`clean_markdown`): elimina bloques de código, tablas,
  inline code, URLs y rutas → solo prosa locutable.
- **Troceado por motor** (`_loop`, tts_daemon.py:131): XTTS reparte internamente;
  F5 se trocea solo si el texto supera `HABLAR_F5_CHUNK_OVER` (400 chars), para no
  perder prosodia natural; Piper/Kokoro van por frase.
- **Barge-in**: un texto nuevo incrementa una `epoch` y mata el reproductor actual
  (tts_daemon.py:106) → interrumpe lo que se esté locutando.
- **Reproducción robusta**: escribe WAV temporal y reproduce con proceso externo
  (`paplay`/`pw-play`/`aplay`/`ffplay`) para evitar underruns por el GIL.

Cliente: `hablar.py`/`voz say` detectan el socket; si no hay daemon, hacen
fallback one-shot (cargan el modelo en el momento).

### 4.4 Documento → audio — `leer.py` (`voz leer`)

Narra PDF/TXT entero o por páginas (`--pages 12-15`), a MP3 o **en directo**
(`--play`). Checkpoint por trozo: cada unidad de ~350 chars se sintetiza a un WAV
cacheado en `~/.cache/dictado/leer/<key>/` (key = fichero+motor+voz+troceado+páginas);
reanudable. El modo `--play` usa un hilo productor (prefetch acotado) que sintetiza
por delante mientras el principal reproduce en orden, sin huecos. El caché se
comparte entre `--play` y la generación de MP3.

## 5. Limitaciones conocidas

- **Monolingüe efectivo**: F5-Spanish pronuncia el inglés "a la española"
  (ver [idea-g2p-fonemas.md](idea-g2p-fonemas.md)).
- **Normalización solo-es**: los números en texto inglés salen en español.
- **Estocasticidad**: requiere semilla fija para resultados reproducibles.
- **Seseo residual** según el número de updates del fine-tune.
