# Roadmap: adentrarse en redes de audio (síntesis / TTS)

*Proyecto de aprendizaje a medio/largo plazo. Filosofía elegida: **no entrenar
desde cero** (carísimo), sino **entender por dentro los modelos que ya usamos**
(F5-TTS y vecinos), conocer sus limitaciones y **reutilizar/adaptar** lo que se
pueda. Foco: síntesis. Ritmo: ratos sueltos → todo en sesiones autoconclusivas de
1-3 h.*

Laboratorio = tu propio sistema: F5-Spanish fine-tuneado con Abby, la 3060, y los
scripts de ablation que ya tienes (`work/bench_nfe.py`, `work/ladder_big.py`).

---

## Mapa mental: la cadena de un TTS moderno

Antes de nada, el esquema al que volver siempre. Todo TTS neuronal moderno tiene
estas piezas (algunas fusionadas según el modelo):

```
texto
  │  [1] FRONTEND          normaliza números/símbolos · (G2P si es fonémico)
  ▼
tokens de texto           caracteres (F5) o fonemas IPA (Piper)
  │  [2] MODELO ACÚSTICO   texto + ref → representación intermedia
  ▼
mel-spectrogram           "imagen" tiempo×frecuencia del audio
  │  [3] VOCODER           mel → forma de onda
  ▼
waveform (24 kHz)
```

F5 colapsa [2] en un solo modelo de **flow matching** que genera el mel
directamente, condicionado por el audio de referencia (clonación), y usa **Vocos**
como vocoder [3]. No tiene G2P, ni aligner, ni predictor de duración. Tener este
mapa claro es el 50% del entendimiento.

**Sesión 0 (1h):** dibuja este diagrama a mano para F5 leyendo `synth.py:110`
(`F5Synth`) y `paper-generacion-voz.md`. Marca qué hace tu código vs. qué hace la
librería `f5_tts`.

---

## Fase 1 — Representaciones de audio (la base que todo comparte)

Objetivo: entender qué es un **mel-spectrogram** y por qué casi todos los TTS
generan eso en vez de la onda directa. No implementes nada desde cero; **visualiza
y escucha**.

- **S1 (2h):** carga un `wavs/abby_0001.wav`, calcula su STFT y su mel con
  `librosa`/`torchaudio`, píntalos. Cambia `n_fft`, `hop_length`, `n_mels` y mira
  cómo cambia la imagen. Pregunta guía: ¿qué información tira el mel respecto al
  STFT completo? (la fase).
- **S2 (2h):** resíntesis. Reconstruye audio del mel con **Griffin-Lim** (clásico,
  sin red) y compáralo con pasar el **mismo mel por Vocos** (el vocoder de F5).
  Escucha la diferencia → entiendes *por qué hace falta un vocoder neuronal* y qué
  aporta sobre el método clásico.
- **Lectura:** sección de "mel-spectrogram" de cualquier intro a TTS + el README de
  [Vocos](https://github.com/gemelo-ai/vocos).

Entregable mental: "el mel es una imagen lossy del audio; el vocoder neuronal
inventa la fase perdida mejor que Griffin-Lim".

---

## Fase 2 — Anatomía de F5: flow matching y clonación

El corazón. Aquí está tu modelo y lo que más vas a tocar.

- **S3 (2h) — Qué es flow matching, intuición:** F5 aprende a transformar ruido
  gaussiano en un mel válido siguiendo un "campo de velocidad". `NFE` = nº de pasos
  de integración de esa trayectoria (más pasos = más fino, más lento). Esto explica
  **por qué tu `bench_nfe.py` ve calidad↑ con NFE↑ y RTF↑**. Relee tu propio
  `work/bench_nfe.py` con esta lente y reescríbelo con comentarios de qué significa
  cada parámetro.
- **S4 (1-2h) — Ablation de muestreo:** barre `cfg_strength` (1.0–4.0) y
  `sway_sampling_coef` con la misma semilla y escucha. CFG = cuánto "obedece" a la
  referencia/condición. Documenta a oído el sweet spot (como ya hiciste con el
  seseo). Es DSP-experimental puro, ideal para ratos sueltos.
- **S5 (2h) — El text encoder char-based:** lee en `f5_tts` cómo el texto entra
  como caracteres, se rellena a la longitud del audio y pasa por ConvNeXt. Aquí
  "tocas" con el dedo la raíz de la limitación de pronunciación (enlaza con
  `idea-g2p-fonemas.md`).
- **S6 (2h) — Clonación = conditioning:** entiende cómo `ref_file`+`ref_text` fijan
  el timbre. Experimento: misma frase con 3 refs distintas (longitud/calidad) y
  mide cuánto cambia. Conecta con `HABLAR_XTTS_*` (XTTS usa *latents* precalculados,
  enfoque distinto: `synth.py:67`).
- **Lectura:** [F5-TTS paper](https://arxiv.org/html/2410.06885v1) (léelo en 2-3
  pasadas, no de una) y, para contraste, E2-TTS y Voicebox (los predecesores de la
  idea).

---

## Fase 3 — El vocoder (mel → onda)

- **S7 (2h):** estudia Vocos vs **HiFi-GAN** vs **BigVGAN**. Son redes que
  convierten mel en waveform. F5 trae Vocos; BigVGAN da más calidad a más coste.
  Experimento si te animas: regenera un mel de F5 con BigVGAN y compara. Entiendes
  el trade-off calidad/latencia del último eslabón.
- **Lectura:** paper de HiFi-GAN (el más didáctico de los vocoders GAN) +
  repo BigVGAN.

---

## Fase 4 — Limitaciones y el "porqué" (tu idea de fonemas vive aquí)

Ahora ya tienes el aparato conceptual para entender **por qué** falla lo que falla:

- **char-based → pronunciación de extranjerismos:** ver `idea-g2p-fonemas.md`.
  Experimento barato: respelling manual de 10 tecnicismos y mide la mejora a oído.
- **estocasticidad y seseo:** ya lo cazaste con `ladder`. Formaliza: ¿hay relación
  entre nº de updates de fine-tune y error fonético? Tu `work/ladder_big.py` es
  literalmente un experimento de investigación, dale forma de mini-informe.
- **monolingüe efectivo:** por qué F5-Spanish no "sabe" inglés (no estaba en su
  distribución de datos) y qué motores sí (XTTS multi por `language`).

Entregable: ampliar `idea-g2p-fonemas.md` con tus mediciones reales.

---

## Fase 5 — Reutilización y adaptación (sin reentrenar lo grande)

El destino práctico, alineado con "reutilizar lo que se pueda":

- **Fine-tune dirigido** (ya lo dominas): ahora con criterio sobre *qué* mueves
  (LR, updates) y *por qué*. Prueba **LoRA** sobre F5 si el repo lo soporta: adaptar
  con pocos parámetros, baratísimo, muy en tu línea.
- **Reutilizar embeddings:** el ECAPA-TDNN de la cosecha (`cosecha_abby.py`) ya es
  una red de audio (verificación de locutor). Entiéndelo como "encoder de timbre" y
  míralo como pieza reutilizable (selección de datos, evaluación de similitud de
  clones).
- **Conmutación de motor por tarea:** XTTS para bilingüe, F5 para máxima fidelidad
  es, Piper para coste 0. Saber *cuándo* cada uno es conocimiento de arquitectura.
- **Evaluación objetiva:** introduce métricas además del oído — **WER de un Whisper
  sobre el audio generado** (inteligibilidad) y **similitud de coseno ECAPA** (clon).
  Ya tienes las dos redes instaladas. Esto convierte tus ablations en ciencia.

---

## Hilos de lectura (en orden de utilidad para ti)

1. F5-TTS paper — tu modelo. https://arxiv.org/html/2410.06885v1
2. Vocos (vocoder de F5). https://github.com/gemelo-ai/vocos
3. HiFi-GAN paper (vocoder GAN didáctico).
4. Flow matching for generative modeling (Lipman et al.) — la teoría detrás de F5,
   denso; déjalo para cuando S3-S4 te hayan dado intuición.
5. CharsiuG2P + phonemizer — para la fase 4. https://github.com/lingjzhu/charsiug2p
6. Para contexto del campo: XTTS/Tortoise (autorregresivo + difusión), StyleTTS2
   (otra familia), EnCodec/Mimi (tokens de audio, si luego te tira la representación).

---

## Cómo medir que avanzas

No es un curso con notas; el progreso se ve en que tus **experimentos en `work/`**
pasan de "escucho y decido" a "mido WER + similitud + RTF y decido con datos".
Cada sesión deja un wav, un número o un párrafo en estos docs. Un rato suelto =
una sesión = un entregable pequeño. Sin deuda, sin bloque grande pendiente.

## Lo que deliberadamente NO hacemos (y por qué)

- Entrenar un vocoder o un acústico **desde cero**: semanas de GPU, poco
  aprendizaje marginal sobre entenderlo y fine-tunear.
- Implementar flow matching de cero: basta la intuición + leer el de `f5_tts`.
- Reentrenar F5 con vocab fonémico (opción B de `idea-g2p-fonemas.md`): caro,
  reservado a si el bilingüe se vuelve el caso de uso central.
