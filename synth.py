"""Abstracción de motor TTS: Piper (CPU, ligero) o Kokoro (GPU).

Selección por entorno:
  HABLAR_ENGINE      piper | kokoro          (default: piper)
  HABLAR_PIPER_VOICE es_ES-sharvard-medium   (voz Piper, fichero en models/piper/)
  HABLAR_VOICE       ef_dora                  (voz Kokoro)
  HABLAR_SPEED       1.0
  HABLAR_LANG        es
  HABLAR_MODELDIR    <dir de modelos>  (default: ./models junto al script)
"""
from __future__ import annotations

import os

import numpy as np

MODEL_DIR = os.environ.get(
    "HABLAR_MODELDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
)
SPEED = float(os.environ.get("HABLAR_SPEED", "1.0"))
LANG = os.environ.get("HABLAR_LANG", "es")


class PiperSynth:
    name = "piper"

    def __init__(self) -> None:
        from piper import PiperVoice

        self.voice_name = os.environ.get("HABLAR_PIPER_VOICE", "es_ES-sharvard-medium")
        path = os.path.join(MODEL_DIR, "piper", f"{self.voice_name}.onnx")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Falta voz Piper: {path}")
        self.voice = PiperVoice.load(path)
        from piper.config import SynthesisConfig

        spk = os.environ.get("HABLAR_PIPER_SPEAKER")  # id o nombre (ej. 1 o "F")
        speaker_id = None
        if spk is not None and spk != "":
            smap = (self.voice.config.speaker_id_map or {})
            speaker_id = smap.get(spk, smap.get(spk.upper())) if not spk.isdigit() else int(spk)
        self._speaker_id = speaker_id
        # length_scale<1 acelera; 1/SPEED para que SPEED>1 sea más rápido
        self.cfg = SynthesisConfig(length_scale=1.0 / SPEED, speaker_id=speaker_id)

    def synth(self, text: str, speed: float | None = None):
        from piper.config import SynthesisConfig

        cfg = self.cfg
        if speed and speed > 0:
            cfg = SynthesisConfig(length_scale=1.0 / speed, speaker_id=self._speaker_id)
        chunks = list(self.voice.synthesize(text, cfg))
        if not chunks:
            return np.zeros(0, dtype=np.float32), 22050
        samples = np.concatenate([c.audio_float_array for c in chunks])
        return samples, chunks[0].sample_rate


class KokoroSynth:
    name = "kokoro"

    def __init__(self) -> None:
        from kokoro_onnx import Kokoro

        self.voice_name = os.environ.get("HABLAR_VOICE", "ef_dora")
        self.model = Kokoro(
            os.path.join(MODEL_DIR, "kokoro-v1.0.onnx"),
            os.path.join(MODEL_DIR, "voices-v1.0.bin"),
        )

    def synth(self, text: str, speed: float | None = None):
        return self.model.create(text, voice=self.voice_name, speed=speed or SPEED, lang=LANG)


class XttsSynth:
    """XTTS-v2 (coqui) con voz clonada. Latentes precalculados una vez."""

    name = "xtts"

    def __init__(self) -> None:
        import torch
        from TTS.api import TTS

        self.lang = os.environ.get("HABLAR_XTTS_LANG", LANG)
        refs = os.environ.get("HABLAR_XTTS_REF", "")
        ref_list = [r for r in refs.split(",") if r.strip()]
        if not ref_list or not all(os.path.exists(r) for r in ref_list):
            raise FileNotFoundError(f"HABLAR_XTTS_REF inválido o sin ficheros: {refs!r}")
        self.voice_name = os.environ.get("HABLAR_XTTS_NAME", "clon")

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        api = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dev)
        self.model = api.synthesizer.tts_model
        # clona el timbre una sola vez (promedia varios clips si los hay).
        # ventanas amplias = usa más segundos de referencia -> clon más fiel.
        self.gpt_cond, self.spk_emb = self.model.get_conditioning_latents(
            audio_path=ref_list,
            max_ref_length=int(os.environ.get("HABLAR_XTTS_MAXREF", "60")),
            gpt_cond_len=int(os.environ.get("HABLAR_XTTS_CONDLEN", "30")),
            gpt_cond_chunk_len=int(os.environ.get("HABLAR_XTTS_CHUNK", "6")),
        )

    def synth(self, text: str, speed: float | None = None):
        out = self.model.inference(
            text, self.lang, self.gpt_cond, self.spk_emb,
            temperature=float(os.environ.get("HABLAR_XTTS_TEMP", "0.65")),
            length_penalty=1.0,
            repetition_penalty=float(os.environ.get("HABLAR_XTTS_REP", "5.0")),
            top_k=50,
            top_p=0.85,
            speed=speed or SPEED,
            enable_text_splitting=True,  # XTTS reparte el texto -> mejor prosodia
        )
        return np.asarray(out["wav"], dtype=np.float32), 24000


class F5Synth:
    """F5-TTS (flow matching) con modelo español. Clonación de altísima fidelidad."""

    name = "f5"

    def __init__(self) -> None:
        from f5_tts.api import F5TTS

        ref = os.environ.get("HABLAR_F5_REF", "")
        reftext_path = os.environ.get("HABLAR_F5_REFTEXT", "")
        ckpt = os.environ.get("HABLAR_F5_CKPT", "")
        vocab = os.environ.get("HABLAR_F5_VOCAB", "")
        if not (ref and os.path.exists(ref) and ckpt and os.path.exists(ckpt)):
            raise FileNotFoundError("HABLAR_F5_REF / HABLAR_F5_CKPT inválidos")
        self.voice_name = os.environ.get("HABLAR_F5_NAME", "clon-f5")
        self.ref = ref
        self.ref_text = open(reftext_path, encoding="utf-8").read().strip() if reftext_path and os.path.exists(reftext_path) else ""
        # Mandos de prosodia (todos por env, ajustables con `voz set`):
        self.nfe = int(os.environ.get("HABLAR_F5_NFE", "32"))          # pasos: +suave/+lento
        self.speed = float(os.environ.get("HABLAR_F5_SPEED", "1.0"))   # <1 = más pausado
        self.cfg = float(os.environ.get("HABLAR_F5_CFG", "2.0"))       # +alto = más fiel al ref
        self.sway = float(os.environ.get("HABLAR_F5_SWAY", "-1.0"))    # muestreo (expresividad)
        self.xfade = float(os.environ.get("HABLAR_F5_CROSSFADE", "0.15"))
        # semilla fija = resultado consistente (F5 es aleatorio por defecto). -1 = aleatorio.
        _seed = int(os.environ.get("HABLAR_F5_SEED", "42"))
        self.seed = None if _seed < 0 else _seed
        self.model = F5TTS(model="F5TTS_Base", ckpt_file=ckpt, vocab_file=vocab)

    def synth(self, text: str, speed: float | None = None):
        wav, sr, _ = self.model.infer(
            ref_file=self.ref, ref_text=self.ref_text, gen_text=text,
            nfe_step=self.nfe, speed=speed or self.speed, cfg_strength=self.cfg,
            sway_sampling_coef=self.sway, cross_fade_duration=self.xfade,
            seed=self.seed, show_info=lambda *a, **k: None,
        )
        return np.asarray(wav, dtype=np.float32), sr


def make_synth():
    engine = os.environ.get("HABLAR_ENGINE", "piper").lower()
    if engine == "kokoro":
        return KokoroSynth()
    if engine == "xtts":
        return XttsSynth()
    if engine == "f5":
        return F5Synth()
    return PiperSynth()
