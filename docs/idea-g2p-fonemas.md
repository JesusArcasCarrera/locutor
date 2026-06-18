# Idea: G2P / fonemas para que F5 pronuncie bien lo extranjero

*Nota de diseño. Responde a: "¿hay alguna red que convierta las palabras
(extranjeras) a fonemas para que F5 lea sin tanto choque con los acentos?"*

## TL;DR

Sí, esas redes existen (CharsiuG2P, phonemizer/espeak-ng, gruut, g2p_en…). **Pero
no se pueden enchufar directamente a F5**: F5-Spanish es **char-based**, su
`vocab.txt` son 2545 **caracteres**, no símbolos IPA. Si le metes IPA crudo, el
modelo nunca lo vio en entrenamiento → ruido. Hay dos caminos válidos, uno barato
y otro caro.

## El problema

F5-TTS no usa G2P: el texto entra como **caracteres** y el modelo aprende
grafema→sonido implícitamente del dataset (ver
[paper-generacion-voz.md](paper-generacion-voz.md) §2). Como el dataset es español,
una palabra inglesa como `deadline` se lee con las reglas del español →
"de-ad-li-ne", choque de acento. Lo mismo con siglas y tecnicismos.

## Las redes G2P que preguntas (verificado, jun 2026)

| Herramienta | Tipo | Idiomas | Salida |
|---|---|---|---|
| **CharsiuG2P** | red neuronal (ByT5, byte-level) | ~100 | IPA |
| **phonemizer** (wrapper de espeak-ng) | reglas + diccionario | ~100 | IPA |
| **gruut** | reglas + léxico | varios (es, en…) | IPA |
| **g2p_en** | reglas + CMUdict + LSTM | inglés | ARPAbet |
| **epitran** | reglas | muchos | IPA |

CharsiuG2P es exactamente "una red que convierte palabras a fonemas": un
transformer **ByT5** entrenado en 100 idiomas (Interspeech 2022). Le das `deadline`
con etiqueta `eng-us` y te devuelve `/ˈdɛdˌlaɪn/`.

## Por qué IPA no entra directo en F5

El text encoder de F5 (ConvNeXt sobre embeddings de carácter) solo conoce los
tokens de su `vocab.txt`. Los símbolos IPA (`ˈ ɛ ˌ aɪ`…) no están ahí. Meterlos
sería texto fuera de distribución. Para que F5 "hable IPA" habría que **reentrenar
con un vocab fonémico** (caro, ver opción B). Esto contrasta con **Piper**, que sí
es fonémico (usa espeak-ng → IPA internamente) y por eso maneja idiomas con
diccionario, no aprendiendo grafías.

## Opción A — Respelling al español (barato, recomendado)

No cambiar F5. **Reescribir la palabra extranjera en ortografía española** que el
modelo ya pronuncia bien, y dejar esa grafía en el texto:

```
deadline       → dedláin
machine learning → machín lérning
deploy         → diplói
queue          → quiu
```

Cómo generarlo automáticamente:

1. Detectar tokens "no españoles" (heurística: combinaciones imposibles en es como
   `-dl-`, `sh`, `-ng` final, o por diccionario/idioma).
2. G2P de la palabra a IPA con su idioma real (CharsiuG2P o phonemizer `en-us`).
3. **Mapear IPA → grafías españolas** (tabla pequeña: `aɪ`→"ái", `ɛ`→"e", `ʃ`→"sh"…).
4. Sustituir en el texto antes de `normalize_numbers`.

Ventaja: cero reentreno, encaja en el pipeline actual (un paso más en
`normaliza.py`/`clean_markdown`). Desventaja: el mapeo IPA→es es aproximado y hay
que afinar la tabla a oído. Es el clásico "respelling/transliteración fonética".

Atajo aún más simple para empezar: un **diccionario manual** de los ~200 términos
técnicos que más usas (`deploy`, `commit`, `buffer`, `string`…). Cubre el 90% del
dolor sin tocar ninguna red.

## Opción B — Reentrenar F5 con vocab fonémico (caro, robusto)

1. Phonemizar **todo** el dataset (es + clips en) a IPA con espeak-ng/CharsiuG2P.
2. Construir un `vocab.txt` de fonemas IPA.
3. Fine-tune (o reentreno) con ese tokenizer.

Da pronunciación multi-idioma sólida y consistente, pero es un reentreno completo
con riesgo de degradar el timbre clonado y requiere phonemizar limpio (los errores
de G2P se aprenden). Solo merece la pena si el uso bilingüe es intensivo.

## Alternativa C — Cambiar de motor para texto bilingüe

Para frases mixtas es/en, **XTTS-v2** mantiene tu timbre clonado y acepta
`language` por llamada (es nativo multi-idioma); **Kokoro** acepta `lang`. Se podría
enrutar por idioma: detectar el idioma de cada span y sintetizar cada uno con el
`lang` correcto, luego concatenar. Esto enlaza con la tarea pendiente de "dicción
español/inglés".

## Recomendación

Empezar por **A con diccionario manual** (1 tarde, 0 riesgo), y si el resultado
convence, automatizarlo con phonemizer/CharsiuG2P + tabla IPA→es. Reservar B para
cuando el bilingüe sea el caso de uso principal.

## Fuentes

- CharsiuG2P (ByT5, 100 idiomas): https://github.com/lingjzhu/charsiug2p ·
  paper https://arxiv.org/abs/2204.03067
- F5-TTS (char-based, sin G2P): https://arxiv.org/html/2410.06885v1 ·
  pronunciación de extranjerismos: https://github.com/SWivid/F5-TTS/issues/362
