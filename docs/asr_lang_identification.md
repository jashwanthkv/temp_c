# Language Identification vs. ASR in the Cipher Pipeline

## Overview

**Language Identification (LID) is explicitly handled as a separate preprocessing step** before the actual Automatic Speech Recognition (ASR) model is invoked.

The ASR model itself is **not** doing language identification natively. Instead, the architecture employs a specialized routing mechanism based on an independent LID model.

## Current Architecture (`conformer_asr.py`)

### Models Used

| Role | Model | Source |
|------|-------|--------|
| **LID** | `lang-id-voxlingua107-ecapa` | [speechbrain/lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) |
| **ASR (Indic)** | `indic-conformer-600m-multilingual` | [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) |
| **ASR (English/Fallback)** | `whisper-base` | [openai/whisper-base](https://huggingface.co/openai/whisper-base) |

### Pipeline Flow

```
Audio → [SpeechBrain LID] → language code → routing decision
                                                ├── Indic language detected → [indic-conformer ASR]
                                                └── English/other detected  → [Whisper ASR]
```

### 1. Separate LID Preprocessing (SpeechBrain ECAPA-TDNN)

The pipeline uses SpeechBrain's **VoxLingua107 ECAPA-TDNN** model, which is a speaker/language embedding model trained on 107 languages. It is loaded via:

```python
from speechbrain.inference.classifiers import EncoderClassifier
self.lid_model = EncoderClassifier.from_hparams(
    source="speechbrain/lang-id-voxlingua107-ecapa",
    savedir=lid_savedir,
    run_opts={"device": self.device},
)
```

When audio arrives at `transcribe()`:
- The audio is converted to a tensor and passed to `classify_batch()`.
- The model returns **log-likelihood scores** for all 107 languages, plus the top prediction as an ISO 639-1 code (e.g., `'hi: Hindi'`).
- These log-likelihoods are converted to linear probabilities via `.exp()`.

### 2. Intelligent Routing Based on LID

The pipeline evaluates the LID probabilities with an **Indic-language bias** (since the target user base speaks Indian languages):

1. **Top-1 is Indic with >30% confidence** → Use that language directly.
2. **Any Indic language has >15% probability** → Override the top-1 prediction and route to indic-conformer.
3. **Context fallback** — If confidence is low (<70%) and the session context is an Indic language, trust the context.
4. **Otherwise** → Treat as English/unknown.

### 3. ASR Execution

After the language is resolved:
- **Indic languages** (`hi`, `ta`, `te`, `bn`, `mr`, `kn`, `gu`, `pa`, `ml`, `as`, `or`, `ur`) → routed to `ai4bharat/indic-conformer-600m-multilingual` (CTC decoding).
- **English or unsupported** → routed to `openai/whisper-base`.

### 4. Session-Level Language Context (`web_pipeline.py`)

After each utterance, the detected language is passed up to the `WebVoicePipeline`, which uses a **majority voting** system (last 5 detected languages) to determine the session's overall language context. This context is passed back down to the LID step on the next turn to assist with short or ambiguous audio chunks (<1.0s).

## Dependency Installation

SpeechBrain is installed from the develop branch:
```bash
pip install git+https://github.com/speechbrain/speechbrain.git@develop
```

## Conclusion

**Language identification is working as an independent, explicit step.** The standalone SpeechBrain VoxLingua107 model handles language classification across 107 languages, and the pipeline uses its output to route audio to the appropriate ASR model rather than relying on native identification capabilities of downstream ASR models.
