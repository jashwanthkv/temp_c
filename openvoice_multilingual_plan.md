# OpenVoice AI — Multilingual Upgrade Plan
### 22 Indian Regional Languages Support

---

## Overview

This document outlines every change needed to upgrade OpenVoice AI from English-only to full support for all 22 scheduled Indian languages as defined in the 8th Schedule of the Indian Constitution.

**Languages in scope:** Hindi, Bengali, Telugu, Marathi, Tamil, Urdu, Gujarati, Kannada, Odia, Punjabi, Malayalam, Assamese, Maithili, Santali, Kashmiri, Nepali, Sindhi, Konkani, Dogri, Manipuri (Meitei), Bodo, Sanskrit

**Final model decisions (validated):**
| Component | Model | Reason |
|---|---|---|
| ASR | `openai/whisper-medium` | Auto-detects language per utterance — zero extra latency, supports mid-session language switching |
| TTS | `ai4bharat/indic-parler-tts` | Tested and working; prompt-based voice descriptions per agent |
| Language Guard | Removed (Whisper handles detection) | No separate LID model needed |

---

## Affected Components

| Component | Change Required | Complexity |
|---|---|---|
| ASR | Replace Qwen3-ASR with Whisper Medium | Medium |
| TTS | Replace Piper (English-only) with indic-parler-tts | High |
| Language Guard | Remove English-only filter — Whisper provides lang code directly | Low |
| LLM | Inject detected language into agent prompts per turn | Medium |
| Frontend | Font rendering + TranscriptPanel RTL support | Medium |
| Agent Config | Voice description map per agent | Low |
| VAD | No change — language-agnostic | None |
| WebRTC Pipeline | Wire `language_code` from ASR through to TTS | Low |

---

## 1. ASR — Automatic Speech Recognition

### Current
- Model: `Qwen3-ASR-0.6B`
- Location: `backend/src/asr/whisper.py`
- Problem: Required explicit `lang` argument — no auto-detection, breaks mid-session language switching

### Why Whisper Medium
- Single forward pass returns **both transcript and detected language**
- No separate language ID model needed — zero added latency
- If user switches from Hindi to Tamil mid-session, next utterance auto-detects and pipeline adapts immediately
- `medium` is the sweet spot: ~750MB, fast on GPU, strong Indic accuracy

### Target
- **Model: `openai/whisper-medium`**
- File: keep `backend/src/asr/whisper.py` (already named correctly)

### Implementation

```python
# backend/src/asr/whisper.py — full replacement

import whisper
from dataclasses import dataclass

@dataclass
class ASRResult:
    text: str
    language_code: str   # ISO 639-1, e.g. "hi", "ta", "bn" — auto-detected per utterance
    confidence: float

class WhisperASR(IASR):
    def __init__(self):
        self.model = whisper.load_model("medium")  # loads to GPU automatically if CUDA available

    def transcribe(self, audio_path: str) -> ASRResult:
        result = self.model.transcribe(audio_path)
        return ASRResult(
            text=result["text"].strip(),
            language_code=result["language"],      # Whisper returns this for free
            confidence=max(result.get("segments", [{}])[0].get("avg_logprob", -1.0) + 1, 0.0)
        )
```

### Update `core/interfaces.py`

```python
# IASR return type — add language_code
class IASR(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str) -> ASRResult:
        ...
```

### Update `.env`

```env
# Remove these (no longer needed)
# ASR_MODEL_PATH=...
# ASR_BACKEND=...
# ASR_STREAMING_CHUNK_SIZE_SEC=...
# ASR_ENFORCE_ENGLISH=...
# ASR_ENGLISH_CONFIDENCE_THRESHOLD=...

# Add
WHISPER_MODEL_SIZE=medium   # options: tiny, base, small, medium, large-v3
```

---

## 2. TTS — Text-to-Speech

### Current
- Model: Piper TTS (ONNX) — English voices only
- Location: `backend/src/tts/piper.py`

### Target
- **Model: `ai4bharat/indic-parler-tts`** ✅ tested and validated
- Prompt-based voice descriptions — each agent gets a named persona
- Input: `(text, description_prompt)` → Output: waveform at 44100 Hz

### Implementation

**`backend/src/tts/piper.py` → replace entirely with `backend/src/tts/indic_tts.py`**

```python
# backend/src/tts/indic_tts.py

import torch
import soundfile as sf
import io
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
from src.core.interfaces import ITTS

SAMPLE_RATE = 44100

class IndicParlerTTS(ITTS):
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            "ai4bharat/indic-parler-tts"
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
        self.desc_tokenizer = AutoTokenizer.from_pretrained(
            self.model.config.text_encoder._name_or_path
        )

    def synthesize(self, text: str, description: str) -> bytes:
        input_ids = self.desc_tokenizer(description, return_tensors="pt").input_ids.to(self.device)
        prompt_ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        gen = self.model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids)
        audio_np = gen.cpu().numpy().squeeze()
        buf = io.BytesIO()
        sf.write(buf, audio_np, SAMPLE_RATE, format="WAV")
        return buf.getvalue()
```

### Agent Voice Description Map

Each agent has a voice persona. The description is passed as the TTS prompt. Descriptions are in English — the model handles Indic text in the `prompt` (actual speech) field regardless.

**`backend/src/api/web_pipeline.py`** — add:

```python
AGENT_VOICE_DESCRIPTIONS = {
    "CustomerCare": (
        "Priya speaks in a warm, calm, and professional tone. "
        "The recording is clear with no background noise."
    ),
    "Shopper": (
        "Arjun speaks in an energetic, friendly, and helpful tone. "
        "The recording is clear with no background noise."
    ),
    "OrderOps": (
        "Meera speaks in a clear, efficient, and reassuring tone. "
        "The recording is clear with no background noise."
    ),
}

# Usage in pipeline
def get_tts_description(agent_name: str) -> str:
    return AGENT_VOICE_DESCRIPTIONS.get(agent_name, "A clear, neutral voice.")
```

### Streaming consideration

`indic-parler-tts` generates the full audio before returning (non-streaming). For low latency:
- Use `SentenceChunker` (already in `backend/src/utils/chunker.py`) to split LLM output into short sentences
- Call TTS per sentence chunk — first audio chunk plays while remaining sentences are still being generated
- This gives perceived streaming without model-level streaming support

```python
# web_pipeline.py — sentence-level TTS streaming (existing chunker, new TTS)
async for sentence in chunker.stream(llm_response):
    audio_bytes = tts.synthesize(sentence, description=get_tts_description(agent))
    await websocket.send_bytes(audio_bytes)
```

---

## 3. Language Guard — Simplified

### Current
- Location: `backend/src/utils/language_guard.py`
- Purpose: Drop non-English input using `langid`

### New Purpose
No detection needed — Whisper returns `language_code` directly. The guard becomes a thin **validator + mapper** only.

```python
# backend/src/utils/language_guard.py — simplified rewrite

SUPPORTED_LANGUAGES = {
    "hi", "bn", "te", "mr", "ta", "ur", "gu", "kn",
    "or", "pa", "ml", "as", "ne", "sa",
    # Whisper may return broader codes for some low-resource languages
    "en",  # keep English support
}

# Whisper code → display name map
LANGUAGE_NAMES = {
    "hi": "Hindi",       "bn": "Bengali",    "te": "Telugu",
    "mr": "Marathi",     "ta": "Tamil",      "ur": "Urdu",
    "gu": "Gujarati",    "kn": "Kannada",    "or": "Odia",
    "pa": "Punjabi",     "ml": "Malayalam",  "as": "Assamese",
    "ne": "Nepali",      "sa": "Sanskrit",   "en": "English",
}

# RTL languages
RTL_LANGUAGES = {"ur", "ks", "sd"}

class LanguageValidator:
    def is_supported(self, lang_code: str) -> bool:
        return lang_code in SUPPORTED_LANGUAGES

    def get_name(self, lang_code: str) -> str:
        return LANGUAGE_NAMES.get(lang_code, lang_code)

    def is_rtl(self, lang_code: str) -> bool:
        return lang_code in RTL_LANGUAGES
```

> **Note:** `langid` dependency can be removed from `pyproject.toml`.

---

## 4. LLM — Agent Language Awareness

### Current
- All agent system prompts are English-only
- Location: `backend/src/agents/specialized/`

### Changes

**`backend/src/llm/client.py`** — add language instruction builder:

```python
def build_language_instruction(lang_code: str, lang_name: str) -> str:
    return (
        f"IMPORTANT: The user is speaking {lang_name}. "
        f"You MUST respond entirely in {lang_name} script. "
        f"Do not mix in English unless the user explicitly asks. "
        f"If you don't know a term in {lang_name}, use the closest equivalent naturally."
    )
```

**Each agent** (`customer_care.py`, `shopper.py`, `order_ops.py`) — inject language instruction **dynamically per turn**, not at agent init time:

```python
# Inside each agent's node function
def customer_care_node(state: VoiceState):
    lang_instruction = build_language_instruction(
        state["language_code"],
        state["language_name"]
    )
    messages = [
        SystemMessage(content=CUSTOMER_CARE_SYSTEM_PROMPT + "\n\n" + lang_instruction),
        *state["messages"]
    ]
    response = llm.invoke(messages)
    return {"messages": [response]}
```

**`VoiceState` — `backend/src/agents/state.py`:**

```python
class VoiceState(TypedDict):
    messages: list
    current_agent: str
    language_code: str       # NEW — e.g. "hi", "ta" — updated every turn from Whisper
    language_name: str       # NEW — e.g. "Hindi", "Tamil" — for LLM prompt readability
```

---

## 5. Pipeline — Language Context Flow

### `backend/src/api/web_pipeline.py`

**Updated flow:**
```
audio → VAD → Whisper Medium (text + lang_code) → update VoiceState → LLM (lang injected) → TTS (per-sentence chunks) → audio
```

Key change: `language_code` updates on **every utterance** — mid-session language switches are handled automatically because Whisper re-detects each time.

```python
# web_pipeline.py — core loop change
asr_result = asr.transcribe(audio_chunk)          # returns text + language_code

# Update state with new language (handles mid-session switches)
state["language_code"] = asr_result.language_code
state["language_name"] = language_validator.get_name(asr_result.language_code)

# LLM call — language instruction injected inside agent node
llm_response = voice_session.invoke(state)

# TTS — per sentence for low latency
description = get_tts_description(state["current_agent"])
async for sentence in chunker.stream(llm_response):
    audio = tts.synthesize(sentence, description)
    await send_audio(audio)
```

**WebSocket message — add language field:**
```json
{
  "type": "transcript",
  "role": "user",
  "text": "இதன் அர்த்தம் என்ன?",
  "agent": "CustomerCare",
  "language": "ta",
  "language_name": "Tamil",
  "partial": false
}
```

---

## 6. Frontend — Language Support

### 6a. Font Rendering

**`frontend/index.html`** — add Noto Sans for all Indic scripts:

```html
<link href="https://fonts.googleapis.com/css2?
  family=Noto+Sans+Devanagari&
  family=Noto+Sans+Tamil&
  family=Noto+Sans+Bengali&
  family=Noto+Sans+Telugu&
  family=Noto+Sans+Kannada&
  family=Noto+Sans+Malayalam&
  family=Noto+Sans+Gujarati&
  family=Noto+Sans+Gurmukhi&
  family=Noto+Sans+Odia&
  display=swap" rel="stylesheet">
```

**`frontend/src/index.css`** — script-aware font stack:

```css
[lang="hi"], [lang="mr"], [lang="ne"], [lang="sa"], [lang="mai"], [lang="kok"], [lang="doi"] {
  font-family: 'Noto Sans Devanagari', sans-serif;
}
[lang="ta"]        { font-family: 'Noto Sans Tamil', sans-serif; }
[lang="bn"], [lang="as"] { font-family: 'Noto Sans Bengali', sans-serif; }
[lang="te"]        { font-family: 'Noto Sans Telugu', sans-serif; }
[lang="kn"]        { font-family: 'Noto Sans Kannada', sans-serif; }
[lang="ml"]        { font-family: 'Noto Sans Malayalam', sans-serif; }
[lang="gu"]        { font-family: 'Noto Sans Gujarati', sans-serif; }
[lang="pa"]        { font-family: 'Noto Sans Gurmukhi', sans-serif; }
[lang="or"]        { font-family: 'Noto Sans Odia', sans-serif; }
```

### 6b. TranscriptPanel — RTL + lang attribute

**`frontend/src/components/TranscriptPanel.jsx`:**

```jsx
<div
  className="transcript-bubble"
  lang={message.language}
  dir={["ur", "ks", "sd"].includes(message.language) ? "rtl" : "ltr"}
>
  {message.text}
  <span className="lang-badge">{message.language_name}</span>
</div>
```

Add a small language badge (e.g. "Tamil", "Hindi") on each bubble — useful during testing and for users to confirm detection.

### 6c. Agent Config Update

**`frontend/src/config/agents.js`:**

```js
export const AGENTS = {
  CustomerCare: {
    name: "Customer Care",
    color: "#4B8DFF",
    voice: "Priya",           // matches TTS description persona name
    supportedLanguages: "all",
  },
  Shopper: {
    name: "Shopper",
    color: "#00C9A7",
    voice: "Arjun",
    supportedLanguages: "all",
  },
  OrderOps: {
    name: "Order Ops",
    color: "#FF6FAE",
    voice: "Meera",
    supportedLanguages: "all",
  },
}
```

---

## 7. Dependencies

### Remove
```toml
# pyproject.toml — remove
"langid"          # no longer needed, Whisper handles detection
# Piper TTS related packages
```

### Add
```toml
# pyproject.toml
"openai-whisper>=20231117"
"parler-tts"
"soundfile"
"transformers>=4.40.0"
```

Install:
```bash
uv sync
```

### Model Downloads (first run auto)

| Model | Size | Purpose |
|---|---|---|
| `openai/whisper-medium` | ~750 MB | ASR + language detection |
| `ai4bharat/indic-parler-tts` | ~1.5 GB | TTS all 22 languages |

**Total new model storage:** ~2.3 GB (vs ~1.5 GB previously)

`IndicLID` (~300 MB) is no longer needed — removed from downloads.

---

## 8. Testing Checklist

- [ ] ASR: Speak Hindi, Tamil, Bengali — confirm `language_code` returned correctly from Whisper each utterance
- [ ] Language switch: Start in Hindi, switch to Tamil mid-session — verify next response is in Tamil
- [ ] TTS: Test `indic-parler-tts` for each major language — confirm clear audio, correct script synthesis
- [ ] LLM: Verify agent responses are in the correct language matching ASR detection
- [ ] RTL: Check Urdu transcript bubbles render right-to-left in TranscriptPanel
- [ ] Fonts: Verify all scripts render without tofu (□□□) — especially Tamil, Malayalam, Bengali
- [ ] Agent handoff: Transfer mid-conversation — confirm `language_code` preserved in `VoiceState` after handoff
- [ ] Sentence chunking: Verify TTS chunking works with Indic text (sentence boundaries differ by language)
- [ ] Latency: Profile TTFT and TTFA — `indic-parler-tts` is slower than Piper; sentence chunking should compensate
- [ ] Low-resource languages: Test Santali, Bodo, Dogri — these may have lower Whisper accuracy; document known gaps

---

## 9. Implementation Order

```
Phase 1 — ASR (1–2 days)
  1. Replace Qwen3 with whisper-medium in backend/src/asr/whisper.py
  2. Update ASRResult dataclass to include language_code
  3. Update IASR interface in core/interfaces.py
  4. Update .env — remove old ASR vars, add WHISPER_MODEL_SIZE

Phase 2 — Language Flow (1 day)
  5. Add language_code + language_name to VoiceState
  6. Simplify language_guard.py to LanguageValidator (no detection)
  7. Wire language_code through web_pipeline.py

Phase 3 — LLM Language Injection (1 day)
  8. Add build_language_instruction() to llm/client.py
  9. Update all 3 agent nodes to inject language instruction per turn

Phase 4 — TTS (2–3 days)
  10. Write indic_tts.py using validated ParlerTTS code
  11. Map agent voice descriptions in web_pipeline.py
  12. Integrate sentence chunking with new TTS
  13. Test audio quality per language

Phase 5 — Frontend (1–2 days)
  14. Add Noto Sans fonts to index.html
  15. Add script-aware CSS to index.css
  16. Update TranscriptPanel with lang + dir + language badge
  17. Update agents.js with voice persona names

Phase 6 — Polish (1 day)
  18. Remove langid dependency
  19. Update README with new setup instructions and model downloads
  20. Run full test checklist across all 22 languages
```

---

## Summary of Files Changed

| File | Change |
|---|---|
| `backend/src/asr/whisper.py` | Replace Qwen3 with Whisper Medium; add `language_code` to result |
| `backend/src/tts/piper.py` → `indic_tts.py` | Replace entirely with `IndicParlerTTS` |
| `backend/src/utils/language_guard.py` | Rewrite as thin `LanguageValidator` (no detection logic) |
| `backend/src/agents/state.py` | Add `language_code`, `language_name` fields |
| `backend/src/llm/client.py` | Add `build_language_instruction()` |
| `backend/src/agents/specialized/*.py` | Inject language instruction per turn in each agent node |
| `backend/src/api/web_pipeline.py` | Wire language through pipeline; add agent voice description map |
| `backend/src/core/interfaces.py` | Update `IASR` return type |
| `backend/.env` | Remove old ASR vars; add `WHISPER_MODEL_SIZE` |
| `pyproject.toml` | Remove `langid`; add `openai-whisper`, `parler-tts`, `soundfile` |
| `frontend/index.html` | Add Noto Sans Google Fonts |
| `frontend/src/index.css` | Script-aware font rules + RTL |
| `frontend/src/components/TranscriptPanel.jsx` | `lang`, `dir`, language badge |
| `frontend/src/config/agents.js` | Add `voice` persona name per agent |
