import os
import warnings

import numpy as np
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

from src.core.interfaces import ITTS

# Suppress noisy library logs
warnings.filterwarnings('ignore', category=UserWarning, module='transformers')
warnings.filterwarnings('ignore', category=FutureWarning, module='transformers')

SAMPLE_RATE = 44100
DEFAULT_VOICE_DESCRIPTION = (
    "A clear, neutral voice speaking at a fast pace."
    "The recording is clear with no background noise."
)


class IndicParlerTTS(ITTS):
    """
    Multilingual TTS using ai4bharat/indic-parler-tts.
    Supports all 22 scheduled Indian languages + English.
    Voice style is controlled via a description prompt (no separate model files per voice).
    HF_HOME env var ensures model downloads to H: drive.
    """

    def __init__(self) -> None:
        model_name = os.getenv("TTS_MODEL_NAME", "ai4bharat/indic-parler-tts")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        device_name = "GPU" if self.device == "cuda" else "CPU"
        print(f"[TTS] Loading {model_name} on {device_name}...")

        try:
            # HF_HOME env var (set in .env) redirects downloads to H: drive
            self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                model_name
            ).to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.desc_tokenizer = AutoTokenizer.from_pretrained(
                self.model.config.text_encoder._name_or_path
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load TTS model '{model_name}'. "
                "Ensure HF_HOME is set to a drive with enough space (~1.5GB) "
                "and you have internet access for the first download."
            ) from exc

        self.sample_rate = SAMPLE_RATE
        print(f"[TTS] {model_name} loaded on {device_name}.")

    def synthesize(self, text: str, voice_description: str = "") -> tuple[np.ndarray, int]:
        """
        Synthesize text to audio using a voice description prompt.

        Args:
            text: The text to speak (can be in any supported Indic language script)
            voice_description: English description of desired voice style.
                              e.g. "Priya speaks in a  calm tone."

        Returns:
            Tuple of (audio_float32_array, sample_rate)
        """
        if not voice_description:
            voice_description = DEFAULT_VOICE_DESCRIPTION

        if not text or not text.strip():
            return np.array([], dtype=np.float32), self.sample_rate

        # Tokenize the voice description (controls voice style)
        input_ids = self.desc_tokenizer(
            voice_description, return_tensors="pt"
        ).input_ids.to(self.device)

        # Tokenize the actual text to speak
        prompt_ids = self.tokenizer(
            text, return_tensors="pt"
        ).input_ids.to(self.device)

        # Generate audio
        with torch.no_grad():
            gen = self.model.generate(
                input_ids=input_ids,
                prompt_input_ids=prompt_ids,
            )

        audio_np = gen.cpu().numpy().squeeze().astype(np.float32)

        # Normalize to [-1, 1] range for consistency with the audio pipeline
        max_val = np.max(np.abs(audio_np))
        if max_val > 0:
            if max_val > 1.0:
                audio_np = audio_np / max_val

        return audio_np, self.sample_rate

    def synthesize_streaming(self, text: str, voice_description: str = ""):
        """
        indic-parler-tts doesn't support true streaming,
        so yield the full audio as a single chunk.
        The pipeline's SentenceChunker handles perceived-streaming
        by splitting LLM output into short sentences before calling TTS.
        """
        audio, sr = self.synthesize(text, voice_description)
        if audio.size > 0:
            yield audio, sr
