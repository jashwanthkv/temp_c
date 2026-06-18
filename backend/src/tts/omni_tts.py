import os
import torch
import numpy as np
from omnivoice import OmniVoice

from src.core.interfaces import ITTS

SAMPLE_RATE = 24000  # Default assumption for modern TTS, adjust if OmniVoice uses different SR

class OmniTTS(ITTS):
    """
    Multilingual TTS using k2-fsa/OmniVoice.
    """

    def __init__(self) -> None:
        model_name = os.getenv("TTS_MODEL_NAME", "k2-fsa/OmniVoice",)
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        device_name = "GPU" if "cuda" in self.device else "CPU"
        print(f"[TTS] Loading {model_name} on {device_name}...")

        try:
            self.model = OmniVoice.from_pretrained(
                model_name,
                device_map=self.device,
                dtype=torch.float16 if "cuda" in self.device else torch.float32
            )
            # Assuming OmniVoice has an attribute or property for its native sample rate
            self.sample_rate = getattr(self.model, "sample_rate", getattr(self.model, "sr", SAMPLE_RATE))

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load TTS model '{model_name}'. "
                "Ensure you have downloaded it first using scripts/download_omnivoice.py."
            ) from exc

        print(f"[TTS] {model_name} loaded on {device_name}.")

    def synthesize(self, text: str, voice_description: str = "", language: str = "") -> tuple[np.ndarray, int]:
        """
        Synthesize text to audio.
        
        Args:
            text: The text to synthesize.
            voice_description: Voice style prompt (e.g., "female, young adult, moderate pitch").
            language: Optional ISO 639-1 language hint for correct phoneme selection.
        """
        if not text or not text.strip():
            return np.array([], dtype=np.float32), self.sample_rate

        # Generate audio using OmniVoice
        try:
            # Generate speech directly from text (without reference audio for zero-shot)
            kwargs = {"text": text}
            if voice_description:
                kwargs["instruct"] = voice_description
            if language:
                kwargs["language"] = language
                
            audio_output_list = self.model.generate(**kwargs)
            
            # audio_output_list is a list of np.ndarray
            audio_np = audio_output_list[0] if audio_output_list else np.array([])
            
        except Exception as e:
            import traceback
            print(f"[TTS] Error during synthesis: {e}")
            traceback.print_exc()
            audio_np = np.array([], dtype=np.float32)

        audio_np = audio_np.astype(np.float32)

        # Normalize to [-1, 1] range
        if audio_np.size > 0:
            max_val = np.max(np.abs(audio_np))
            if max_val > 0 and max_val > 1.0:
                audio_np = audio_np / max_val

        return audio_np, self.sample_rate
