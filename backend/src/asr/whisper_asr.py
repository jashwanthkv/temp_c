import os
import warnings

import numpy as np
import torch
from faster_whisper import WhisperModel

from src.core.interfaces import ASRResult, IASR


class WhisperASR(IASR):
    """
    ASR using faster-whisper Medium.
    Auto-detects language per utterance — supports mid-session language switching.
    """

    def __init__(self) -> None:
        model_size = os.getenv("WHISPER_MODEL_SIZE", "medium")
        download_dir = os.getenv("WHISPER_DOWNLOAD_DIR", None)

        # Ensure download directory exists on H: drive
        if download_dir:
            os.makedirs(download_dir, exist_ok=True)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        device_name = "GPU" if device == "cuda" else "CPU"
        print(f"[ASR] Loading faster-whisper-{model_size} on {device_name}...")

        try:
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                download_root=download_dir
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Whisper model '{model_size}'. "
                f"Download dir: '{download_dir}'. "
                "Ensure you have internet access for the first download, "
                "and that the download directory has enough space (~750MB for medium)."
            ) from exc

        self._device = device
        print(f"[ASR] Whisper {model_size} loaded on {device_name}.")

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """
        Transcribe audio and auto-detect language.
        audio_data: numpy float32 waveform (mono, 16kHz expected)
        Returns ASRResult with text, language_code, and confidence.
        """
        if len(audio_data) == 0:
            return ASRResult(text="", language_code="en", confidence=0.0)

        # Whisper expects float32
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)

        # Ensure mono
        if len(audio_data.shape) > 1:
            audio_data = audio_data[:, 0]

        # Use faster-whisper to transcribe and auto-detect language
        segments, info = self.model.transcribe(audio_data, beam_size=5)
        
        text = "".join(segment.text for segment in segments).strip()

        return ASRResult(
            text=text,
            language_code=info.language,
            confidence=info.language_probability,
        )
