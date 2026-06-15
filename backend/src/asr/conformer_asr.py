import os
from dotenv import load_dotenv, find_dotenv

# Load .env variables (like HF_TOKEN for gated repos) before any HuggingFace imports
load_dotenv(find_dotenv())

# Force cache to H: drive to prevent filling up C:
os.environ["HF_HOME"] = r"H:\Cipher\models\huggingface"

import torch
import torchaudio
import numpy as np

# PyTorch JIT bug on Windows: The AI4Bharat Conformer preprocessor crashes when
# trying to compile a custom C++ CUDA kernel (nvrtc) for complex number math.
# We disable TorchScript fusion to force it to use standard eager execution.
torch._C._jit_set_profiling_mode(False)
torch._C._jit_set_profiling_executor(False)
torch._C._jit_override_can_fuse_on_gpu(False)
torch._C._jit_override_can_fuse_on_cpu(False)
torch._C._jit_set_nvfuser_enabled(False)
torch._C._jit_set_texpr_fuser_enabled(False)

from transformers import (
    Wav2Vec2ForSequenceClassification,
    AutoFeatureExtractor,
    AutoModel,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline
)

try:
    from speechbrain.inference.classifiers import EncoderClassifier
except ImportError:
    import subprocess
    print("[ASR] speechbrain not found. Installing stable release 1.1.0 using uv...")
    subprocess.check_call(["uv", "pip", "install", "speechbrain>=1.1.0"])
    from speechbrain.inference.classifiers import EncoderClassifier

from src.core.interfaces import ASRResult, IASR


class ConformerASR(IASR):
    """
    Streaming ASR pipeline combining LID (vakgyata-base) and ASR (indic-conformer-600m-multilingual).
    """

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        device_name = "GPU" if self.device == "cuda" else "CPU"
        
        print(f"[ASR] Loading SpeechBrain LID model (TalTechNLP/voxlingua107-epaca-tdnn) on {device_name}...")
        self.lid_model = EncoderClassifier.from_hparams(
            source="TalTechNLP/voxlingua107-epaca-tdnn",
            savedir="tmp",
            run_opts={"device": self.device},
        )

        print(f"[ASR] Loading ASR model (ai4bharat/indic-conformer-600m-multilingual) on {device_name}...")
        asr_model_id = "ai4bharat/indic-conformer-600m-multilingual"
        self.asr_model = AutoModel.from_pretrained(asr_model_id, trust_remote_code=True)
        self.asr_model = self.asr_model.to(self.device)
        self.asr_model.eval()

        print(f"[ASR] Loading fallback ASR (openai/whisper-base.en) on {device_name}...")
        whisper_id = "openai/whisper-base.en"
        torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            whisper_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True
        ).to(self.device)
        whisper_processor = AutoProcessor.from_pretrained(whisper_id)
        
        self.whisper_pipe = pipeline(
            "automatic-speech-recognition",
            model=whisper_model,
            tokenizer=whisper_processor.tokenizer,
            feature_extractor=whisper_processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=self.device,
        )
        
        print("[ASR] Pipeline ready.")

    def _map_language(self, lid_label: str) -> str:
        """
        Map the output of vakgyata-base to the language code expected by indic-conformer.
        indic-conformer supports: "hi", "mr", "ta", "te", "kn", "gu", "pa", "bn", "ml", "as", "or", "ur", "en"
        """
        # Lowercase and clean. SpeechBrain outputs format like 'ta: Tamil'
        clean_label = lid_label.split(":")[0].strip().lower()
        
        mapping = {
            "hindi": "hi", "hi-in": "hi", "hi": "hi",
            "marathi": "mr", "mr-in": "mr", "mr": "mr",
            "tamil": "ta", "ta-in": "ta", "ta": "ta",
            "telugu": "te", "te-in": "te", "te": "te",
            "kannada": "kn", "kn-in": "kn", "kn": "kn",
            "gujarati": "gu", "gu-in": "gu", "gu": "gu",
            "punjabi": "pa", "pa-in": "pa", "pa": "pa",
            "bengali": "bn", "bn-in": "bn", "bn": "bn",
            "malayalam": "ml", "ml-in": "ml", "ml": "ml",
            "assamese": "as", "as-in": "as", "as": "as",
            "odia": "or", "or-in": "or", "or": "or",
            "oriya": "or", "oriya-in": "or",
            "urdu": "ur", "ur-in": "ur", "ur": "ur",
            "english": "en", "en-in": "en", "en": "en"
        }
        return mapping.get(clean_label, "en")

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        """
        Run LID then ASR on the audio chunk.
        """
        if len(audio_data) == 0:
            return ASRResult(text="", language_code="en", confidence=0.0)

        # Ensure float32 and mono
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        if len(audio_data.shape) > 1:
            audio_data = audio_data[:, 0]

        # 1. Run LID
        signal = torch.tensor(audio_data).unsqueeze(0).to(self.device)
        prediction = self.lid_model.classify_batch(signal)
        # prediction format: (out_prob, score, index, text_lab)
        confidence = float(prediction[1].exp().item())
        lid_label = prediction[3][0] # e.g. 'ta: Tamil'
        
        lang_code = self._map_language(lid_label)
        
        # 2. Run ASR
        supported_by_indic = {
            'as', 'bn', 'brx', 'doi', 'gu', 'hi', 'kn', 'kok', 'ks', 'mai', 
            'ml', 'mni', 'mr', 'ne', 'or', 'pa', 'sa', 'sat', 'sd', 'ta', 'te', 'ur'
        }
        
        if lang_code in supported_by_indic:
            # indic-conformer expects shape (1, T)
            wav_tensor = torch.tensor(audio_data).unsqueeze(0).to(self.device)
            with torch.no_grad():
                # Perform ASR with CTC decoding (fastest for streaming)
                transcription_ctc = self.asr_model(wav_tensor, lang_code, "ctc")
                
            text = transcription_ctc[0] if isinstance(transcription_ctc, list) and len(transcription_ctc) > 0 else transcription_ctc
        else:
            # Fallback to Whisper for English or unsupported languages
            # Whisper pipeline handles sampling rate matching internally, but expects numpy array
            whisper_result = self.whisper_pipe(audio_data)
            text = whisper_result["text"]
        if not isinstance(text, str):
            text = str(text)

        return ASRResult(
            text=text.strip(),
            language_code=lang_code,
            confidence=confidence,
        )
