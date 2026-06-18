import os
import json
import tempfile
import soundfile as sf
from google import genai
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
    AutoModel,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline
)
import inspect
_original_getmodule = inspect.getmodule
def _safe_getmodule(object, _filename=None):
    try:
        return _original_getmodule(object, _filename)
    except ImportError:
        return None
inspect.getmodule = _safe_getmodule

from speechbrain.inference.classifiers import EncoderClassifier

from src.core.interfaces import ASRResult, IASR


class ConformerASR(IASR):
    """
    Streaming ASR pipeline combining LID (speechbrain/lang-id-voxlingua107-ecapa) and ASR (indic-conformer-600m-multilingual).
    """

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        device_name = "GPU" if self.device == "cuda" else "CPU"
        
        # Initialize Gemini for LID
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        if self.gemini_key:
            self.genai_client = genai.Client(api_key=self.gemini_key)
        else:
            print("[ASR Warning] GEMINI_API_KEY not found in environment!")
            self.genai_client = None
        
        print(f"[ASR] Loading SpeechBrain LID model (lang-id-voxlingua107-ecapa) on {device_name}...")
        self.lid_model = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa", 
            run_opts={"device": self.device}
        )

        print(f"[ASR] Loading ASR model (ai4bharat/indic-conformer-600m-multilingual) on {device_name}...")
        asr_model_id = "ai4bharat/indic-conformer-600m-multilingual"
        self.asr_model = AutoModel.from_pretrained(asr_model_id, trust_remote_code=True)
        self.asr_model = self.asr_model.to(self.device)
        self.asr_model.eval()

        print(f"[ASR] Loading fallback ASR (openai/whisper-small) on {device_name}...")
        whisper_id = "openai/whisper-small"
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
        Map the output of SpeechBrain VoxLingua107 to the language code expected by indic-conformer.
        SpeechBrain outputs ISO 639-1 code prefix usually, e.g. 'en: English', 'ta: Tamil'.
        """
        # Get the first part before the colon or space, e.g., 'en' from 'en: English'
        clean_label = lid_label.split(':')[0].split(' ')[0].strip().lower()
        
        mapping = {
            # Normalize common outputs to ISO 639-1 (indic-conformer input)
            "hi": "hi", "mr": "mr", "ta": "ta", "te": "te",
            "kn": "kn", "gu": "gu", "pa": "pa", "bn": "bn",
            "ml": "ml", "as": "as", "or": "or", "ur": "ur",
            "en": "en", "ne": "ne", "sa": "sa", "sd": "sd",
        }
        return mapping.get(clean_label, "en")

    def _vote_language(self, per_word_results: list[tuple[str, float]], context_language: str) -> str:
        """
        Algorithm:
        1. If at least 35% of words are native (Indic) with confidence >= 0.5 -> Pick the one with highest count (if multiple).
        2. Else -> Pick 'en'.
        """
        native_votes = []
        for lang, conf in per_word_results:
            if lang != "en" and conf >= 0.5:
                native_votes.append((lang, conf))

        
        total_words = len(per_word_results)
        if total_words > 0 and (len(native_votes) / total_words) < 0.35:
            return "en"
            
        if not native_votes:
            # Fallback for no highly confident native words -> 'en'
            return "en"
            
        # If we have native votes, we group by language
        from collections import defaultdict
        lang_counts = defaultdict(int)
        lang_confs = defaultdict(list)
        for lang, conf in native_votes:
            lang_counts[lang] += 1
            lang_confs[lang].append(conf)
            
        # Pick the one with the highest count
        best_lang = None
        best_count = -1
        best_avg_conf = -1.0
        
        for lang, count in lang_counts.items():
            avg_conf = sum(lang_confs[lang]) / len(lang_confs[lang])
            if count > best_count:
                best_count = count
                best_lang = lang
                best_avg_conf = avg_conf
            elif count == best_count:
                if avg_conf > best_avg_conf:
                    best_lang = lang
                    best_avg_conf = avg_conf
                    
        return best_lang

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000,
                   context_language: str = "en") -> ASRResult:
        """
        Run Word-Level LID then ASR on the audio chunk.
        """
        if len(audio_data) == 0:
            return ASRResult(text="", language_code="en", confidence=0.0)

        # Ensure float32 and mono
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        if len(audio_data.shape) > 1:
            audio_data = audio_data[:, 0]

        duration = len(audio_data) / sample_rate
        
        if duration < 0.5:
            # Too short for word-level, just default to English rather than getting stuck on a previous session language
            return ASRResult(text="", language_code="en", confidence=1.0)
            
        # 1. Quick Whisper pass for word timestamps (and English transcription)
        try:
            whisper_result = self.whisper_pipe(audio_data, return_timestamps="word")
            whisper_text = whisper_result["text"]
            chunks = whisper_result.get("chunks", [])
        except Exception as e:
            print(f"[ASR] Whisper word timestamp failed: {e}")
            whisper_text = ""
            chunks = []

        # 2. Gemini 2.5 Flash LID
        lang_code = "en"
        confidence = 1.0
        
        if False and self.genai_client:  # Gemini disabled in favor of chunk-based local LID
            # Write audio to temporary WAV file for Gemini upload
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                sf.write(tmp_file.name, audio_data, sample_rate)
                tmp_path = tmp_file.name

            try:
                audio_file = self.genai_client.files.upload(file=tmp_path)
                
                response = self.genai_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[
                        audio_file,
                        """
                        Identify the primary spoken language in this audio.
                        Return ONLY a JSON object:
                        {
                          "language": "Tamil",
                          "code": "ta",
                          "confidence": 0.95
                        }
                        """
                    ]
                )
                
                # Parse JSON
                text_resp = response.text
                if "```json" in text_resp:
                    text_resp = text_resp.split("```json")[1].split("```")[0].strip()
                elif "```" in text_resp:
                    text_resp = text_resp.split("```")[1].strip()
                    
                result_json = json.loads(text_resp)
                lang_code = result_json.get("code", "en")
                confidence = float(result_json.get("confidence", 1.0))
                print(f"[ASR LID] Gemini result: {text_resp} -> Final: {lang_code}")
                
                # Optionally delete file from Gemini
                try:
                    self.genai_client.files.delete(name=audio_file.name)
                except Exception:
                    pass

            except Exception as e:
                print(f"[ASR LID] Gemini LID failed: {e}")
                lang_code = "en"
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            print("[ASR LID] No Gemini API key, defaulting to 'en'")
            lang_code = "en"

        # --- 2-WORD CHUNK AVERAGE VOTING LID ---
        lang_code = "en"
        confidence = 1.0
        
        if len(chunks) > 0:
            slices = []
            # Group into 2-word chunks
            for i in range(0, len(chunks), 2):
                chunk_group = chunks[i:i+2]
                start_time = chunk_group[0].get("timestamp", [None, None])[0]
                end_time = chunk_group[-1].get("timestamp", [None, None])[1]
                
                if start_time is None:
                    continue
                if end_time is None:
                    end_time = duration
                    
                start_idx = int(start_time * sample_rate)
                end_idx = int(end_time * sample_rate)
                
                # Make sure slice is valid
                if start_idx >= len(audio_data) or end_idx <= start_idx:
                    continue
                    
                word_audio = audio_data[start_idx:end_idx]
                
                # SpeechBrain needs at least some audio, pad if too short (<0.3s)
                min_len = int(0.3 * sample_rate)
                if len(word_audio) < min_len:
                    padding = min_len - len(word_audio)
                    word_audio = np.pad(word_audio, (0, padding), "constant")
                    
                slices.append(word_audio)
                
            if len(slices) > 0:
                # Find max length for batching
                max_len = max(len(s) for s in slices)
                batch = []
                for s in slices:
                    if len(s) < max_len:
                        s = np.pad(s, (0, max_len - len(s)), "constant")
                    batch.append(s)
                    
                batch_tensor = torch.tensor(np.array(batch)).to(self.device)
                
                lang_confidences = {}
                lang_counts = {}
                
                with torch.no_grad():
                    predictions = self.lid_model.classify_batch(batch_tensor)
                    labels = predictions[3]
                    scores = predictions[1]
                    
                    for i in range(len(labels)):
                        label = labels[i]
                        conf = float(torch.exp(scores[i]).item())
                        lang = self._map_language(label)
                        
                        lang_confidences[lang] = lang_confidences.get(lang, 0.0) + conf
                        lang_counts[lang] = lang_counts.get(lang, 0) + 1
                        
                # Calculate averages
                averages = {lang: lang_confidences[lang] / lang_counts[lang] for lang in lang_confidences}
                
                if averages:
                    best_lang = max(averages, key=averages.get)
                    best_conf = averages[best_lang]
                    
                    if best_lang == "en" and best_conf < 0.6:
                        lang_code = context_language
                        confidence = best_conf
                    else:
                        lang_code = best_lang
                        confidence = best_conf
                        
                    print(f"[ASR LID] 2-word averages: {averages} -> Final: {lang_code}")
        else:
            # Fallback to single-pass if no chunks were found
            wav_tensor = torch.tensor(audio_data).unsqueeze(0).to(self.device)
            with torch.no_grad():
                prediction = self.lid_model.classify_batch(wav_tensor)
                lid_label = prediction[3][0]
                confidence = float(torch.exp(prediction[1][0]).item())
            raw_lang_code = self._map_language(lid_label)
            
            lang_code = raw_lang_code
            if confidence < 0.65:
                lang_code = "en"
            print(f"[ASR LID] Single-pass fallback: raw={raw_lang_code} conf={confidence:.2f} -> final={lang_code}")
        # --- END 2-WORD CHUNK AVERAGE VOTING LID ---

        # 4. ASR Dispatch
        supported_by_indic = {
            'as', 'bn', 'brx', 'doi', 'gu', 'hi', 'kn', 'kok', 'ks', 'mai', 
            'ml', 'mni', 'mr', 'ne', 'or', 'pa', 'sa', 'sat', 'sd', 'ta', 'te', 'ur'
        }
        
        if lang_code in supported_by_indic:
            wav_input = torch.tensor(audio_data).unsqueeze(0).to(self.device)
            with torch.no_grad():
                transcription_ctc = self.asr_model(wav_input, lang_code, "ctc")
            text = transcription_ctc[0] if isinstance(transcription_ctc, list) and len(transcription_ctc) > 0 else transcription_ctc
        else:
            # We already have the Whisper transcript from Step 1!
            text = whisper_text
            
        if not isinstance(text, str):
            text = str(text)

        return ASRResult(
            text=text.strip(),
            language_code=lang_code,
            confidence=confidence,
        )
