import os
import sys
import asyncio
from pathlib import Path

# Add backend/src directory to path
backend_src_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_src_path))

# Load environment variables
from dotenv import load_dotenv
load_dotenv(backend_src_path / ".env")

# Ensure environment vars are set
os.environ.setdefault("HF_HOME", r"H:\Cipher\models\huggingface")
os.environ.setdefault("WHISPER_DOWNLOAD_DIR", r"H:\Cipher\models\whisper")

from src.vad.silero import SileroVAD
from src.asr.conformer_asr import ConformerASR
from src.tts.omni_tts import OmniTTS
from src.api.web_pipeline import WebVoicePipeline

async def main():
    print("Loading models...")
    vad = SileroVAD()
    asr = ConformerASR()
    shared_tts = OmniTTS()
    tts_models = {
        "CustomerCare": shared_tts,
        "Shopper": shared_tts,
        "OrderOps": shared_tts,
    }
    pipeline = WebVoicePipeline(vad=vad, asr=asr, tts_models=tts_models)
    
    print("Initializing session...")
    pipeline.init_session()
    
    audio_chunks_received = 0
    
    async def send_callback(msg):
        nonlocal audio_chunks_received
        t = msg.get("type")
        if t == "audio":
            audio_chunks_received += 1
            print(f"  [Callback] Audio chunk #{audio_chunks_received} size={len(msg.get('data'))} bytes")
        elif t == "transcript":
            print(f"  [Callback] Transcript ({msg.get('role')}): {msg.get('text')} (partial={msg.get('partial')})")
        elif t == "agent":
            print(f"  [Callback] Agent: {msg.get('name')}")
        else:
            print(f"  [Callback] {msg}")

    print("Generating response...")
    await pipeline.generate_response(
        text="வணக்கம்! நான் எப்படி உதவலாம்?",
        send_callback=send_callback
    )
    print(f"Finished. Total audio chunks received: {audio_chunks_received}")
    assert audio_chunks_received > 0, "Failed to generate any audio chunks!"
    print("Test passed successfully!")

if __name__ == "__main__":
    asyncio.run(main())
