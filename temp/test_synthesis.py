import os
import sys
from pathlib import Path

backend_src_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_src_path))

from dotenv import load_dotenv
load_dotenv(backend_src_path / ".env")

os.environ["HF_HOME"] = r"H:\Cipher\models\huggingface"

import numpy as np
from src.tts.omni_tts import OmniTTS

def test():
    print("Initializing OmniTTS...")
    tts = OmniTTS()
    print("Synthesizing...")
    try:
        audio, sr = tts.synthesize("வணக்கம்!", "female, young adult, moderate pitch, indian accent")
        print("Success! Generated audio size:", audio.size)
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test()
