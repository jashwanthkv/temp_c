import os
import warnings
from collections.abc import Iterable

from dotenv import load_dotenv, find_dotenv
from src.agents.session import VoiceSession
from src.core.interfaces import ILLM

# Suppress verbose generation warnings
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
warnings.filterwarnings('ignore', category=UserWarning)

load_dotenv(find_dotenv())


def build_language_instruction(lang_code: str, lang_name: str) -> str:
    """
    Build a language instruction to inject into agent system prompts.
    Returns empty string for English (no special instruction needed).
    For other languages, instructs the LLM to respond in that language's script.
    """
    if lang_code == "en":
        return (
            "IMPORTANT: Please respond in the exact same language and script the user used. "
            "If their input is in English, respond in English. If their input is in another language's script (like Tamil or Telugu), respond in that language."
        )
    return (
        f"IMPORTANT: The user is speaking {lang_name}. "
        f"You MUST respond entirely in {lang_name} script. "
        f"Do not mix in English unless the user explicitly asks. "
        f"If you don't know a term in {lang_name}, use the closest equivalent naturally."
    )


class LLMModel(ILLM):
    def __init__(self) -> None:
        """
        Initialize the LangGraph agent session wrapper.
        """
        self.session = VoiceSession()

    def add_human_message(self, text: str) -> None:
        self.session.add_human_message(text)
        
    def add_ai_message(self, text: str) -> None:
        self.session.update_last_ai_message(text)

    @property
    def active_agent_name(self) -> str:
        return self.session.active_agent_name

    def generate_response_stream(self, user_text: str) -> Iterable[str]:
        """
        Yields text chunks (tokens) as they arrive from the active LLM Agent.
        """
        yield from self.session.stream_response(user_text)
