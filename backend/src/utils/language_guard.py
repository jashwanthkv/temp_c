"""
Multilingual language validator.
Whisper provides the language code directly — no separate detection needed.
This module validates, maps, and provides fallback logic.
"""


SUPPORTED_LANGUAGES = {
    "hi", "bn", "te", "mr", "ta", "ur", "gu", "kn",
    "or", "pa", "ml", "as", "ne", "sa",
    "en",  # English always supported
}

LANGUAGE_NAMES = {
    "hi": "Hindi",       "bn": "Bengali",    "te": "Telugu",
    "mr": "Marathi",     "ta": "Tamil",      "ur": "Urdu",
    "gu": "Gujarati",    "kn": "Kannada",    "or": "Odia",
    "pa": "Punjabi",     "ml": "Malayalam",   "as": "Assamese",
    "ne": "Nepali",      "sa": "Sanskrit",    "en": "English",
}

# Languages that use right-to-left scripts
RTL_LANGUAGES = {"ur", "ks", "sd"}


class LanguageValidator:
    """
    Thin validator for Whisper-detected language codes.
    If the detected language is unsupported, falls back to English.
    """

    def is_supported(self, lang_code: str) -> bool:
        """Check if the detected language is in our supported set."""
        return lang_code in SUPPORTED_LANGUAGES

    def get_name(self, lang_code: str) -> str:
        """Get the display name for a language code."""
        return LANGUAGE_NAMES.get(lang_code, lang_code)

    def is_rtl(self, lang_code: str) -> bool:
        """Check if the language uses a right-to-left script."""
        return lang_code in RTL_LANGUAGES

    def resolve(self, lang_code: str) -> tuple[str, str]:
        """
        Resolve a detected language code to a supported (code, name) pair.
        Falls back to English if the language is unsupported.

        Returns:
            Tuple of (language_code, language_name)
        """
        if self.is_supported(lang_code):
            return lang_code, self.get_name(lang_code)

        # Unsupported language (e.g. Bodo, Santali, Dogri) → fall back to English
        print(
            f"[LanguageValidator] Unsupported language '{lang_code}' detected. "
            "Falling back to English."
        )
        return "en", "English"
