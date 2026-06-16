import re


class SentenceChunker:
    """
    Buffers incoming text tokens and yields small clause-first chunks
    suitable for low-latency TTS.

    The first spoken chunk is intentionally short so playback can start early,
    then later chunks grow a bit to reduce over-fragmented audio.
    Strips markdown formatting so TTS reads clean, natural text.
    """

    # Minimum number of cleaned words before a chunk is allowed to be emitted.
    # Prevents tiny fragments (e.g., "Sure," or "Well, I") from reaching the
    # NAR TTS model, which struggles with very short inputs.
    MIN_EMIT_WORDS = 3

    def __init__(
        self,
        first_chunk_words: int = 6,
        continuation_words: int = 10,
        max_words: int = 20,
    ) -> None:
        self.buffer = ""
        self.first_chunk_words = first_chunk_words
        self.continuation_words = continuation_words
        self.max_words = max_words
        self.has_emitted_chunk = False
        self.sentence_pattern = re.compile(r'([.?!]+|\n)')
        self.clause_pattern = re.compile(r'([,;:]+| - | -- | — )')

    @staticmethod
    def _clean_for_tts(text: str) -> str:
        """
        Strip markdown formatting so TTS reads clean, natural text.
        """
        text = text.replace('`', '')
        # Remove bold/italic markers
        text = text.replace('**', '').replace('*', '')
        # Remove heading markers
        text = re.sub(r'^#{1,6}\s*', '', text)
        # Remove numbered list prefixes like "1. " or "2. "
        text = re.sub(r'^\d+\.\s+', '', text.strip())
        # Remove bullet list prefixes like "- " or "* "
        text = re.sub(r'^[-*]\s+', '', text.strip())
        # Collapse multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _target_words(self) -> int:
        return self.continuation_words if self.has_emitted_chunk else self.first_chunk_words

    def _emit_chunk(self, chunk: str, force: bool = False) -> str | None:
        """Clean a chunk for TTS. Returns None if the chunk is too short to emit
        (unless force=True, which is used during flush at end of generation)."""
        cleaned = self._clean_for_tts(chunk)
        if not cleaned:
            return None
        # Don't emit tiny fragments — they cause the NAR TTS to drop words
        if not force and len(cleaned.split()) < self.MIN_EMIT_WORDS:
            return None
        self.has_emitted_chunk = True
        return cleaned

    def _split_at_match_end(self, match_end: int) -> str | None:
        end_idx = match_end
        while end_idx < len(self.buffer) and self.buffer[end_idx].isspace():
            end_idx += 1

        chunk = self.buffer[:end_idx].strip()
        remainder = self.buffer[end_idx:]
        result = self._emit_chunk(chunk)
        if result is not None:
            # Chunk was accepted — commit the split
            self.buffer = remainder
        # If result is None the buffer stays untouched so the text accumulates
        return result

    def _split_at_word_count(self, word_count: int) -> str | None:
        raw_words = self.buffer.split()
        if len(raw_words) < word_count:
            return None

        take_raw = ' '.join(raw_words[:word_count])
        start_idx = self.buffer.find(take_raw)
        if start_idx < 0:
            return None

        end_idx = start_idx + len(take_raw)
        while end_idx < len(self.buffer) and self.buffer[end_idx].isspace():
            end_idx += 1

        chunk = self.buffer[:end_idx].strip()
        remainder = self.buffer[end_idx:]
        result = self._emit_chunk(chunk)
        if result is not None:
            self.buffer = remainder
        return result

    def process_token(self, token: str):
        """
        Takes a token string. Yields completed chunks suitable for TTS.
        Splits eagerly at punctuation, then clause boundaries, then adaptive
        word counts to keep first-audio latency low.
        """
        self.buffer += token

        while True:
            cleaned_buf = self._clean_for_tts(self.buffer)
            word_count = len(cleaned_buf.split()) if cleaned_buf else 0
            target_words = self._target_words()

            sentence_match = self.sentence_pattern.search(self.buffer)
            if sentence_match and word_count >= 1:
                emitted = self._split_at_match_end(sentence_match.end())
                if emitted:
                    yield emitted
                    continue
                # Chunk was too short to emit — wait for more tokens
                break

            clause_match = self.clause_pattern.search(self.buffer)
            if clause_match and word_count >= max(6, target_words - 1):
                emitted = self._split_at_match_end(clause_match.end())
                if emitted:
                    yield emitted
                    continue
                break

            if word_count >= self.max_words:
                emitted = self._split_at_word_count(self.max_words)
                if emitted:
                    yield emitted
                    continue
                break

            if word_count >= target_words and self.buffer.endswith((" ", "\n")):
                emitted = self._split_at_word_count(target_words)
                if emitted:
                    yield emitted
                    continue
                break

            break

    def flush(self):
        """
        Yields any remaining text in the buffer (used at the end of generation).
        Force=True allows emitting short fragments at the very end.
        """
        cleaned = self._emit_chunk(self.buffer.strip(), force=True)
        self.buffer = ""
        if cleaned:
            yield cleaned
