#!/usr/bin/env python3
"""
utility-agent-context-compressor
---------------------------------
Token Density Optimizer: compresses verbose text into a concise,
information-dense form and writes a cleanup log.

Usage:
    python context_compressor.py --file <input_file.txt>
    python context_compressor.py --text "Your long text here..."
"""

import argparse
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Optional NLTK support (graceful degradation when not installed)
# ---------------------------------------------------------------------------
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize, sent_tokenize

    def _ensure_nltk_data():
        for resource in ("stopwords", "punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{resource}")
            except LookupError:
                try:
                    nltk.data.find(f"corpora/{resource}")
                except LookupError:
                    nltk.download(resource, quiet=True)

    _ensure_nltk_data()
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

# ---------------------------------------------------------------------------
# Courtesy / filler phrase patterns (language-agnostic regexes)
# ---------------------------------------------------------------------------
COURTESY_PATTERNS = [
    r"\bHola[,\s]+[¿¡]?c[oó]mo\s+est[aá]s\??",
    r"\bPor\s+favor[,\s]+ser[ií]a\s+tan\s+amable\s+de[.,]?",
    r"\bGracias\s+por\s+su\s+atenci[oó]n[.,]?",
    r"\bEspero\s+que\s+est[eé]s?\s+bien[^.]*[.,]?",
    r"\bQuisiera\s+pedirle\s+(amablemente\s+)?que[.,]?",
    r"\bUn\s+cordial\s+saludo[.,]?",
    r"\bSaludos\s+cordiales[.,]?",
    r"\bAtentamente[.,]?",
    r"\bHello[,\s]+how\s+are\s+you\??",
    r"\bHi[,\s]+hope\s+you('re|re)\s+doing\s+well[.,]?",
    r"\bThank\s+you\s+for\s+your\s+time[.,]?",
    r"\bPlease[,\s]+could\s+you\s+kindly[.,]?",
    r"\bI\s+hope\s+this\s+(email\s+)?finds\s+you\s+well[.,]?",
    r"\bBest\s+regards[.,]?",
    r"\bKind\s+regards[.,]?",
    r"\bSincerely[.,]?",
]
COURTESY_RE = re.compile(
    "|".join(COURTESY_PATTERNS), flags=re.IGNORECASE | re.UNICODE
)

# Filler adverbs / discourse markers
FILLER_WORDS_RE = re.compile(
    r"\b(básicamente|literalmente|obviamente|realmente|definitivamente|"
    r"actualmente|naturalmente|claramente|esencialmente|fundamentalmente|"
    r"basically|literally|obviously|really|definitely|actually|naturally|"
    r"clearly|essentially|fundamentally|you\s+know|I\s+mean|kind\s+of|"
    r"sort\s+of|as\s+a\s+matter\s+of\s+fact|to\s+be\s+honest)\b",
    flags=re.IGNORECASE | re.UNICODE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def simple_tokenize(text: str) -> list[str]:
    """Word tokenizer that works without NLTK."""
    return re.findall(r"\b\w+\b", text.lower())


def get_stop_words() -> set[str]:
    if NLTK_AVAILABLE:
        sw = set(stopwords.words("spanish")) | set(stopwords.words("english"))
    else:
        # Minimal built-in fallback stop-word list (ES + EN)
        sw = {
            "de", "la", "el", "en", "y", "a", "que", "se", "los", "las",
            "por", "con", "una", "un", "es", "para", "del", "al", "lo",
            "como", "más", "pero", "sus", "le", "ya", "o", "fue", "este",
            "ha", "si", "the", "an", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does",
            "did", "will", "would", "could", "should", "may", "might",
            "shall", "can", "to", "of", "and", "in", "that", "for",
            "on", "with", "as", "at", "by", "from", "or", "but", "not",
            "this", "it", "its", "also", "so", "if", "than", "then",
        }
    return sw


def count_tokens(text: str) -> int:
    """Approximate token count (word-level)."""
    return len(re.findall(r"\S+", text))


def extract_keywords(text: str, top_n: int = 15) -> list[str]:
    """Return the top-N content keywords by frequency."""
    stop_words = get_stop_words()
    tokens = simple_tokenize(text)
    filtered = [t for t in tokens if t not in stop_words and len(t) > 2]
    freq = Counter(filtered)
    return [word for word, _ in freq.most_common(top_n)]


def sentence_split(text: str) -> list[str]:
    """Split text into sentences."""
    if NLTK_AVAILABLE:
        return sent_tokenize(text)
    # Simple fallback: split on sentence-ending punctuation
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if s.strip()]


def is_informative(sentence: str, stop_words: set[str]) -> bool:
    """Return True if the sentence carries enough content tokens."""
    tokens = simple_tokenize(sentence)
    content = [t for t in tokens if t not in stop_words and len(t) > 2]
    return len(content) >= 3


def paragraph_to_bullets(paragraph: str, stop_words: set[str]) -> list[str]:
    """Convert a paragraph into a list of concise bullet-point strings."""
    sentences = sentence_split(paragraph)
    bullets = []
    for sent in sentences:
        # Remove courtesy phrases and filler words
        cleaned = COURTESY_RE.sub("", sent)
        cleaned = FILLER_WORDS_RE.sub("", cleaned)
        # Collapse extra whitespace
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .,;:-")
        if cleaned and is_informative(cleaned, stop_words):
            bullets.append(f"• {cleaned}")
    return bullets


# ---------------------------------------------------------------------------
# Core compression pipeline
# ---------------------------------------------------------------------------

def compress(text: str) -> tuple[str, int, int]:
    """
    Compress *text* into a dense bullet-point form.

    Returns:
        compressed_text, initial_token_count, final_token_count
    """
    initial_tokens = count_tokens(text)

    stop_words = get_stop_words()

    # Split into paragraphs
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    all_bullets: list[str] = []
    for para in paragraphs:
        bullets = paragraph_to_bullets(para, stop_words)
        all_bullets.extend(bullets)

    # De-duplicate while preserving order
    seen: set[str] = set()
    unique_bullets: list[str] = []
    for b in all_bullets:
        key = b.lower()
        if key not in seen:
            seen.add(key)
            unique_bullets.append(b)

    compressed_text = "\n".join(unique_bullets)
    final_tokens = count_tokens(compressed_text)

    return compressed_text, initial_tokens, final_tokens


# ---------------------------------------------------------------------------
# Log writer
# ---------------------------------------------------------------------------

def write_log(
    compressed_text: str,
    initial_tokens: int,
    final_tokens: int,
    output_path: str = "cleanup_log_optimized.txt",
) -> None:
    tokens_saved = initial_tokens - final_tokens
    ratio = (final_tokens / initial_tokens * 100) if initial_tokens else 0.0

    header = (
        f"=== CLEANUP LOG — TOKEN DENSITY OPTIMIZER ===\n"
        f"Fecha       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Tokens iniciales : {initial_tokens}\n"
        f"Tokens finales   : {final_tokens}\n"
        f"Tokens ahorrados : {tokens_saved}\n"
        f"Ratio de concentración: {ratio:.1f}% del original\n"
        f"{'=' * 47}\n\n"
        f"TEXTO CONCENTRADO:\n\n"
    )

    Path(output_path).write_text(header + compressed_text, encoding="utf-8")
    print(header + compressed_text)
    print(f"\n[✓] Log guardado en: {output_path}")

    if ratio < 30:
        print(f"[✓] Objetivo alcanzado: ratio {ratio:.1f}% < 30%")
    else:
        print(
            f"[!] Ratio {ratio:.1f}% ≥ 30% — el texto ya era conciso "
            "o requiere ajuste manual."
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Token Density Optimizer — compresses verbose text."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", metavar="FILE", help="Path to a .txt input file.")
    group.add_argument(
        "--text", metavar="TEXT", help="Input text as a command-line string."
    )
    parser.add_argument(
        "--output",
        default="cleanup_log_optimized.txt",
        help="Output log file path (default: cleanup_log_optimized.txt)",
    )
    args = parser.parse_args()

    if args.text:
        raw_text = args.text
    elif args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"[ERROR] File not found: {path}", file=sys.stderr)
            sys.exit(1)
        raw_text = path.read_text(encoding="utf-8")
    else:
        parser.print_help()
        sys.exit(1)

    compressed, initial, final = compress(raw_text)
    write_log(compressed, initial, final, output_path=args.output)


if __name__ == "__main__":
    main()
