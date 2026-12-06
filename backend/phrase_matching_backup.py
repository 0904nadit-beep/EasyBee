
import unicodedata


# Processing limits
MIN_PHRASE_WORDS = 5
MAX_PHRASE_WORDS = 30
MAX_PHRASES_PER_DOCUMENT = 10000


def tokenize_with_offsets(text: str) -> list[dict]:
    """
    Tokenize English and Bengali text while preserving
    original character positions.

    Supports Unicode letters, numbers and combining marks.
    """

    tokens = []
    start = None

    for index, character in enumerate(text):
        category = unicodedata.category(character)

        # Letters, numbers and combining marks.
        is_word_character = category[0] in ("L", "N", "M")

        if is_word_character:
            if start is None:
                start = index

        elif start is not None:
            tokens.append({
                "text": text[start:index].lower(),
                "start": start,
                "end": index
            })
            start = None

    # Capture the final token.
    if start is not None:
        tokens.append({
            "text": text[start:].lower(),
            "start": start,
            "end": len(text)
        })

    return tokens


def extract_phrases(
    tokens: list[dict],
    min_words: int = MIN_PHRASE_WORDS,
    max_words: int = MAX_PHRASE_WORDS
) -> dict:
    """
    Extract word sequences and preserve their positions.
    """

    phrases = {}
    total_phrases = 0

    for size in range(min_words, max_words + 1):

        for index in range(len(tokens) - size + 1):

            sequence = tokens[index:index + size]

            phrase = " ".join(
                token["text"] for token in sequence
            )

            phrases.setdefault(phrase, []).append({
                "start": sequence[0]["start"],
                "end": sequence[-1]["end"],
                "word_count": size
            })

            total_phrases += 1

            if total_phrases >= MAX_PHRASES_PER_DOCUMENT:
                return phrases

    return phrases


def find_matching_phrases(
    text_a: str,
    text_b: str,
    min_words: int = MIN_PHRASE_WORDS,
    max_words: int = MAX_PHRASE_WORDS,
    limit: int = 50
) -> list[dict]:
    """
    Find exact overlapping phrases between two documents.

    Matching is case-insensitive and ignores punctuation
    between words.

    Original text and character positions are preserved.
    """

    # Validate input types.
    if not isinstance(text_a, str) or not isinstance(text_b, str):
        raise ValueError("Both inputs must be strings.")

    # Handle empty documents.
    if not text_a.strip() or not text_b.strip():
        return []

    # Validate phrase lengths.
    if (
        not isinstance(min_words, int)
        or isinstance(min_words, bool)
    ):
        raise ValueError("min_words must be an integer.")

    if (
        not isinstance(max_words, int)
        or isinstance(max_words, bool)
    ):
        raise ValueError("max_words must be an integer.")

    if min_words < 2 or max_words < min_words:
        raise ValueError("Invalid phrase length limits.")

    if max_words > 100:
        raise ValueError("max_words cannot exceed 100.")

    # Validate result limit.
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer.")

    # Tokenize both documents.
    tokens_a = tokenize_with_offsets(text_a)
    tokens_b = tokenize_with_offsets(text_b)

    # Extract phrase sequences.
    phrases_a = extract_phrases(
        tokens_a,
        min_words,
        max_words
    )

    phrases_b = extract_phrases(
        tokens_b,
        min_words,
        max_words
    )

    # Identify shared phrases.
    common_phrases = set(phrases_a) & set(phrases_b)

    results = []

    for phrase in common_phrases:

        for location_a in phrases_a[phrase]:

            for location_b in phrases_b[phrase]:

                results.append({
                    "phrase": phrase,
                    "word_count": location_a["word_count"],

                    "text_a": text_a[
                        location_a["start"]:location_a["end"]
                    ],

                    "text_b": text_b[
                        location_b["start"]:location_b["end"]
                    ],

                    "location_a": {
                        "start": location_a["start"],
                        "end": location_a["end"]
                    },

                    "location_b": {
                        "start": location_b["start"],
                        "end": location_b["end"]
                    }
                })

    # Prioritize longer matching phrases.
    results.sort(
        key=lambda item: item["word_count"],
        reverse=True
    )

    # Remove shorter matches contained inside longer matches
    # at the same corresponding locations.
    filtered = []

    for result in results:

        duplicate = False

        for existing in filtered:

            if (
                existing["location_a"]["start"]
                <= result["location_a"]["start"]

                and existing["location_a"]["end"]
                >= result["location_a"]["end"]

                and existing["location_b"]["start"]
                <= result["location_b"]["start"]

                and existing["location_b"]["end"]
                >= result["location_b"]["end"]
            ):
                duplicate = True
                break

        if not duplicate:
            filtered.append(result)

        if len(filtered) >= limit:
            break

    return filtered
