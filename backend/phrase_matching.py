
import unicodedata


# Processing limits
MIN_PHRASE_WORDS = 5
MAX_PHRASE_WORDS = 30
MAX_PHRASES_PER_DOCUMENT = 10000


def tokenize_with_offsets(text: str) -> list[dict]:
    """
    Tokenize English and Bengali text while preserving
    original character positions.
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
    Extract phrase sequences while preserving their positions.

    Longer phrases are processed first so the processing
    limit prioritizes longer matches.
    """

    phrases = {}
    total_phrases = 0

    for size in range(max_words, min_words - 1, -1):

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


def is_contained_match(
    candidate_a: dict,
    candidate_b: dict,
    existing_matches: list[dict]
) -> bool:
    """
    Check whether a candidate is already covered by a
    longer match in both documents.
    """

    for existing in existing_matches:

        a_is_contained = (
            existing["location_a"]["start"]
            <= candidate_a["start"]

            and existing["location_a"]["end"]
            >= candidate_a["end"]
        )

        b_is_contained = (
            existing["location_b"]["start"]
            <= candidate_b["start"]

            and existing["location_b"]["end"]
            >= candidate_b["end"]
        )

        if a_is_contained and b_is_contained:
            return True

    return False


def find_matching_phrases(
    text_a: str,
    text_b: str,
    min_words: int = MIN_PHRASE_WORDS,
    max_words: int = MAX_PHRASE_WORDS,
    limit: int = 50
) -> list[dict]:
    """
    Find exact overlapping phrases between two documents.

    Features:
    - Case-insensitive matching.
    - Ignores punctuation between words.
    - Supports Unicode letters, including Bengali.
    - Preserves original text and character offsets.
    - Prioritizes longer matching phrases.
    - Avoids generating every possible repeated occurrence pair.

    When a phrase occurs multiple times, occurrences are
    paired in document order rather than using a full
    Cartesian product.
    """

    # -----------------------------------
    # 1. INPUT VALIDATION
    # -----------------------------------

    if not isinstance(text_a, str) or not isinstance(text_b, str):
        raise ValueError("Both inputs must be strings.")

    if not text_a.strip() or not text_b.strip():
        return []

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

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer.")

    # -----------------------------------
    # 2. TOKENIZATION
    # -----------------------------------

    tokens_a = tokenize_with_offsets(text_a)
    tokens_b = tokenize_with_offsets(text_b)

    if len(tokens_a) < min_words or len(tokens_b) < min_words:
        return []

    # -----------------------------------
    # 3. PHRASE INDEXING
    # -----------------------------------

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

    common_phrases = set(phrases_a).intersection(phrases_b)

    # -----------------------------------
    # 4. LONGEST MATCHES FIRST
    # -----------------------------------

    ordered_phrases = sorted(
        common_phrases,
        key=lambda phrase: (
            phrases_a[phrase][0]["word_count"],
            phrase
        ),
        reverse=True
    )

    results = []

    # -----------------------------------
    # 5. MATCH OCCURRENCES
    # -----------------------------------

    for phrase in ordered_phrases:

        locations_a = phrases_a[phrase]
        locations_b = phrases_b[phrase]

        # Pair occurrences in document order.
        # This avoids the old nested Cartesian-product loops.
        for location_a, location_b in zip(
            locations_a,
            locations_b
        ):

            if is_contained_match(
                location_a,
                location_b,
                results
            ):
                continue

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

            if len(results) >= limit:
                return results

    return results
