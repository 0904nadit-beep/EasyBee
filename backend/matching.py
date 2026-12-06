
import math
import re

from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Processing limits
MAX_SENTENCES_PER_DOCUMENT = 250


def split_sentences_with_offsets(text: str) -> list[dict]:
    """
    Split English and Bengali text into sentences while preserving
    original character positions.

    Handles:
    - English and Bengali sentence-ending punctuation
    - Common abbreviations
    - Decimal numbers
    - Initials
    - Newlines and Windows line endings

    Positions are zero-based and end-exclusive.
    """

    abbreviations = {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr",
        "st", "vs", "etc", "e.g", "i.e", "no", "fig",
        "inc", "ltd", "dept", "approx", "rev", "gen"
    }

    protected = list(text)

    # Protect decimal points, such as 3.14.
    for match in re.finditer(r"(?<=\d)\.(?=\d)", text):
        protected[match.start()] = "\uE000"

    # Protect common abbreviations.
    for match in re.finditer(
        r"\b[A-Za-z]+(?:\.[A-Za-z]+)*\.",
        text
    ):
        token = match.group().lower().rstrip(".")

        if token in abbreviations:
            protected[match.end() - 1] = "\uE000"

    # Protect initials such as "A. Rahman".
    for match in re.finditer(
        r"\b[A-Z]\.(?=\s+[A-Z][a-z])",
        text
    ):
        protected[match.end() - 1] = "\uE000"

    protected_text = "".join(protected)

    # Detect sentence-ending punctuation and line breaks.
    boundaries = re.finditer(
        r"[.!?।؟]+(?=\s|$)|\r\n|\r|\n",
        protected_text
    )

    sentences = []
    start = 0

    def add_sentence(raw_start: int, raw_end: int):
        raw = text[raw_start:raw_end]

        leading = len(raw) - len(raw.lstrip())
        trailing_end = len(raw.rstrip())

        actual_start = raw_start + leading
        actual_end = raw_start + trailing_end

        cleaned = text[actual_start:actual_end]

        # Ignore extremely short fragments.
        if len(cleaned) >= 20:
            sentences.append({
                "text": cleaned,
                "start": actual_start,
                "end": actual_end,
                "sentence_number": len(sentences) + 1
            })

    for boundary in boundaries:
        add_sentence(start, boundary.end())
        start = boundary.end()

    add_sentence(start, len(text))

    return sentences


def select_optimal_matches(
    similarities,
    threshold: float
) -> list[dict]:
    """
    Find the globally highest-scoring one-to-one assignment.

    Uses the Hungarian algorithm.

    Assignments below the threshold are excluded.
    """

    if similarities.size == 0:
        return []

    scores = [
        [
            float(score) if score >= threshold else 0.0
            for score in row
        ]
        for row in similarities
    ]

    # Hungarian algorithm minimizes cost, so negate scores.
    costs = [
        [-score for score in row]
        for row in scores
    ]

    rows, columns = linear_sum_assignment(costs)

    selected = []

    for index_a, index_b in zip(rows, columns):
        score = float(similarities[index_a, index_b])

        if score < threshold:
            continue

        selected.append({
            "index_a": int(index_a),
            "index_b": int(index_b),
            "score": score
        })

    return selected


def has_paragraph_break(
    text: str,
    previous_sentence: dict,
    current_sentence: dict
) -> bool:
    """
    Check whether a paragraph or line break exists between
    two consecutive sentences in the original document.
    """

    gap = text[
        previous_sentence["end"]:current_sentence["start"]
    ]

    return bool(re.search(r"[\r\n]", gap))


def find_matching_passages(
    text_a: str,
    text_b: str,
    threshold: float = 0.55,
    limit: int = 20
) -> list[dict]:
    """
    Find similar passages between two documents.

    Uses:
    - Character-level TF-IDF
    - Cosine similarity
    - Optimal one-to-one sentence assignment
    - Paragraph-aware passage grouping

    Returns matching text, similarity scores and original positions.
    """

    # Validate input types.
    if not isinstance(text_a, str) or not isinstance(text_b, str):
        raise ValueError("Both inputs must be strings.")

    # Validate threshold.
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Threshold must be a finite number between 0 and 1.")

    # Validate result limit.
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError("Limit must be a positive integer.")

    # Reject empty documents.
    if not text_a.strip() or not text_b.strip():
        return []

    # Split documents into sentences.
    sentences_a = split_sentences_with_offsets(text_a)
    sentences_b = split_sentences_with_offsets(text_b)

    if not sentences_a or not sentences_b:
        return []

    # Protect memory and processing time.
    if len(sentences_a) > MAX_SENTENCES_PER_DOCUMENT:
        raise ValueError(
            f"Document A exceeds the limit of "
            f"{MAX_SENTENCES_PER_DOCUMENT} sentences. "
            "Please split it into smaller documents."
        )

    if len(sentences_b) > MAX_SENTENCES_PER_DOCUMENT:
        raise ValueError(
            f"Document B exceeds the limit of "
            f"{MAX_SENTENCES_PER_DOCUMENT} sentences. "
            "Please split it into smaller documents."
        )

    # Extract sentence text.
    texts_a = [item["text"] for item in sentences_a]
    texts_b = [item["text"] for item in sentences_b]

    # Character-level TF-IDF vectorization.
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=30000,
        sublinear_tf=True
    )

    try:
        matrix = vectorizer.fit_transform(texts_a + texts_b)

    except ValueError:
        return []

    # Separate document matrices.
    matrix_a = matrix[:len(texts_a)]
    matrix_b = matrix[len(texts_a):]

    # Calculate sentence similarities.
    similarities = cosine_similarity(matrix_a, matrix_b)

    # Find globally optimal sentence assignments.
    selected = select_optimal_matches(
        similarities,
        threshold
    )

    # Restore document order before grouping.
    selected.sort(key=lambda item: item["index_a"])

    # Group consecutive matching sentences.
    groups = []
    current_group = []

    for match in selected:

        if not current_group:
            current_group.append(match)
            continue

        previous = current_group[-1]

        previous_a = sentences_a[previous["index_a"]]
        current_a = sentences_a[match["index_a"]]

        previous_b = sentences_b[previous["index_b"]]
        current_b = sentences_b[match["index_b"]]

        # Check sentence order in both documents.
        consecutive_indices = (
            match["index_a"] == previous["index_a"] + 1
            and match["index_b"] == previous["index_b"] + 1
        )

        # Do not merge across paragraph boundaries.
        paragraph_continuity = (
            not has_paragraph_break(
                text_a, previous_a, current_a
            )
            and not has_paragraph_break(
                text_b, previous_b, current_b
            )
        )

        consecutive = (
            consecutive_indices and paragraph_continuity
        )

        if consecutive:
            current_group.append(match)

        else:
            groups.append(current_group)
            current_group = [match]

    if current_group:
        groups.append(current_group)

    # Build final passage results.
    results = []

    for group in groups:

        first = group[0]
        last = group[-1]

        first_a = sentences_a[first["index_a"]]
        last_a = sentences_a[last["index_a"]]

        first_b = sentences_b[first["index_b"]]
        last_b = sentences_b[last["index_b"]]

        start_a = first_a["start"]
        end_a = last_a["end"]

        start_b = first_b["start"]
        end_b = last_b["end"]

        # Average sentence similarity within the passage.
        average_score = sum(
            item["score"] for item in group
        ) / len(group)

        results.append({
            "text_a": text_a[start_a:end_a],
            "text_b": text_b[start_b:end_b],

            "similarity_percentage": round(
                average_score * 100, 2
            ),

            "sentence_matches": len(group),

            "location_a": {
                "sentence_number": first_a["sentence_number"],
                "sentence_number_end": last_a["sentence_number"],
                "start": start_a,
                "end": end_a
            },

            "location_b": {
                "sentence_number": first_b["sentence_number"],
                "sentence_number_end": last_b["sentence_number"],
                "start": start_b,
                "end": end_b
            }
        })

    # Rank strongest passages first.
    results.sort(
        key=lambda item: item["similarity_percentage"],
        reverse=True
    )

    return results[:limit]
