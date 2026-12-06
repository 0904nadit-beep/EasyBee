
import asyncio
import math
import re
from collections import Counter

import httpx
from starlette.concurrency import run_in_threadpool

from backend.similarity import compare_documents
from backend.source_providers import (
    DEFAULT_LIMIT,
    MAX_LIMIT,
    MAX_EXTRACT_LENGTH,
    normalize_url,
    search_sources,
    validate_search_input,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_DOCUMENT_CHARS = 1_000_000

DEFAULT_MAX_QUERIES = 3
MAX_QUERIES = 5

DEFAULT_SOURCE_COMPARISONS = 10
MAX_SOURCE_COMPARISONS = 20

MAX_QUERY_CHARS = 220
SEARCH_QUERY_TIMEOUT_SECONDS = 25

QUERY_WINDOW_WORDS = 9
QUERY_WINDOW_STEP = 4
MIN_QUERY_WORDS = 5

# Initial heuristic threshold.
# This is NOT a plagiarism threshold.
MIN_SOURCE_RELEVANCE = 0.12


# Unicode-aware tokenizer supporting English and Bengali.
TOKEN_PATTERN = re.compile(
    r"[^\W_]+(?:['’][^\W_]+)?",
    re.UNICODE
)


# Common words that usually contribute little to
# identifying a distinctive search query.
STOP_WORDS = {
    # English
    "a", "an", "the", "and", "or", "but", "if",
    "is", "are", "was", "were", "be", "been",
    "being", "to", "of", "in", "on", "at",
    "by", "for", "from", "with", "as", "it",
    "its", "this", "that", "these", "those",
    "which", "who", "whom", "what", "when",
    "where", "why", "how", "into", "than",
    "then", "also", "can", "could", "would",
    "should", "may", "might", "will", "has",
    "have", "had", "do", "does", "did",
    "during", "therefore", "however", "because",
    "while", "within", "through", "their", "they",
    "them", "there", "here", "such", "some",
    "most", "many", "more", "less", "very",

    # Bengali
    "এবং", "কিন্তু", "অথবা", "যে", "যা",
    "এই", "সেই", "একটি", "একটা", "হয়", "হয়",
    "করে", "এর", "তার", "থেকে", "জন্য",
    "এতে", "করা", "ছিল", "হবে", "আমি",
    "আমরা", "তারা", "তাদের", "যদি", "তবে",
}


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_document(document_text: str) -> str:
    """Validate uploaded document text."""

    if not isinstance(document_text, str):
        raise ValueError("Document must contain text.")

    document_text = document_text.strip()

    if not document_text:
        raise ValueError("Document cannot be empty.")

    if len(document_text) > MAX_DOCUMENT_CHARS:
        raise ValueError(
            f"Document cannot exceed "
            f"{MAX_DOCUMENT_CHARS} characters."
        )

    return document_text


def validate_query_count(max_queries: int) -> int:

    if isinstance(max_queries, bool) or not isinstance(
        max_queries, int
    ):
        raise ValueError(
            "Query count must be an integer."
        )

    if not 1 <= max_queries <= MAX_QUERIES:
        raise ValueError(
            f"Query count must be between 1 and {MAX_QUERIES}."
        )

    return max_queries


def validate_comparison_limit(limit: int) -> int:

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(
            "Source comparison limit must be an integer."
        )

    if not 1 <= limit <= MAX_SOURCE_COMPARISONS:
        raise ValueError(
            "Source comparison limit must be between "
            f"1 and {MAX_SOURCE_COMPARISONS}."
        )

    return limit


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text: str) -> list[str]:
    """Extract normalized Unicode words."""

    if not isinstance(text, str):
        return []

    return [
        match.group(0).lower()
        for match in TOKEN_PATTERN.finditer(text)
    ]


def informative_tokens(text: str) -> list[str]:
    """Remove common words from a sequence of tokens."""

    return [
        word
        for word in tokenize(text)
        if word not in STOP_WORDS and len(word) > 1
    ]


# ============================================================
# SENTENCE EXTRACTION
# ============================================================

def split_search_sentences(text: str) -> list[str]:
    """
    Split text using common English and Bengali
    sentence endings and line breaks.
    """

    sentences = re.split(
        r"(?<=[.!?।؟])\s+|\r?\n+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ============================================================
# SEARCH QUERY GENERATION
# ============================================================

def truncate_query(
    query: str,
    max_chars: int = MAX_QUERY_CHARS
) -> str:
    """Limit query length without cutting a word in half."""

    query = query.strip()

    if len(query) <= max_chars:
        return query

    shortened = query[:max_chars]

    if " " in shortened:
        shortened = shortened.rsplit(" ", 1)[0]

    return shortened.strip()


def generate_candidate_windows(
    words: list[str],
) -> list[list[str]]:
    """
    Generate overlapping keyword windows.

    Long sentences are divided into shorter, overlapping
    search phrases instead of being submitted in full.
    """

    if len(words) < MIN_QUERY_WORDS:
        return []

    if len(words) <= QUERY_WINDOW_WORDS:
        return [words]

    windows = []

    last_start = len(words) - QUERY_WINDOW_WORDS

    starts = list(
        range(
            0,
            last_start + 1,
            QUERY_WINDOW_STEP
        )
    )

    # Include the end of the sentence when the step
    # does not naturally reach the final window.
    if last_start not in starts:
        starts.append(last_start)

    for start in starts:

        window = words[
            start:start + QUERY_WINDOW_WORDS
        ]

        if len(window) >= MIN_QUERY_WORDS:
            windows.append(window)

    return windows


def generate_search_queries(
    document_text: str,
    max_queries: int = DEFAULT_MAX_QUERIES,
) -> list[str]:
    """
    Generate distinctive keyword queries.

    Improvements over the previous version:
        - Removes common stopwords.
        - Creates shorter overlapping query windows.
        - Gives rarer document terms more weight.
        - Avoids nearly identical queries.
        - Supports English and Bengali tokenization.

    This is a heuristic query generator, not an NLP
    plagiarism detector.
    """

    document_text = validate_document(document_text)

    max_queries = validate_query_count(max_queries)

    sentences = split_search_sentences(document_text)

    sentence_terms = []

    all_terms = []

    # --------------------------------------------------------
    # EXTRACT INFORMATIVE TERMS
    # --------------------------------------------------------

    for sentence in sentences:

        words = informative_tokens(sentence)

        if len(words) < MIN_QUERY_WORDS:
            continue

        sentence_terms.append(words)

        all_terms.extend(words)

    if not all_terms:
        # Fallback for text without useful sentence boundaries.
        words = informative_tokens(document_text)

        if len(words) >= MIN_QUERY_WORDS:
            sentence_terms = [words]
            all_terms = words

    if not all_terms:
        return []

    # --------------------------------------------------------
    # DOCUMENT TERM FREQUENCY
    # --------------------------------------------------------

    frequencies = Counter(all_terms)

    total_terms = len(all_terms)

    # --------------------------------------------------------
    # GENERATE AND SCORE QUERY CANDIDATES
    # --------------------------------------------------------

    candidates = []

    for sentence_index, words in enumerate(sentence_terms):

        windows = generate_candidate_windows(words)

        for window in windows:

            query = truncate_query(
                " ".join(window)
            )

            query_words = informative_tokens(query)

            unique_words = set(query_words)

            if len(unique_words) < MIN_QUERY_WORDS:
                continue

            # Rare terms receive a higher contribution.
            rarity_score = sum(
                math.log(
                    (total_terms + 1) /
                    (frequencies[word] + 1)
                ) + 1
                for word in unique_words
            )

            score = (
                rarity_score /
                math.sqrt(len(unique_words))
            )

            candidates.append({
                "query": query,
                "words": unique_words,
                "score": score,
                "sentence_index": sentence_index,
            })

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # --------------------------------------------------------
    # SELECT DISTINCT QUERIES
    # --------------------------------------------------------

    selected_queries = []

    selected_word_sets = []

    for candidate in candidates:

        if len(selected_queries) >= max_queries:
            break

        current_words = candidate["words"]

        too_similar = False

        for existing_words in selected_word_sets:

            union = current_words | existing_words

            if not union:
                continue

            overlap = (
                len(current_words & existing_words) /
                len(union)
            )

            if overlap >= 0.55:
                too_similar = True
                break

        if too_similar:
            continue

        selected_queries.append(candidate["query"])

        selected_word_sets.append(current_words)

    return selected_queries


# ============================================================
# SOURCE RELEVANCE SCORING
# ============================================================

def calculate_source_relevance(source: dict) -> float:
    """
    Estimate whether a retrieved source is relevant
    to the query that discovered it.

    Title matches receive more weight than body matches.

    This is a search-result filtering heuristic.
    It is NOT a plagiarism or similarity percentage.
    """

    if not isinstance(source, dict):
        return 0.0

    queries = source.get("matched_queries", [])

    if not isinstance(queries, list) or not queries:
        return 0.0

    title = source.get("title", "")

    content = source.get("content", "")

    title_words = set(informative_tokens(title))

    # Bound the amount of source text inspected.
    content_words = set(
        informative_tokens(
            content[:MAX_EXTRACT_LENGTH]
            if isinstance(content, str)
            else ""
        )
    )

    best_score = 0.0

    for query in queries:

        query_words = set(informative_tokens(query))

        if len(query_words) < MIN_QUERY_WORDS:
            continue

        title_overlap = len(
            query_words & title_words
        )

        content_overlap = len(
            query_words & content_words
        )

        title_coverage = (
            title_overlap / len(query_words)
        )

        content_coverage = (
            content_overlap / len(query_words)
        )

        score = (
            0.65 * title_coverage
            + 0.35 * content_coverage
        )

        best_score = max(best_score, score)

    return round(
        min(best_score, 1.0),
        4
    )


# ============================================================
# SOURCE DEDUPLICATION
# ============================================================

def get_source_key(source: dict) -> str:
    """Create a stable key for a discovered source."""

    url = normalize_url(
        source.get("url", "")
    )

    if url:
        return f"url:{url}"

    doi = source.get("doi")

    if isinstance(doi, str) and doi.strip():
        return f"doi:{doi.strip().lower()}"

    provider = source.get(
        "provider",
        source.get("source", "unknown")
    )

    title = source.get("title", "")

    return (
        f"title:{str(provider).lower()}:"
        f"{str(title).strip().lower()}"
    )


def merge_source_results(
    existing: dict,
    incoming: dict,
) -> dict:
    """
    Merge duplicate source records.

    Preserves all queries that discovered the source.
    Prefers the longer usable content when duplicates
    provide different extracts.
    """

    existing_queries = existing.setdefault(
        "matched_queries",
        []
    )

    incoming_queries = incoming.get(
        "matched_queries",
        []
    )

    for query in incoming_queries:

        if query not in existing_queries:
            existing_queries.append(query)

    existing_content = existing.get("content", "")
    incoming_content = incoming.get("content", "")

    if not isinstance(existing_content, str):
        existing_content = ""

    if not isinstance(incoming_content, str):
        incoming_content = ""

    # Prefer a longer usable extract.
    if len(incoming_content.strip()) > len(
        existing_content.strip()
    ):

        for key, value in incoming.items():

            if key != "matched_queries":
                existing[key] = value

    # Merge metadata without discarding existing fields.
    existing_metadata = existing.get("metadata")
    incoming_metadata = incoming.get("metadata")

    if (
        isinstance(existing_metadata, dict)
        and isinstance(incoming_metadata, dict)
    ):
        existing_metadata.update(incoming_metadata)

    return existing


# ============================================================
# SOURCE COMPARISON
# ============================================================

def compare_source(
    document_text: str,
    source: dict,
) -> dict:
    """Compare uploaded document text against one source."""

    source_text = source.get("content", "")

    if not isinstance(source_text, str):
        raise ValueError(
            "Source does not contain readable text."
        )

    source_text = source_text.strip()

    if not source_text:
        raise ValueError(
            "Source does not contain readable text."
        )

    source_text = source_text[:MAX_EXTRACT_LENGTH]

    comparison = compare_documents(
        document_text,
        source_text
    )

    return {
        "provider": source.get(
            "provider",
            source.get("source")
        ),

        "title": source.get("title"),

        "url": source.get("url"),

        "doi": source.get("doi"),

        "published_date": source.get(
            "published_date",
            source.get("date")
        ),

        "content_type": source.get("content_type"),

        "content_length": len(source_text),

        "relevance_score": source.get(
            "relevance_score",
            0.0
        ),

        "matched_queries": source.get(
            "matched_queries",
            []
        ),

        "metadata": source.get("metadata", {}),

        "comparison": comparison,
    }


# ============================================================
# MAIN EXTERNAL PLAGIARISM WORKFLOW
# ============================================================

async def check_external_sources(
    document_text: str,
    max_queries: int = DEFAULT_MAX_QUERIES,
    limit_per_provider: int = DEFAULT_LIMIT,
    max_source_comparisons: int = DEFAULT_SOURCE_COMPARISONS,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """
    Complete external-source discovery and comparison.

    Workflow:
        1. Validate document.
        2. Generate concise keyword queries.
        3. Search registered providers.
        4. Deduplicate discovered sources.
        5. Score source relevance.
        6. Separate relevant text from metadata references.
        7. Compare the strongest candidate sources.
        8. Return source-level evidence.

    No web-wide plagiarism percentage is calculated.
    """

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    document_text = validate_document(document_text)

    max_queries = validate_query_count(max_queries)

    if (
        isinstance(limit_per_provider, bool)
        or not isinstance(limit_per_provider, int)
        or not 1 <= limit_per_provider <= MAX_LIMIT
    ):
        raise ValueError(
            f"Provider result limit must be between 1 and {MAX_LIMIT}."
        )

    max_source_comparisons = validate_comparison_limit(
        max_source_comparisons
    )

    # --------------------------------------------------------
    # QUERY GENERATION
    # --------------------------------------------------------

    queries = generate_search_queries(
        document_text,
        max_queries=max_queries
    )

    if not queries:
        raise ValueError(
            "Could not generate meaningful search queries "
            "from this document."
        )

    # --------------------------------------------------------
    # EXTERNAL SEARCH
    # --------------------------------------------------------

    discovered_sources = {}

    providers_checked = []

    provider_errors = []

    successful_queries = []

    for query in queries:

        try:

            search_result = await asyncio.wait_for(
                search_sources(
                    query,
                    limit_per_provider=limit_per_provider,
                    client=client
                ),
                timeout=SEARCH_QUERY_TIMEOUT_SECONDS,
            )

            if not isinstance(search_result, dict):
                continue

            successful_queries.append(query)

            for provider in search_result.get(
                "providers_checked",
                []
            ):

                if provider not in providers_checked:
                    providers_checked.append(provider)

            for error in search_result.get(
                "provider_errors",
                []
            ):

                if isinstance(error, dict):

                    error_record = dict(error)
                    error_record["query"] = query

                    provider_errors.append(error_record)

            results = search_result.get("results")

            if not isinstance(results, list):

                comparable = search_result.get(
                    "comparable_results",
                    []
                )

                references = search_result.get(
                    "reference_results",
                    []
                )

                results = comparable + references

            for source in results:

                if not isinstance(source, dict):
                    continue

                source = dict(source)

                source["matched_queries"] = [query]

                source_key = get_source_key(source)

                if source_key in discovered_sources:

                    discovered_sources[source_key] = (
                        merge_source_results(
                            discovered_sources[source_key],
                            source
                        )
                    )

                else:

                    discovered_sources[source_key] = source

        except Exception as error:

            provider_errors.append({
                "provider": "search_manager",
                "error": type(error).__name__,
                "query": query,
            })

    all_sources = list(discovered_sources.values())

    # --------------------------------------------------------
    # RELEVANCE SCORING
    # --------------------------------------------------------

    for source in all_sources:

        source["relevance_score"] = (
            calculate_source_relevance(source)
        )

    all_sources.sort(
        key=lambda source: source["relevance_score"],
        reverse=True
    )

    # --------------------------------------------------------
    # CLASSIFY SOURCES
    # --------------------------------------------------------

    candidate_text_sources = []

    comparable_sources = []

    reference_results = []

    filtered_sources = []

    for source in all_sources:

        content = source.get("content", "")

        has_content = (
            isinstance(content, str)
            and bool(content.strip())
        )

        if not has_content:
            # Keep metadata-only sources as references.
            reference_results.append(source)
            continue

        candidate_text_sources.append(source)

        if (
            source["relevance_score"]
            >= MIN_SOURCE_RELEVANCE
        ):
            comparable_sources.append(source)

        else:
            filtered_sources.append(source)

    # --------------------------------------------------------
    # COMPARE THE MOST RELEVANT SOURCES FIRST
    # --------------------------------------------------------

    sources_to_compare = comparable_sources[
        :max_source_comparisons
    ]

    uncompared_sources = comparable_sources[
        max_source_comparisons:
    ]

    source_comparisons = []

    skipped_sources = []

    for source in sources_to_compare:

        try:

            comparison = await run_in_threadpool(
                compare_source,
                document_text,
                source
            )

            source_comparisons.append(comparison)

        except (ValueError, TypeError) as error:

            skipped_sources.append({
                "title": source.get("title"),
                "url": source.get("url"),
                "provider": source.get(
                    "provider",
                    source.get("source")
                ),
                "reason": type(error).__name__,
            })

    # --------------------------------------------------------
    # FINAL RESPONSE
    # --------------------------------------------------------

    def source_summary(source: dict) -> dict:

        return {
            "provider": source.get(
                "provider",
                source.get("source")
            ),

            "title": source.get("title"),

            "url": source.get("url"),

            "doi": source.get("doi"),

            "published_date": source.get(
                "published_date",
                source.get("date")
            ),

            "content_type": source.get("content_type"),

            "relevance_score": source.get(
                "relevance_score",
                0.0
            ),

            "matched_queries": source.get(
                "matched_queries",
                []
            ),

            "metadata": source.get("metadata", {}),
        }

    return {
        "status": "completed",

        "queries": queries,

        "successful_queries": successful_queries,

        "query_count": len(queries),

        "providers_checked": providers_checked,

        "source_count": len(all_sources),

        # All sources that contained retrievable text.
        "candidate_text_source_count": len(
            candidate_text_sources
        ),

        # Text sources that passed the relevance heuristic.
        "comparable_source_count": len(
            comparable_sources
        ),

        "compared_source_count": len(
            source_comparisons
        ),

        "reference_only_count": len(
            reference_results
        ),

        "filtered_source_count": len(
            filtered_sources
        ),

        "uncompared_source_count": len(
            uncompared_sources
        ),

        "skipped_source_count": len(
            skipped_sources
        ),

        "source_comparisons": source_comparisons,

        "reference_results": [
            source_summary(source)
            for source in reference_results
        ],

        "filtered_sources": [
            source_summary(source)
            for source in filtered_sources
        ],

        "uncompared_sources": [
            source_summary(source)
            for source in uncompared_sources
        ],

        "skipped_sources": skipped_sources,

        "provider_errors": provider_errors,

        "privacy_notice": (
            "Short keyword queries derived from your document "
            "are sent to external search providers. Do not "
            "submit confidential material unless you are "
            "comfortable sharing those keywords."
        ),

        "notice": (
            "Each similarity result compares your document "
            "against one retrieved source. These results do "
            "not represent a complete web-wide plagiarism "
            "score. Retrieved sources may contain partial text, "
            "abstracts or excerpts. Relevance scores are "
            "heuristic search filters, not plagiarism scores. "
            "Matching passages require human review."
        ),
    }
