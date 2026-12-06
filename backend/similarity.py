
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.matching import find_matching_passages
from backend.phrase_matching import find_matching_phrases


def calculate_score(vectorizer, text_a, text_b):
    """
    Convert two documents into TF-IDF vectors
    and calculate their cosine similarity.
    """

    try:
        matrix = vectorizer.fit_transform([text_a, text_b])

        score = cosine_similarity(
            matrix[0:1],
            matrix[1:2]
        )[0][0]

        return float(score), matrix

    except ValueError:
        return None, None


def compare_documents(text_a: str, text_b: str) -> dict:
    """
    Compare two documents using:

    1. Word-based TF-IDF
    2. Character-based TF-IDF
    3. Cosine similarity
    4. Sentence-level passage matching
    5. Exact phrase-level matching

    Phrase matches are reported separately and do not
    affect the overall similarity score.
    """

    # -----------------------------------
    # 1. INPUT VALIDATION
    # -----------------------------------

    if not isinstance(text_a, str) or not isinstance(text_b, str):
        raise ValueError("Both documents must contain text.")

    text_a = text_a.strip()
    text_b = text_b.strip()

    if not text_a or not text_b:
        raise ValueError("Both documents must contain readable text.")

    # -----------------------------------
    # 2. WORD-BASED SIMILARITY
    # -----------------------------------

    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b"
    )

    word_score, word_matrix = calculate_score(
        word_vectorizer,
        text_a,
        text_b
    )

    # -----------------------------------
    # 3. CHARACTER-BASED SIMILARITY
    # -----------------------------------

    character_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=30000,
        sublinear_tf=True
    )

    character_score, _ = calculate_score(
        character_vectorizer,
        text_a,
        text_b
    )

    if word_score is None and character_score is None:
        raise ValueError(
            "Not enough recognizable text to compare these documents."
        )

    # -----------------------------------
    # 4. COMBINED SIMILARITY SCORE
    # -----------------------------------

    if word_score is not None and character_score is not None:

        final_score = (
            word_score * 0.80 +
            character_score * 0.20
        )

    elif word_score is not None:
        final_score = word_score

    else:
        final_score = character_score

    # -----------------------------------
    # 5. COMMON WORDS AND PHRASES
    # -----------------------------------

    common_terms = []

    if word_score is not None:

        feature_names = word_vectorizer.get_feature_names_out()

        vector_a = word_matrix[0].toarray()[0]
        vector_b = word_matrix[1].toarray()[0]

        for index, term in enumerate(feature_names):

            if vector_a[index] > 0 and vector_b[index] > 0:

                common_terms.append({
                    "term": term,
                    "importance": round(
                        float(min(vector_a[index], vector_b[index])),
                        4
                    )
                })

        common_terms.sort(
            key=lambda item: item["importance"],
            reverse=True
        )

    # -----------------------------------
    # 6. SENTENCE-LEVEL PASSAGE MATCHING
    # -----------------------------------

    matching_passages = find_matching_passages(
        text_a,
        text_b,
        threshold=0.55,
        limit=20
    )

    # -----------------------------------
    # 7. PHRASE-LEVEL MATCHING
    # -----------------------------------

    matching_phrases = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30,
        limit=50
    )

    # Count distinct matching phrases.
    unique_matching_phrases = {
        item["phrase"] for item in matching_phrases
    }

    # -----------------------------------
    # 8. FINAL RESPONSE
    # -----------------------------------

    return {
        "similarity_percentage": round(
            final_score * 100, 2
        ),

        "word_similarity_percentage": (
            round(word_score * 100, 2)
            if word_score is not None else None
        ),

        "character_similarity_percentage": (
            round(character_score * 100, 2)
            if character_score is not None else None
        ),

        "common_terms": common_terms[:20],

        "matching_passages": matching_passages,

        "matching_passages_count": len(matching_passages),

        "matching_phrases": matching_phrases,

        "matching_phrases_count": len(matching_phrases),

        "unique_matching_phrases_count": len(
            unique_matching_phrases
        ),

        "methods": [
            "TF-IDF word analysis",
            "TF-IDF character n-gram analysis",
            "Cosine similarity",
            "Sentence-level passage matching",
            "Exact phrase-level matching"
        ],

        "notice": (
            "Similarity is not proof of plagiarism. "
            "Common phrases, quotations and shared topics "
            "can increase similarity. Matching passages "
            "and phrases require human review. "
            "Phrase matches are not included in the overall "
            "similarity score."
        )
    }
