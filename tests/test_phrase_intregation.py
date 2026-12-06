
from backend.similarity import compare_documents


def test_similarity_result_includes_phrase_matches():
    text_a = (
        "The quick brown fox jumps over the lazy dog today. "
        "This is another completely different sentence."
    )

    text_b = (
        "Researchers observed that the quick brown fox "
        "jumps over the lazy dog during their experiment."
    )

    result = compare_documents(text_a, text_b)

    assert "matching_phrases" in result
    assert "matching_phrases_count" in result
    assert "unique_matching_phrases_count" in result
    assert len(result["matching_phrases"]) > 0


def test_phrase_results_include_original_locations():
    text_a = "Introduction. The quick brown fox jumps over the lazy dog."
    text_b = "The quick brown fox jumps over the lazy dog."

    result = compare_documents(text_a, text_b)

    matches = result["matching_phrases"]

    assert matches

    match = matches[0]

    assert text_a[
        match["location_a"]["start"]:match["location_a"]["end"]
    ] == match["text_a"]

    assert text_b[
        match["location_b"]["start"]:match["location_b"]["end"]
    ] == match["text_b"]


def test_phrase_matching_supports_bengali():
    text_a = "বাংলাদেশ একটি স্বাধীন দেশ যার রাজধানী ঢাকা শহর।"
    text_b = "বাংলাদেশ একটি স্বাধীন দেশ যার রাজধানী ঢাকা শহর।"

    result = compare_documents(text_a, text_b)

    assert result["matching_phrases"]


def test_phrase_matches_are_not_included_in_similarity_score():
    text_a = "The quick brown fox jumps over the lazy dog."
    text_b = "The quick brown fox jumps over the lazy dog."

    result = compare_documents(text_a, text_b)

    assert result["similarity_percentage"] == 100.0
    assert result["matching_phrases"]


def test_phrase_matching_method_is_reported():
    result = compare_documents(
        "The quick brown fox jumps over the lazy dog.",
        "A completely different sentence about astronomy."
    )

    assert "Exact phrase-level matching" in result["methods"]
