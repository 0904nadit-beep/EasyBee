
from backend.phrase_matching import (
    find_matching_phrases,
    tokenize_with_offsets
)


def test_detects_exact_matching_phrase():
    a = "The quick brown fox jumps over the lazy dog today."
    b = "The quick brown fox jumps over the lazy dog again."

    matches = find_matching_phrases(a, b)

    assert len(matches) > 0


def test_detects_phrase_inside_longer_sentence():
    a = (
        "A completely different introduction. "
        "The quick brown fox jumps over the lazy dog today. "
        "A different conclusion."
    )

    b = (
        "Researchers discovered that the quick brown fox "
        "jumps over the lazy dog during the experiment."
    )

    matches = find_matching_phrases(a, b)

    assert len(matches) > 0


def test_matching_is_case_insensitive():
    a = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG."
    b = "The quick brown fox jumps over the lazy dog."

    assert find_matching_phrases(a, b)


def test_punctuation_does_not_prevent_matching():
    a = "The quick, brown fox jumps over the lazy dog."
    b = "The quick brown fox jumps over the lazy dog."

    assert find_matching_phrases(a, b)


def test_unrelated_text_has_no_matches():
    a = "Astronomy explores distant galaxies and stars."
    b = "Cooking requires fresh vegetables and spices."

    assert find_matching_phrases(a, b) == []


def test_bengali_phrase_matching():
    a = "বাংলাদেশ একটি স্বাধীন দেশ যার রাজধানী ঢাকা শহর।"
    b = "বাংলাদেশ একটি স্বাধীন দেশ যার রাজধানী ঢাকা শহর।"

    assert find_matching_phrases(a, b)


def test_locations_are_preserved():
    a = "Introduction. The quick brown fox jumps over the lazy dog."
    b = "The quick brown fox jumps over the lazy dog."

    matches = find_matching_phrases(a, b)

    assert matches

    match = matches[0]

    assert a[match["location_a"]["start"]:match["location_a"]["end"]] == match["text_a"]
    assert b[match["location_b"]["start"]:match["location_b"]["end"]] == match["text_b"]


def test_invalid_phrase_limits_are_rejected():
    try:
        find_matching_phrases("Some text here.", "Some text here.", min_words=0)
        assert False
    except ValueError:
        pass


def test_tokenizer_preserves_positions():
    text = "Hello, বাংলাদেশ!"
    tokens = tokenize_with_offsets(text)

    assert text[tokens[0]["start"]:tokens[0]["end"]] == "Hello"
    assert text[tokens[1]["start"]:tokens[1]["end"]] == "বাংলাদেশ"




from backend.phrase_matching import find_matching_phrases


def test_repeated_phrase_occurrences_are_bounded():
    phrase = (
        "artificial intelligence transforms modern "
        "education through adaptive learning systems"
    )

    text_a = "\n".join([phrase] * 60)
    text_b = "\n".join([phrase] * 60)

    results = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30,
        limit=50
    )

    assert len(results) <= 50
    assert len(results) > 0

    for result in results:
        assert (
            text_a[
                result["location_a"]["start"]:
                result["location_a"]["end"]
            ] == result["text_a"]
        )

        assert (
            text_b[
                result["location_b"]["start"]:
                result["location_b"]["end"]
            ] == result["text_b"]
        )


def test_matching_phrases_with_unequal_occurrences():
    phrase = (
        "artificial intelligence transforms modern "
        "education through adaptive learning systems"
    )

    text_a = phrase + "\n" + phrase
    text_b = "Introduction to the topic.\n" + phrase

    results = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30
    )

    assert len(results) > 0


def test_matching_phrases_in_reordered_documents():
    phrase_a = (
        "artificial intelligence transforms modern "
        "education through adaptive learning systems"
    )

    phrase_b = (
        "renewable energy provides sustainable power "
        "through solar panels and wind turbines"
    )

    text_a = phrase_a + "\n" + phrase_b
    text_b = phrase_b + "\n" + phrase_a

    results = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30
    )

    matched_phrases = {
        result["phrase"] for result in results
    }

    assert phrase_a in matched_phrases
    assert phrase_b in matched_phrases



from backend.phrase_matching import find_matching_phrases


def test_repeated_phrase_occurrences_are_bounded():
    phrase = (
        "artificial intelligence transforms modern "
        "education through adaptive learning systems"
    )

    text_a = "\n".join([phrase] * 60)
    text_b = "\n".join([phrase] * 60)

    results = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30,
        limit=50
    )

    assert len(results) <= 50
    assert len(results) > 0

    for result in results:
        assert (
            text_a[
                result["location_a"]["start"]:
                result["location_a"]["end"]
            ] == result["text_a"]
        )

        assert (
            text_b[
                result["location_b"]["start"]:
                result["location_b"]["end"]
            ] == result["text_b"]
        )


def test_matching_phrases_with_unequal_occurrences():
    phrase = (
        "artificial intelligence transforms modern "
        "education through adaptive learning systems"
    )

    text_a = phrase + "\n" + phrase
    text_b = "Introduction to the topic.\n" + phrase

    results = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30
    )

    assert len(results) > 0


def test_matching_phrases_in_reordered_documents():
    phrase_a = (
        "artificial intelligence transforms modern "
        "education through adaptive learning systems"
    )

    phrase_b = (
        "renewable energy provides sustainable power "
        "through solar panels and wind turbines"
    )

    text_a = phrase_a + "\n" + phrase_b
    text_b = phrase_b + "\n" + phrase_a

    results = find_matching_phrases(
        text_a,
        text_b,
        min_words=5,
        max_words=30
    )

    matched_phrases = {
        result["phrase"] for result in results
    }

    assert phrase_a in matched_phrases
    assert phrase_b in matched_phrases
