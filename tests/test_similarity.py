
import pytest

from backend.similarity import compare_documents


# ============================================================
# BASIC DOCUMENT SIMILARITY
# ============================================================

def test_identical_documents():
    text = (
        "Artificial intelligence is transforming education. "
        "Students use technology to improve their learning."
    )

    result = compare_documents(text, text)

    assert result["similarity_percentage"] > 95


def test_unrelated_documents():
    text_a = (
        "Artificial intelligence helps students "
        "learn using modern educational technology."
    )

    text_b = (
        "The ocean contains many species of fish, "
        "coral reefs and marine organisms."
    )

    result = compare_documents(text_a, text_b)

    assert result["similarity_percentage"] < 30


def test_partially_copied_document():
    shared = (
        "Artificial intelligence is transforming education. "
        "Students use technology to improve their learning."
    )

    text_a = shared + (
        " Modern classrooms use digital learning platforms."
    )

    text_b = shared + (
        " Teachers also use interactive educational tools."
    )

    result = compare_documents(text_a, text_b)

    assert result["similarity_percentage"] > 30


def test_bengali_documents():
    text_a = (
        "কৃত্রিম বুদ্ধিমত্তা শিক্ষার ক্ষেত্রে নতুন সম্ভাবনা তৈরি করছে। "
        "শিক্ষার্থীরা প্রযুক্তির মাধ্যমে নতুন বিষয় শিখছে।"
    )

    text_b = (
        "কৃত্রিম বুদ্ধিমত্তা শিক্ষার ক্ষেত্রে নতুন সম্ভাবনা তৈরি করছে। "
        "শিক্ষার্থীরা প্রযুক্তির মাধ্যমে নতুন বিষয় শিখছে।"
    )

    result = compare_documents(text_a, text_b)

    assert result["similarity_percentage"] > 95


def test_empty_document_rejected():
    with pytest.raises(ValueError):
        compare_documents("", "Some readable text")


def test_result_contains_required_fields():
    result = compare_documents(
        "Technology is changing education.",
        "Technology is changing modern education."
    )

    assert "similarity_percentage" in result
    assert "word_similarity_percentage" in result
    assert "character_similarity_percentage" in result
    assert "common_terms" in result
    assert "methods" in result


# ============================================================
# MATCHING PASSAGES
# ============================================================

def test_matching_passages_detected():
    from backend.matching import find_matching_passages

    shared = (
        "Artificial intelligence is transforming education "
        "by helping students improve their learning."
    )

    text_a = shared + (
        " Schools are adopting modern digital classrooms."
    )

    text_b = shared + (
        " Teachers are exploring new teaching methods."
    )

    matches = find_matching_passages(text_a, text_b)

    assert len(matches) >= 1
    assert matches[0]["similarity_percentage"] > 55


def test_bengali_matching_passages():
    from backend.matching import find_matching_passages

    sentence = (
        "কৃত্রিম বুদ্ধিমত্তা শিক্ষার্থীদের "
        "শিক্ষার নতুন সুযোগ তৈরি করছে।"
    )

    matches = find_matching_passages(sentence, sentence)

    assert len(matches) >= 1


def test_matching_passages_include_locations():
    from backend.matching import find_matching_passages

    sentence = (
        "Artificial intelligence is transforming education "
        "by helping students improve their learning."
    )

    text_a = "Introduction. " + sentence
    text_b = "Background. " + sentence

    matches = find_matching_passages(text_a, text_b)

    assert len(matches) >= 1

    match = matches[0]

    assert match["location_a"]["start"] == text_a.index(sentence)
    assert match["location_b"]["start"] == text_b.index(sentence)

    assert text_a[
        match["location_a"]["start"]:match["location_a"]["end"]
    ] == sentence


def test_bengali_matching_locations():
    from backend.matching import find_matching_passages

    sentence = (
        "কৃত্রিম বুদ্ধিমত্তা শিক্ষার্থীদের "
        "শিক্ষার নতুন সুযোগ তৈরি করছে।"
    )

    text_a = "ভূমিকা। " + sentence
    text_b = "পরিচিতি। " + sentence

    matches = find_matching_passages(text_a, text_b)

    assert len(matches) >= 1

    match = matches[0]

    assert text_a[
        match["location_a"]["start"]:match["location_a"]["end"]
    ] == sentence

    assert text_b[
        match["location_b"]["start"]:match["location_b"]["end"]
    ] == sentence


def test_repeated_sentence_does_not_create_duplicate_matches():
    from backend.matching import find_matching_passages

    sentence = (
        "Artificial intelligence is transforming education "
        "by helping students improve their learning."
    )

    text_a = sentence
    text_b = sentence + " " + sentence

    matches = find_matching_passages(text_a, text_b)

    total_sentence_matches = sum(
        item["sentence_matches"] for item in matches
    )

    assert total_sentence_matches == 1


def test_consecutive_matches_are_grouped():
    from backend.matching import find_matching_passages

    sentence_one = (
        "Artificial intelligence is transforming modern education."
    )

    sentence_two = (
        "Digital learning platforms provide students with "
        "additional educational opportunities."
    )

    text_a = sentence_one + " " + sentence_two
    text_b = sentence_one + " " + sentence_two

    matches = find_matching_passages(text_a, text_b)

    assert len(matches) == 1
    assert matches[0]["sentence_matches"] == 2
    assert matches[0]["text_a"] == text_a
    assert matches[0]["text_b"] == text_b


def test_optimal_assignment_beats_greedy_matching():
    import numpy as np

    from backend.matching import select_optimal_matches

    similarities = np.array([
        [0.90, 0.80],
        [0.85, 0.10]
    ])

    matches = select_optimal_matches(
        similarities,
        threshold=0.55
    )

    pairs = {
        (match["index_a"], match["index_b"])
        for match in matches
    }

    assert pairs == {
        (0, 1),
        (1, 0)
    }


# ============================================================
# SENTENCE SPLITTING AND TEXT LOCATIONS
# ============================================================

def test_abbreviations_do_not_split_sentences():
    from backend.matching import split_sentences_with_offsets

    text = (
        "Dr. Rahman studies artificial intelligence "
        "and modern education. The results are promising."
    )

    sentences = split_sentences_with_offsets(text)

    assert len(sentences) == 2
    assert sentences[0]["text"].startswith("Dr. Rahman")
    assert sentences[1]["text"] == "The results are promising."


def test_decimal_numbers_do_not_split_sentences():
    from backend.matching import split_sentences_with_offsets

    text = (
        "The measured value was 3.14 units in the experiment. "
        "The next measurement was different."
    )

    sentences = split_sentences_with_offsets(text)

    assert len(sentences) == 2
    assert "3.14" in sentences[0]["text"]


def test_bengali_sentence_boundaries():
    from backend.matching import split_sentences_with_offsets

    text = (
        "বাংলাদেশ একটি সুন্দর দেশ। "
        "এখানে অনেক মানুষ বসবাস করে।"
    )

    sentences = split_sentences_with_offsets(text)

    assert len(sentences) == 2
    assert sentences[0]["text"].endswith("।")
    assert sentences[1]["text"].endswith("।")


def test_sentence_offsets_remain_exact():
    from backend.matching import split_sentences_with_offsets

    text = (
        "Introduction. "
        "Artificial intelligence is transforming modern education."
    )

    sentences = split_sentences_with_offsets(text)

    for sentence in sentences:
        assert (
            text[sentence["start"]:sentence["end"]]
            == sentence["text"]
        )


def test_short_sentences_are_ignored_by_passage_matcher():
    from backend.matching import split_sentences_with_offsets

    text = (
        "OK. "
        "Artificial intelligence is changing modern education."
    )

    sentences = split_sentences_with_offsets(text)

    assert len(sentences) == 1
    assert sentences[0]["text"] == (
        "Artificial intelligence is changing modern education."
    )


# ============================================================
# PROCESSING LIMITS
# ============================================================

def test_oversized_document_is_rejected():
    from backend.matching import (
        find_matching_passages,
        MAX_SENTENCES_PER_DOCUMENT
    )

    sentence = "This is a sufficiently long test sentence."

    oversized_text = " ".join(
        [sentence] * (MAX_SENTENCES_PER_DOCUMENT + 1)
    )

    normal_text = (
        "Artificial intelligence is changing modern education."
    )

    with pytest.raises(ValueError, match="exceeds the limit"):
        find_matching_passages(oversized_text, normal_text)


# ============================================================
# PARAGRAPH ORDER AND MULTILINGUAL SUPPORT
# ============================================================

def test_reordered_paragraphs_are_still_matched():
    from backend.matching import find_matching_passages

    paragraph_a = (
        "Artificial intelligence is transforming modern education. "
        "Students can use digital tools to explore difficult subjects."
    )

    paragraph_b = (
        "Renewable energy can reduce dependence on fossil fuels. "
        "Solar panels are becoming more affordable around the world."
    )

    paragraph_c = (
        "Regular exercise supports physical and mental wellbeing. "
        "Daily activity can improve concentration and energy."
    )

    document_a = f"{paragraph_a}\n{paragraph_b}\n{paragraph_c}"
    document_b = f"{paragraph_c}\n{paragraph_a}\n{paragraph_b}"

    matches = find_matching_passages(document_a, document_b)

    matched_pairs = {
        (item["text_a"], item["text_b"])
        for item in matches
    }

    assert (paragraph_a, paragraph_a) in matched_pairs
    assert (paragraph_b, paragraph_b) in matched_pairs
    assert (paragraph_c, paragraph_c) in matched_pairs


def test_mixed_bengali_english_passages_are_matched():
    from backend.matching import find_matching_passages

    shared = (
        "Technology is changing education. "
        "শিক্ষার্থীরা এখন ডিজিটাল মাধ্যমে নতুন বিষয় শিখতে পারে।"
    )

    document_a = shared + " Teachers can use modern tools in classrooms."
    document_b = shared + " Technology also supports communication."

    matches = find_matching_passages(document_a, document_b)

    assert any(
        "শিক্ষার্থীরা এখন ডিজিটাল মাধ্যমে" in item["text_a"]
        for item in matches
    )


# ============================================================
# PARAPHRASE AND SIMILARITY BEHAVIOUR
# ============================================================

def test_paraphrased_text_scores_lower_than_exact_copy():
    original = (
        "Regular exercise improves physical health and mental wellbeing."
    )

    paraphrased = (
        "Frequent physical activity benefits the body "
        "and supports psychological wellness."
    )

    exact_score = compare_documents(
        original, original
    )["similarity_percentage"]

    paraphrased_score = compare_documents(
        original, paraphrased
    )["similarity_percentage"]

    assert exact_score > paraphrased_score


def test_similarity_result_includes_plagiarism_warning():
    result = compare_documents(
        "Artificial intelligence is changing modern education.",
        "Artificial intelligence is changing modern education."
    )

    assert "not proof of plagiarism" in result["notice"].lower()


# ============================================================
# FALSE-POSITIVE RESISTANCE
# ============================================================

def test_common_academic_phrases_do_not_create_strong_similarity():
    document_a = (
        "In conclusion, education plays an important role in society. "
        "Furthermore, students should develop critical thinking skills. "
        "There are many factors that influence academic performance."
    )

    document_b = (
        "In conclusion, environmental protection is important for society. "
        "Furthermore, governments should develop better policies. "
        "There are many factors that influence climate change."
    )

    result = compare_documents(document_a, document_b)

    assert result["similarity_percentage"] < 80


def test_shared_facts_are_not_automatically_called_plagiarism():
    document_a = (
        "Water boils at 100 degrees Celsius at standard atmospheric pressure. "
        "The Earth revolves around the Sun once approximately every year."
    )

    document_b = (
        "At normal atmospheric pressure, water reaches its boiling point "
        "at 100 degrees Celsius. "
        "Earth completes one orbit around the Sun in about one year."
    )

    result = compare_documents(document_a, document_b)

    assert "not proof of plagiarism" in result["notice"].lower()


def test_short_common_fragments_do_not_become_passage_matches():
    from backend.matching import find_matching_passages

    document_a = (
        "Artificial intelligence is transforming modern education. "
        "Students can explore complex scientific concepts."
    )

    document_b = (
        "Modern education requires good teachers. "
        "Students can explore many opportunities."
    )

    matches = find_matching_passages(document_a, document_b)

    assert all(
        item["similarity_percentage"] < 90
        for item in matches
    )


def test_same_topic_does_not_automatically_mean_identical_text():
    document_a = (
        "Solar energy converts sunlight into electricity through "
        "photovoltaic cells. It can reduce dependence on fossil fuels."
    )

    document_b = (
        "Wind turbines generate electrical power using moving air. "
        "Wind farms can provide renewable electricity to communities."
    )

    result = compare_documents(document_a, document_b)

    assert result["similarity_percentage"] < 80


def test_matching_passages_do_not_claim_plagiarism():
    from backend.matching import find_matching_passages

    shared = (
        "Renewable energy can reduce dependence on fossil fuels "
        "and support environmental sustainability."
    )

    matches = find_matching_passages(shared, shared)

    assert matches
    assert "similarity_percentage" in matches[0]
    assert "text_a" in matches[0]
    assert "text_b" in matches[0]


# ============================================================
# EXACT QUOTATION DETECTION
# ============================================================

def test_exact_quotation_is_detected_as_textual_overlap():
    from backend.matching import find_matching_passages

    quotation = (
        "Education is the most powerful weapon which you can use "
        "to change the world."
    )

    document_a = (
        "The author included an important quotation.\n"
        + quotation
    )

    document_b = (
        "A famous statement about education says:\n"
        + quotation
    )

    matches = find_matching_passages(document_a, document_b)

    assert any(
        item["similarity_percentage"] >= 90
        for item in matches
    )
