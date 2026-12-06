
import asyncio

from backend import external_plagiarism


SAMPLE_DOCUMENT = (
    "Mitochondria produce adenosine triphosphate through "
    "oxidative phosphorylation in eukaryotic cells. "
    "Chloroplasts capture sunlight and convert light energy "
    "into chemical energy during photosynthesis."
)


def test_query_generation_returns_distinct_queries():

    queries = external_plagiarism.generate_search_queries(
        SAMPLE_DOCUMENT,
        max_queries=2
    )

    assert len(queries) == 2

    assert queries[0] != queries[1]

    assert all(
        len(query) <= external_plagiarism.MAX_QUERY_CHARS
        for query in queries
    )


def test_empty_document_is_rejected():

    try:
        external_plagiarism.generate_search_queries("")

        assert False, "Expected ValueError"

    except ValueError:
        pass


def test_invalid_query_limit_is_rejected():

    try:
        external_plagiarism.generate_search_queries(
            SAMPLE_DOCUMENT,
            max_queries=True
        )

        assert False, "Expected ValueError"

    except ValueError:
        pass


def test_external_search_separates_comparable_and_reference_sources(
    monkeypatch
):

    async def fake_search_sources(
        query,
        limit_per_provider,
        client=None
    ):

        return {
            "providers_checked": [
                "wikipedia",
                "crossref"
            ],

            "results": [
                {
                    "provider": "wikipedia",
                    "title": "Mitochondria",
                    "url": "https://example.com/mitochondria",
                    "content": (
                        "Mitochondria produce ATP through "
                        "oxidative phosphorylation."
                    ),
                    "content_type": "encyclopedia_extract",
                    "metadata": {},
                },

                {
                    "provider": "crossref",
                    "title": "Research paper",
                    "url": "https://doi.org/10.1234/example",
                    "content": "",
                    "content_type": "metadata_only",
                    "metadata": {},
                },
            ],

            "provider_errors": [],
        }

    def fake_compare_documents(text_a, text_b):

        return {
            "similarity_percentage": 42.0,
            "matching_passages": [],
            "matching_passages_count": 1,
            "matching_phrases": [],
            "matching_phrases_count": 2,
            "unique_matching_phrases_count": 2,
        }

    monkeypatch.setattr(
        external_plagiarism,
        "search_sources",
        fake_search_sources
    )

    monkeypatch.setattr(
        external_plagiarism,
        "compare_documents",
        fake_compare_documents
    )

    async def run_test():

        return await external_plagiarism.check_external_sources(
            SAMPLE_DOCUMENT,
            max_queries=2
        )

    result = asyncio.run(run_test())

    # Duplicate sources returned for multiple queries
    # should only be counted once.
    assert result["source_count"] == 2

    assert result["comparable_source_count"] == 1

    assert result["compared_source_count"] == 1

    assert result["reference_only_count"] == 1

    assert len(result["source_comparisons"]) == 1

    assert (
        result["source_comparisons"][0]
        ["comparison"]["similarity_percentage"]
        == 42.0
    )

    assert len(result["reference_results"]) == 1


def test_source_keys_deduplicate_normalized_urls():

    source_a = {
        "provider": "wikipedia",
        "title": "Test",
        "url": "https://example.com/page/"
    }

    source_b = {
        "provider": "crossref",
        "title": "Another title",
        "url": "https://EXAMPLE.com/page"
    }

    key_a = external_plagiarism.get_source_key(source_a)

    key_b = external_plagiarism.get_source_key(source_b)

    assert key_a == key_b




def test_generated_queries_are_compact_keyword_phrases():

    queries = external_plagiarism.generate_search_queries(
        SAMPLE_DOCUMENT,
        max_queries=3
    )

    assert queries

    for query in queries:

        words = external_plagiarism.informative_tokens(query)

        assert len(words) >= external_plagiarism.MIN_QUERY_WORDS

        assert len(words) <= external_plagiarism.QUERY_WINDOW_WORDS

        assert not any(
            word in external_plagiarism.STOP_WORDS
            for word in words
        )


def test_relevance_ranks_related_source_higher():

    query = (
        "mitochondria ancient bacteria "
        "eukaryotic cells oxidative phosphorylation"
    )

    relevant_source = {
        "title": (
            "Mitochondria and their ancient bacterial origins"
        ),
        "content": (
            "Mitochondria originated from ancient bacteria "
            "and are important structures in eukaryotic cells."
        ),
        "matched_queries": [query],
    }

    irrelevant_source = {
        "title": "Pregnancy and prenatal development",
        "content": (
            "Pregnancy involves fetal development "
            "and changes in maternal health."
        ),
        "matched_queries": [query],
    }

    relevant_score = (
        external_plagiarism.calculate_source_relevance(
            relevant_source
        )
    )

    irrelevant_score = (
        external_plagiarism.calculate_source_relevance(
            irrelevant_source
        )
    )

    assert relevant_score > irrelevant_score


def test_low_relevance_sources_are_not_compared(monkeypatch):

    async def fake_search_sources(
        query,
        limit_per_provider,
        client=None
    ):

        return {
            "providers_checked": ["wikipedia"],

            "results": [
                {
                    "provider": "wikipedia",
                    "title": "Mitochondria",
                    "url": "https://example.com/mitochondria",
                    "content": (
                        "Mitochondria are structures in "
                        "eukaryotic cells involved in ATP production."
                    ),
                    "content_type": "encyclopedia_extract",
                    "metadata": {},
                },
                {
                    "provider": "wikipedia",
                    "title": "Pregnancy",
                    "url": "https://example.com/pregnancy",
                    "content": (
                        "Pregnancy involves fetal development "
                        "and maternal physiological changes."
                    ),
                    "content_type": "encyclopedia_extract",
                    "metadata": {},
                },
            ],

            "provider_errors": [],
        }

    def fake_compare_documents(text_a, text_b):

        return {
            "similarity_percentage": 10.0,
            "matching_passages": [],
            "matching_passages_count": 0,
            "matching_phrases": [],
            "matching_phrases_count": 0,
        }

    monkeypatch.setattr(
        external_plagiarism,
        "search_sources",
        fake_search_sources
    )

    monkeypatch.setattr(
        external_plagiarism,
        "compare_documents",
        fake_compare_documents
    )

    async def run_test():

        return await external_plagiarism.check_external_sources(
            SAMPLE_DOCUMENT,
            max_queries=3
        )

    result = asyncio.run(run_test())

    assert result["candidate_text_source_count"] == 2

    assert result["comparable_source_count"] == 1

    assert result["filtered_source_count"] == 1

    assert result["compared_source_count"] == 1

    assert (
        result["source_comparisons"][0]["title"]
        == "Mitochondria"
    )
