
import asyncio

import httpx
import pytest

from backend.source_providers import (
    WikipediaProvider,
    CrossrefProvider,
    search_sources,
    validate_search_input,
)


# ============================================================
# MOCK RESPONSES
# ============================================================

# Empty OpenAlex response.
# Used in provider-manager tests where OpenAlex should
# respond successfully without adding extra results.

OPENALEX_EMPTY_RESPONSE = {
    "results": []
}


# Valid empty arXiv Atom feed.
# This ensures the arXiv provider receives XML rather
# than accidentally receiving Crossref JSON.

ARXIV_EMPTY_FEED = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
)


# ============================================================
# HTTPX MOCK CLIENT
# ============================================================

def make_client(handler):
    """
    Create an async HTTPX client using mocked responses.

    No actual external HTTP requests are performed.
    """

    transport = httpx.MockTransport(handler)

    return httpx.AsyncClient(
        transport=transport,
        follow_redirects=True,
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def test_empty_search_query_is_rejected():

    with pytest.raises(ValueError):
        validate_search_input("", 5)


def test_oversized_search_query_is_rejected():

    with pytest.raises(ValueError):
        validate_search_input("a" * 301, 5)


def test_invalid_result_limit_is_rejected():

    with pytest.raises(ValueError):
        validate_search_input("technology", 100)


def test_boolean_result_limit_is_rejected():

    with pytest.raises(ValueError):
        validate_search_input("technology", True)


# ============================================================
# WIKIPEDIA PROVIDER
# ============================================================

def test_wikipedia_provider_parses_results():

    def handler(request):

        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "pageid": 123,
                            "title": "Artificial intelligence",
                            "fullurl": (
                                "https://en.wikipedia.org/"
                                "wiki/Artificial_intelligence"
                            ),
                            "extract": (
                                "AI is a field of computer science."
                            ),
                        }
                    ]
                }
            },
        )

    async def run_test():

        async with make_client(handler) as client:

            provider = WikipediaProvider()

            results = await provider.search(
                "artificial intelligence",
                client,
                5,
            )

            assert len(results) == 1

            assert results[0]["provider"] == "wikipedia"

            assert results[0]["source"] == "wikipedia"

            assert results[0]["title"] == (
                "Artificial intelligence"
            )

            assert (
                "computer science"
                in results[0]["content"]
            )

            assert (
                results[0]["metadata"]["page_id"]
                == 123
            )

            assert (
                results[0]["metadata"]["content_type"]
                == "encyclopedia_extract"
            )

    asyncio.run(run_test())


# ============================================================
# CROSSREF PROVIDER
# ============================================================

def test_crossref_provider_parses_results():

    def handler(request):

        # Verify that the updated bibliographic search
        # parameter is being used.
        assert (
            request.url.params["query.bibliographic"]
            == "artificial intelligence"
        )

        assert request.url.params["rows"] == "5"

        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1234/example",

                            "title": [
                                "A Study of Artificial Intelligence"
                            ],

                            "author": [
                                {
                                    "given": "Jane",
                                    "family": "Smith",
                                }
                            ],

                            "published-print": {
                                "date-parts": [
                                    [2024, 5, 12]
                                ]
                            },

                            "URL": (
                                "https://doi.org/10.1234/example"
                            ),

                            "abstract": (
                                "<jats:p>This paper studies "
                                "artificial intelligence.</jats:p>"
                            ),

                            "container-title": [
                                "Example Journal"
                            ],

                            "type": "journal-article",

                            "publisher": "Example Publisher",

                            "score": 15.5,
                        }
                    ]
                }
            },
        )

    async def run_test():

        async with make_client(handler) as client:

            provider = CrossrefProvider()

            results = await provider.search(
                "artificial intelligence",
                client,
                5,
            )

            assert len(results) == 1

            result = results[0]

            assert result["provider"] == "crossref"

            assert result["source"] == "crossref"

            assert result["doi"] == "10.1234/example"

            assert result["published_date"] == "2024-5-12"

            assert result["date"] == "2024-5-12"

            assert (
                result["metadata"]["authors"]
                == ["Jane Smith"]
            )

            assert (
                result["metadata"]["journal"]
                == "Example Journal"
            )

            assert (
                result["metadata"]["crossref_score"]
                == 15.5
            )

            assert (
                "artificial intelligence"
                in result["content"]
            )

    asyncio.run(run_test())


def test_crossref_result_without_abstract_is_metadata_only():

    def handler(request):

        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1234/metadata",

                            "title": [
                                "A Research Paper"
                            ],

                            "URL": (
                                "https://doi.org/10.1234/metadata"
                            ),
                        }
                    ]
                }
            },
        )

    async def run_test():

        async with make_client(handler) as client:

            provider = CrossrefProvider()

            results = await provider.search(
                "research paper",
                client,
                5,
            )

            assert len(results) == 1

            assert results[0]["content"] == ""

            assert (
                results[0]["content_type"]
                == "metadata_only"
            )

            assert (
                results[0]["metadata"]["content_type"]
                == "metadata_only"
            )

    asyncio.run(run_test())


# ============================================================
# PROVIDER MANAGER
# ============================================================

def test_search_manager_combines_provider_results():
    """
    Verify that all four providers can run together.

    Wikipedia and Crossref return actual mocked results.

    OpenAlex and arXiv return valid empty responses.

    This ensures that every registered provider is handled
    without breaking the original manager functionality.
    """

    def handler(request):

        host = request.url.host

        # ----------------------------------------------------
        # WIKIPEDIA
        # ----------------------------------------------------

        if "wikipedia.org" in host:

            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": [
                            {
                                "pageid": 1,

                                "title": "AI",

                                "fullurl": (
                                    "https://en.wikipedia.org/wiki/AI"
                                ),

                                "extract": (
                                    "Artificial intelligence."
                                ),
                            }
                        ]
                    }
                },
            )

        # ----------------------------------------------------
        # CROSSREF
        # ----------------------------------------------------

        if "api.crossref.org" in host:

            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "DOI": "10.1234/test",

                                "title": ["AI Research"],

                                "URL": (
                                    "https://doi.org/10.1234/test"
                                ),
                            }
                        ]
                    }
                },
            )

        # ----------------------------------------------------
        # OPENALEX
        # ----------------------------------------------------

        if "api.openalex.org" in host:

            return httpx.Response(
                200,
                json=OPENALEX_EMPTY_RESPONSE,
            )

        # ----------------------------------------------------
        # ARXIV
        # ----------------------------------------------------

        if "export.arxiv.org" in host:

            return httpx.Response(
                200,
                content=ARXIV_EMPTY_FEED,
                headers={
                    "Content-Type": "application/atom+xml"
                },
            )

        raise AssertionError(
            f"Unexpected provider request: {host}"
        )

    async def run_test():

        async with make_client(handler) as client:

            result = await search_sources(
                "artificial intelligence",
                limit_per_provider=5,
                client=client,
            )

            # Only Wikipedia and Crossref supplied results.
            assert result["result_count"] == 2

            providers = {
                item["provider"]
                for item in result["results"]
            }

            assert providers == {
                "wikipedia",
                "crossref",
            }

            # All four providers must have been checked.
            assert set(result["providers_checked"]) == {
                "wikipedia",
                "crossref",
                "openalex",
                "arxiv",
            }

            assert result["provider_errors"] == []

            assert result["comparable_result_count"] == 1

            assert result["reference_result_count"] == 1

    asyncio.run(run_test())


def test_search_manager_handles_provider_failure():
    """
    Verify that one failed provider does not stop
    the remaining three providers.
    """

    def handler(request):

        host = request.url.host

        # ----------------------------------------------------
        # WIKIPEDIA FAILURE
        # ----------------------------------------------------

        if "wikipedia.org" in host:

            return httpx.Response(503)

        # ----------------------------------------------------
        # CROSSREF SUCCESS
        # ----------------------------------------------------

        if "api.crossref.org" in host:

            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "DOI": "10.1234/test",

                                "title": [
                                    "Research Paper"
                                ],

                                "URL": (
                                    "https://doi.org/10.1234/test"
                                ),
                            }
                        ]
                    }
                },
            )

        # ----------------------------------------------------
        # OPENALEX SUCCESS WITH NO RESULTS
        # ----------------------------------------------------

        if "api.openalex.org" in host:

            return httpx.Response(
                200,
                json=OPENALEX_EMPTY_RESPONSE,
            )

        # ----------------------------------------------------
        # ARXIV SUCCESS WITH NO RESULTS
        # ----------------------------------------------------

        if "export.arxiv.org" in host:

            return httpx.Response(
                200,
                content=ARXIV_EMPTY_FEED,
                headers={
                    "Content-Type": "application/atom+xml"
                },
            )

        raise AssertionError(
            f"Unexpected provider request: {host}"
        )

    async def run_test():

        async with make_client(handler) as client:

            result = await search_sources(
                "research",
                client=client,
            )

            assert result["result_count"] == 1

            assert len(result["provider_errors"]) == 1

            assert (
                result["provider_errors"][0]["provider"]
                == "wikipedia"
            )

            assert set(result["providers_checked"]) == {
                "wikipedia",
                "crossref",
                "openalex",
                "arxiv",
            }

            # The remaining providers were still processed.
            providers = {
                item["provider"]
                for item in result["results"]
            }

            assert providers == {"crossref"}

    asyncio.run(run_test())


def test_search_manager_removes_duplicate_urls():
    """
    Verify that duplicate normalized URLs are removed.

    Temporarily register two Wikipedia provider instances.
    """

    def handler(request):

        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "pageid": 1,

                            "title": "AI",

                            "fullurl": (
                                "https://example.org/source/"
                            ),

                            "extract": "Example content.",
                        }
                    ]
                }
            },
        )

    async def run_test():

        # Temporarily use the same mocked provider twice.
        import backend.source_providers as module

        original_providers = module.PROVIDERS

        try:

            module.PROVIDERS = [
                WikipediaProvider(),
                WikipediaProvider(),
            ]

            async with make_client(handler) as client:

                result = await search_sources(
                    "AI",
                    client=client,
                )

            assert result["result_count"] == 1

            assert (
                result["results"][0]["provider"]
                == "wikipedia"
            )

            assert (
                result["results"][0]["url"]
                == "https://example.org/source"
            )

            assert result["provider_errors"] == []

        finally:

            # Always restore the original four-provider registry.
            module.PROVIDERS = original_providers

    asyncio.run(run_test())
