
import asyncio

import httpx

from backend.source_providers import (
    OpenAlexProvider,
    reconstruct_openalex_abstract,
)


def make_client(handler):

    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )


def test_openalex_abstract_reconstruction():

    inverted_index = {
        "Mitochondria": [0],
        "produce": [1],
        "ATP": [2],
        "through": [3],
        "cellular": [4],
        "respiration": [5],
    }

    result = reconstruct_openalex_abstract(
        inverted_index
    )

    assert result == (
        "Mitochondria produce ATP through "
        "cellular respiration"
    )


def test_openalex_abstract_handles_invalid_data():

    assert reconstruct_openalex_abstract(None) == ""
    assert reconstruct_openalex_abstract([]) == ""

    assert reconstruct_openalex_abstract({
        "valid": ["not-an-integer"]
    }) == ""


def test_openalex_provider_parses_results():

    def handler(request):

        assert request.url.host == "api.openalex.org"

        assert (
            request.url.params[
                "search.title_and_abstract"
            ]
            == "mitochondria energy production"
        )

        assert request.url.params["per-page"] == "5"

        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W123",
                        "doi": "https://doi.org/10.1234/example",
                        "title": "Mitochondrial Energy Production",
                        "publication_date": "2024-05-12",
                        "type": "article",
                        "language": "en",
                        "abstract_inverted_index": {
                            "Mitochondria": [0],
                            "produce": [1],
                            "energy": [2],
                            "through": [3],
                            "respiration": [4],
                        },
                        "authorships": [
                            {
                                "author": {
                                    "display_name": "Jane Smith"
                                }
                            }
                        ],
                        "primary_location": {
                            "landing_page_url": (
                                "https://example.org/paper"
                            ),
                            "source": {
                                "display_name": "Example Journal"
                            },
                        },
                        "open_access": {
                            "is_oa": True,
                            "oa_url": "https://example.org/paper.pdf",
                        },
                        "relevance_score": 12.5,
                        "cited_by_count": 40,
                    }
                ]
            }
        )

    async def run_test():

        async with make_client(handler) as client:

            provider = OpenAlexProvider()

            results = await provider.search(
                "mitochondria energy production",
                client,
                5
            )

            assert len(results) == 1

            result = results[0]

            assert result["provider"] == "openalex"
            assert result["source"] == "openalex"

            assert result["title"] == (
                "Mitochondrial Energy Production"
            )

            assert result["doi"] == "10.1234/example"

            assert result["published_date"] == "2024-05-12"

            assert result["content_type"] == "abstract"

            assert result["content"] == (
                "Mitochondria produce energy through respiration"
            )

            assert result["authors"] == ["Jane Smith"]

            assert result["metadata"]["journal"] == (
                "Example Journal"
            )

            assert result["metadata"]["is_open_access"] is True

            assert result["metadata"]["relevance_score"] == 12.5

    asyncio.run(run_test())


def test_openalex_result_without_abstract_is_metadata_only():

    def handler(request):

        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W456",
                        "title": "A Research Work",
                        "publication_date": "2023-01-01",
                        "abstract_inverted_index": None,
                    }
                ]
            }
        )

    async def run_test():

        async with make_client(handler) as client:

            provider = OpenAlexProvider()

            results = await provider.search(
                "research work",
                client,
                5
            )

            assert len(results) == 1
            assert results[0]["content"] == ""

            assert (
                results[0]["metadata"]["content_type"]
                == "metadata_only"
            )

    asyncio.run(run_test())
