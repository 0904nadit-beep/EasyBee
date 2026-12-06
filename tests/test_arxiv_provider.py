import asyncio

import httpx
import pytest

from backend.source_providers import ArxivProvider


ATOM_RESPONSE = b'''<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
    <entry>
        <id>http://arxiv.org/abs/2401.01234v1</id>
        <title>Mitochondrial Energy Production</title>
        <published>2024-01-15T00:00:00Z</published>
        <updated>2024-01-20T00:00:00Z</updated>
        <summary>Mitochondria produce ATP through cellular respiration.</summary>
        <author>
            <name>Jane Smith</name>
            <arxiv:affiliation>Example University</arxiv:affiliation>
        </author>
        <author><name>John Doe</name></author>
        <link href="https://arxiv.org/pdf/2401.01234v1"
              rel="related" type="application/pdf" title="pdf"/>
        <category term="q-bio.CB"/>
        <arxiv:primary_category term="q-bio.CB"/>
        <arxiv:journal_ref>Example Journal, Volume 1</arxiv:journal_ref>
        <arxiv:doi>10.1234/example</arxiv:doi>
        <arxiv:comment>12 pages, 3 figures</arxiv:comment>
    </entry>
</feed>
'''


def make_client(handler):
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )


def test_arxiv_provider_parses_results():

    def handler(request):
        assert request.url.host == "export.arxiv.org"
        assert request.url.params["search_query"] == (
            'all:"mitochondrial energy production"'
        )
        assert request.url.params["max_results"] == "5"

        return httpx.Response(
            200,
            content=ATOM_RESPONSE,
            headers={"Content-Type": "application/atom+xml"},
        )

    async def run_test():
        async with make_client(handler) as client:
            results = await ArxivProvider().search(
                "mitochondrial energy production",
                client,
                5,
            )

            assert len(results) == 1
            result = results[0]

            assert result["provider"] == "arxiv"
            assert result["source"] == "arxiv"
            assert result["title"] == "Mitochondrial Energy Production"
            assert result["url"] == "https://arxiv.org/abs/2401.01234v1"
            assert result["doi"] == "10.1234/example"
            assert result["published_date"] == "2024-01-15"
            assert result["content_type"] == "abstract"
            assert "Mitochondria produce ATP" in result["content"]
            assert result["authors"] == ["Jane Smith", "John Doe"]
            assert result["metadata"]["arxiv_id"] == "2401.01234v1"
            assert result["metadata"]["updated_date"] == "2024-01-20"
            assert result["metadata"]["primary_category"] == "q-bio.CB"
            assert result["metadata"]["categories"] == ["q-bio.CB"]
            assert result["metadata"]["journal_ref"] == (
                "Example Journal, Volume 1"
            )
            assert result["metadata"]["pdf_url"] == (
                "https://arxiv.org/pdf/2401.01234v1"
            )
            assert result["metadata"]["author_affiliations"] == [
                {
                    "author": "Jane Smith",
                    "affiliations": ["Example University"],
                }
            ]

    asyncio.run(run_test())


def test_arxiv_result_without_abstract_is_metadata_only():
    response = b'''<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
        <entry>
            <id>http://arxiv.org/abs/2401.01234</id>
            <title>Research Without Abstract</title>
            <published>2024-01-15T00:00:00Z</published>
        </entry>
    </feed>
    '''

    def handler(request):
        return httpx.Response(
            200,
            content=response,
            headers={"Content-Type": "application/atom+xml"},
        )

    async def run_test():
        async with make_client(handler) as client:
            results = await ArxivProvider().search(
                "research",
                client,
                5,
            )

            assert len(results) == 1
            assert results[0]["content"] == ""
            assert results[0]["content_type"] == "metadata_only"
            assert results[0]["metadata"]["content_type"] == "metadata_only"

    asyncio.run(run_test())


def test_arxiv_invalid_xml_is_rejected():

    def handler(request):
        return httpx.Response(
            200,
            content=b"<invalid-xml",
            headers={"Content-Type": "application/xml"},
        )

    async def run_test():
        async with make_client(handler) as client:
            with pytest.raises(ValueError, match="invalid Atom XML"):
                await ArxivProvider().search("research", client, 5)

    asyncio.run(run_test())


def test_arxiv_http_failure_is_propagated():

    def handler(request):
        return httpx.Response(503, text="Service unavailable")

    async def run_test():
        async with make_client(handler) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await ArxivProvider().search("research", client, 5)

    asyncio.run(run_test())
