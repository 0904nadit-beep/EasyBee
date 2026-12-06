import asyncio
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup


# ============================================================
# CONFIGURATION
# ============================================================

REQUEST_TIMEOUT = 15.0

DEFAULT_LIMIT = 5
MAX_LIMIT = 10

MAX_QUERY_LENGTH = 300
MAX_EXTRACT_LENGTH = 12_000

# MediaWiki TextExtracts API maximum.
WIKIPEDIA_EXTRACT_CHARS = 1_200
MAX_WIKIPEDIA_FALLBACK_PAGES = 2

# OpenAlex abstract reconstruction limits.
MAX_OPENALEX_ABSTRACT_POSITIONS = 20_000
MAX_OPENALEX_AUTHORS = 25

# arXiv API settings.
# arXiv recommends incorporating a 3-second delay between
# consecutive API requests. This limiter applies per provider
# instance and per Python process/event loop.
ARXIV_MIN_REQUEST_INTERVAL = 3.0
MAX_ARXIV_RESPONSE_BYTES = 2_000_000
MAX_ARXIV_AUTHORS = 25

ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

CONTACT_EMAIL = os.getenv(
    "EASYBEE_CONTACT_EMAIL",
    "0904nadit@gmail.com"
).strip()

OPENALEX_API_KEY = os.getenv(
    "EASYBEE_OPENALEX_API_KEY",
    ""
).strip()

USER_AGENT = (
    f"EasyBee/0.1 ({CONTACT_EMAIL}) "
    f"httpx/{httpx.__version__}"
)

DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/json, application/atom+xml, application/xml, text/xml",
}


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_search_input(
    query: str,
    limit: int = DEFAULT_LIMIT
) -> tuple[str, int]:
    """Validate and normalize search input."""

    if not isinstance(query, str):
        raise ValueError("Search query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Search query cannot exceed "
            f"{MAX_QUERY_LENGTH} characters."
        )

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Search limit must be an integer.")

    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(
            f"Search limit must be between 1 and {MAX_LIMIT}."
        )

    return query, limit


# ============================================================
# HTML AND TEXT CLEANING
# ============================================================

def clean_html(html: Any) -> str:
    """
    Convert HTML or JATS XML into readable plain text.

    Used for Crossref abstracts, OpenAlex-related HTML,
    and general HTML content.
    """

    if not isinstance(html, str) or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    for element in soup(
        ["script", "style", "noscript", "svg", "iframe"]
    ):
        element.decompose()

    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)

    return text.strip()[:MAX_EXTRACT_LENGTH]


def clean_wikipedia_html(html: Any) -> str:
    """
    Extract readable article content from Wikipedia HTML.

    Removes common page clutter such as navigation boxes,
    infoboxes, tables of contents, references, edit links,
    categories, and maintenance notices.
    """

    if not isinstance(html, str) or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    article = (
        soup.select_one(".mw-parser-output")
        or soup.select_one("#mw-content-text")
        or soup.body
        or soup
    )

    unwanted_selectors = [
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "table",
        "figure",
        ".navbox",
        ".vertical-navbox",
        ".infobox",
        ".metadata",
        ".ambox",
        ".tmbox",
        ".imbox",
        ".cmbox",
        ".fmbox",
        ".ombox",
        ".hatnote",
        ".dablink",
        ".toc",
        ".mw-editsection",
        ".mw-references-wrap",
        ".reflist",
        ".reference",
        "sup.reference",
        ".catlinks",
        ".printfooter",
        ".portal",
        ".sistersitebox",
        ".authority-control",
        ".shortdescription",
        ".noprint",
    ]

    for selector in unwanted_selectors:
        for element in article.select(selector):
            element.decompose()

    text = article.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)

    return text.strip()[:MAX_EXTRACT_LENGTH]


# ============================================================
# URL NORMALIZATION
# ============================================================

def normalize_url(url: str) -> str:
    """
    Normalize URLs for duplicate detection.

    - Lowercases scheme and hostname.
    - Removes default HTTP/HTTPS ports.
    - Removes trailing path slashes.
    - Removes fragments.
    - Preserves query parameters.
    """

    if not isinstance(url, str):
        return ""

    url = url.strip()

    if not url:
        return ""

    try:
        parts = urlsplit(url)

        scheme = parts.scheme.lower()
        hostname = (parts.hostname or "").lower()

        if not scheme or not hostname:
            return url

        port = parts.port

        if port is not None:
            if not (
                (scheme == "http" and port == 80)
                or (scheme == "https" and port == 443)
            ):
                hostname = f"{hostname}:{port}"

        path = parts.path.rstrip("/")

        if not path:
            path = "/"

        return urlunsplit((
            scheme,
            hostname,
            path,
            parts.query,
            ""
        ))

    except (ValueError, TypeError):
        return url


# ============================================================
# DATE EXTRACTION
# ============================================================

def extract_date(date_parts: Any) -> str | None:
    """
    Convert Crossref date-parts into a readable date.

    Examples:
        [[2024, 5, 12]] -> 2024-5-12
        [[2024, 5]]     -> 2024-5
        [[2024]]        -> 2024
    """

    if not isinstance(date_parts, list) or not date_parts:
        return None

    first_date = date_parts[0]

    if not isinstance(first_date, list) or not first_date:
        return None

    try:
        year = int(first_date[0])

        if len(first_date) >= 3:
            month = int(first_date[1])
            day = int(first_date[2])
            return f"{year}-{month}-{day}"

        if len(first_date) == 2:
            month = int(first_date[1])
            return f"{year}-{month}"

        return str(year)

    except (ValueError, TypeError, IndexError):
        return None


# ============================================================
# OPENALEX ABSTRACT RECONSTRUCTION
# ============================================================

def reconstruct_openalex_abstract(
    inverted_index: Any
) -> str:
    """
    Reconstruct readable text from OpenAlex's
    abstract_inverted_index.

    OpenAlex maps words to their positions in the original
    abstract. The positions are sorted to reconstruct it.
    """

    if not isinstance(inverted_index, dict):
        return ""

    positions = {}

    for word, word_positions in inverted_index.items():
        if not isinstance(word, str) or not word:
            continue

        if not isinstance(word_positions, list):
            continue

        for position in word_positions:
            if (
                isinstance(position, bool)
                or not isinstance(position, int)
                or position < 0
                or position >= MAX_OPENALEX_ABSTRACT_POSITIONS
            ):
                continue

            # Preserve the first word at a position if the
            # upstream record unexpectedly contains a collision.
            positions.setdefault(position, word)

    if not positions:
        return ""

    reconstructed = " ".join(
        positions[index]
        for index in sorted(positions)
    )

    reconstructed = re.sub(r"\s+", " ", reconstructed).strip()

    return reconstructed[:MAX_EXTRACT_LENGTH]


# ============================================================
# STANDARD RESULT FORMAT
# ============================================================

def make_result(
    *,
    title: str,
    url: str,
    source: str,
    content: str = "",
    content_type: str = "metadata_only",
    date: str | None = None,
    doi: str | None = None,
    authors: list[str] | None = None,
    language: str | None = None,
    metadata: dict | None = None,
) -> dict:
    """
    Build a standardized EasyBee source result.

    Preserves the original compatibility fields:
        provider, source, published_date, date, metadata.
    """

    content = (
        content.strip()[:MAX_EXTRACT_LENGTH]
        if isinstance(content, str)
        else ""
    )

    authors = authors or []

    result_metadata = {
        "content_type": content_type,
        "authors": authors,
    }

    if isinstance(metadata, dict):
        result_metadata.update(metadata)

    return {
        "title": title.strip() if isinstance(title, str) else "",
        "url": normalize_url(url),
        "provider": source,
        "source": source,
        "content": content,
        "content_type": content_type,
        "published_date": date,
        "date": date,
        "doi": doi,
        "authors": authors,
        "language": language,
        "metadata": result_metadata,
    }


# ============================================================
# BASE SOURCE PROVIDER
# ============================================================

class SourceProvider:
    """Base class for all external source providers."""

    name = "base"

    async def search(
        self,
        query: str,
        client: httpx.AsyncClient,
        limit: int = DEFAULT_LIMIT
    ) -> list[dict]:
        raise NotImplementedError(
            "Each source provider must implement search()."
        )


# ============================================================
# WIKIPEDIA PROVIDER
# ============================================================

class WikipediaProvider(SourceProvider):

    name = "wikipedia"
    API_URL = "https://en.wikipedia.org/w/api.php"

    async def fetch_full_text(
        self,
        client: httpx.AsyncClient,
        title: str
    ) -> str:
        """Fetch cleaned rendered page text through MediaWiki Parse API."""

        params = {
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
            "formatversion": 2,
        }

        try:
            response = await client.get(
                self.API_URL,
                params=params,
                headers=DEFAULT_HEADERS,
            )
            response.raise_for_status()

            data = response.json()
            parsed = data.get("parse", {})

            if not isinstance(parsed, dict):
                return ""

            html = parsed.get("text", "")

            # Support older MediaWiki response formats.
            if isinstance(html, dict):
                html = html.get("*", "")

            if not isinstance(html, str):
                return ""

            return clean_wikipedia_html(html)

        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
        ):
            # A fallback failure must not destroy other results.
            return ""

    async def search(
        self,
        query: str,
        client: httpx.AsyncClient,
        limit: int = DEFAULT_LIMIT
    ) -> list[dict]:

        query, limit = validate_search_input(query, limit)

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": 1,
            "exchars": WIKIPEDIA_EXTRACT_CHARS,
            "format": "json",
            "formatversion": 2,
        }

        response = await client.get(
            self.API_URL,
            params=params,
            headers=DEFAULT_HEADERS,
        )
        response.raise_for_status()

        data = response.json()

        pages = data.get("query", {}).get("pages", [])

        # Support both list and dictionary response formats.
        if isinstance(pages, dict):
            pages = list(pages.values())

        if not isinstance(pages, list):
            return []

        results = []
        fallback_pages_checked = 0

        for page in pages:
            if not isinstance(page, dict):
                continue

            title = page.get("title", "")

            if not isinstance(title, str):
                continue

            title = title.strip()

            if not title:
                continue

            # First attempt: normal TextExtracts content.
            content = clean_html(page.get("extract", ""))

            # Second attempt: Parse API fallback.
            if (
                not content
                and fallback_pages_checked < MAX_WIKIPEDIA_FALLBACK_PAGES
            ):
                fallback_pages_checked += 1
                content = await self.fetch_full_text(client, title)

            content = content[:MAX_EXTRACT_LENGTH]

            page_url = page.get("fullurl")

            if not isinstance(page_url, str) or not page_url:
                page_url = (
                    "https://en.wikipedia.org/wiki/"
                    + quote(title.replace(" ", "_"), safe="/()_'-")
                )

            results.append(
                make_result(
                    title=title,
                    url=page_url,
                    source=self.name,
                    content=content,
                    content_type=(
                        "encyclopedia_extract"
                        if content
                        else "metadata_only"
                    ),
                    language="en",
                    metadata={
                        "page_id": page.get("pageid"),
                    },
                )
            )

        return results


# ============================================================
# CROSSREF PROVIDER
# ============================================================

class CrossrefProvider(SourceProvider):

    name = "crossref"
    API_URL = "https://api.crossref.org/works"

    async def search(
        self,
        query: str,
        client: httpx.AsyncClient,
        limit: int = DEFAULT_LIMIT
    ) -> list[dict]:

        query, limit = validate_search_input(query, limit)

        # Bibliographic query avoids searching every deposited
        # metadata field as broadly as the general query field.
        params = {
            "query.bibliographic": query,
            "rows": limit,
            "mailto": CONTACT_EMAIL,
        }

        response = await client.get(
            self.API_URL,
            params=params,
            headers=DEFAULT_HEADERS,
        )
        response.raise_for_status()

        data = response.json()
        message = data.get("message", {})

        if not isinstance(message, dict):
            return []

        items = message.get("items", [])

        if not isinstance(items, list):
            return []

        results = []

        for item in items:
            if not isinstance(item, dict):
                continue

            # TITLE
            titles = item.get("title", [])
            title = (
                titles[0]
                if isinstance(titles, list) and titles
                else ""
            )

            if not isinstance(title, str) or not title.strip():
                continue

            # DOI AND URL
            doi = item.get("DOI")

            if not isinstance(doi, str) or not doi.strip():
                doi = None

            url = item.get("URL")

            if not isinstance(url, str) or not url.strip():
                url = f"https://doi.org/{doi}" if doi else ""

            # ABSTRACT
            abstract = clean_html(item.get("abstract", ""))

            # PUBLICATION DATE
            # Do not label Crossref record-created date as publication.
            published = None

            for date_field in (
                "published-print",
                "published-online",
                "published",
                "issued",
            ):
                candidate = item.get(date_field)

                if isinstance(candidate, dict):
                    date_parts = candidate.get("date-parts", [])

                    if date_parts:
                        published = candidate
                        break

            date = extract_date(
                published.get("date-parts", []) if published else []
            )

            created = item.get("created", {})
            record_created_date = None

            if isinstance(created, dict):
                record_created_date = extract_date(
                    created.get("date-parts", [])
                )

            # AUTHORS
            authors = []
            raw_authors = item.get("author", [])

            if isinstance(raw_authors, list):
                for author in raw_authors:
                    if not isinstance(author, dict):
                        continue

                    given = author.get("given", "")
                    family = author.get("family", "")

                    if not isinstance(given, str):
                        given = ""

                    if not isinstance(family, str):
                        family = ""

                    author_name = f"{given} {family}".strip()

                    if author_name:
                        authors.append(author_name)

            # JOURNAL
            container_titles = item.get("container-title", [])

            if not isinstance(container_titles, list):
                container_titles = []

            journal = (
                container_titles[0]
                if container_titles and isinstance(container_titles[0], str)
                else None
            )

            # EXTRA METADATA
            item_metadata = {
                "journal": journal,
                "type": item.get("type"),
                "publisher": item.get("publisher"),
                "volume": item.get("volume"),
                "issue": item.get("issue"),
                "page": item.get("page"),
                "container_title": container_titles,
                "crossref_score": item.get("score"),
                "record_created_date": record_created_date,
            }

            results.append(
                make_result(
                    title=title,
                    url=url,
                    source=self.name,
                    content=abstract,
                    content_type="abstract" if abstract else "metadata_only",
                    date=date,
                    doi=doi,
                    authors=authors,
                    language=None,
                    metadata=item_metadata,
                )
            )

        return results


# ============================================================
# OPENALEX PROVIDER
# ============================================================

class OpenAlexProvider(SourceProvider):

    name = "openalex"
    API_URL = "https://api.openalex.org/works"

    async def search(
        self,
        query: str,
        client: httpx.AsyncClient,
        limit: int = DEFAULT_LIMIT
    ) -> list[dict]:
        """Search OpenAlex scholarly works and reconstruct abstracts."""

        query, limit = validate_search_input(query, limit)

        params = {
            "search.title_and_abstract": query,
            "per-page": limit,
            "mailto": CONTACT_EMAIL,
        }

        headers = dict(DEFAULT_HEADERS)

        # Retain the optional API-key configuration and existing
        # Bearer-header behavior. Basic use requires no key.
        if OPENALEX_API_KEY:
            headers["Authorization"] = f"Bearer {OPENALEX_API_KEY}"

        response = await client.get(
            self.API_URL,
            params=params,
            headers=headers,
        )
        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            return []

        items = data.get("results", [])

        if not isinstance(items, list):
            return []

        results = []

        for item in items:
            if not isinstance(item, dict):
                continue

            # TITLE
            title = item.get("title") or item.get("display_name") or ""

            if not isinstance(title, str) or not title.strip():
                continue

            # DOI
            raw_doi = item.get("doi")
            doi = None

            if isinstance(raw_doi, str) and raw_doi.strip():
                doi = re.sub(
                    r"^https?://doi\.org/",
                    "",
                    raw_doi.strip(),
                    flags=re.IGNORECASE,
                )

            # PRIMARY LOCATION
            primary_location = item.get("primary_location")

            if not isinstance(primary_location, dict):
                primary_location = {}

            landing_url = primary_location.get("landing_page_url")

            # OPEN ACCESS
            open_access = item.get("open_access")

            if not isinstance(open_access, dict):
                open_access = {}

            oa_url = open_access.get("oa_url")

            if not isinstance(oa_url, str):
                oa_url = None

            is_oa = open_access.get("is_oa")

            # SOURCE URL
            if isinstance(landing_url, str) and landing_url:
                url = landing_url
            elif oa_url:
                url = oa_url
            elif doi:
                url = f"https://doi.org/{doi}"
            else:
                url = item.get("id", "")

            if not isinstance(url, str):
                url = ""

            # ABSTRACT
            abstract = reconstruct_openalex_abstract(
                item.get("abstract_inverted_index")
            )

            # PUBLICATION DATE
            publication_date = item.get("publication_date")

            if not isinstance(publication_date, str):
                publication_date = None

            # AUTHORS
            authors = []
            authorships = item.get("authorships", [])

            if isinstance(authorships, list):
                for authorship in authorships:
                    if not isinstance(authorship, dict):
                        continue

                    author = authorship.get("author", {})

                    if not isinstance(author, dict):
                        continue

                    author_name = author.get("display_name")

                    if isinstance(author_name, str) and author_name.strip():
                        authors.append(author_name.strip())

                    if len(authors) >= MAX_OPENALEX_AUTHORS:
                        break

            # JOURNAL / PUBLICATION SOURCE
            source_info = primary_location.get("source")

            if not isinstance(source_info, dict):
                source_info = {}

            journal = source_info.get("display_name")

            if not isinstance(journal, str):
                journal = None

            metadata = {
                "openalex_id": item.get("id"),
                "type": item.get("type"),
                "journal": journal,
                "is_open_access": is_oa,
                "open_access_url": oa_url,
                "relevance_score": item.get("relevance_score"),
                "cited_by_count": item.get("cited_by_count"),
                "source": source_info,
            }

            results.append(
                make_result(
                    title=title,
                    url=url,
                    source=self.name,
                    content=abstract,
                    content_type="abstract" if abstract else "metadata_only",
                    date=publication_date,
                    doi=doi,
                    authors=authors,
                    language=item.get("language"),
                    metadata=metadata,
                )
            )

        return results


# ============================================================
# ARXIV PROVIDER
# ============================================================

class ArxivProvider(SourceProvider):

    name = "arxiv"
    API_URL = "https://export.arxiv.org/api/query"

    def __init__(self):
        self._last_request_at = 0.0
        self._request_lock = None
        self._loop_id = None

    async def _respect_rate_limit(self) -> None:
        """
        Respect arXiv's recommendation to include a three-second
        delay between consecutive API requests.

        The lock serializes requests made through this provider
        instance in one process/event loop. Multiple worker
        processes require a shared rate limiter in production.
        """

        loop = asyncio.get_running_loop()

        if self._loop_id != id(loop):
            self._loop_id = id(loop)
            self._request_lock = asyncio.Lock()
            self._last_request_at = 0.0

        async with self._request_lock:
            elapsed = time.monotonic() - self._last_request_at
            remaining = ARXIV_MIN_REQUEST_INTERVAL - elapsed

            if remaining > 0:
                await asyncio.sleep(remaining)

            self._last_request_at = time.monotonic()

    @staticmethod
    def clean_date(value: Any) -> str | None:
        """Convert an Atom timestamp into YYYY-MM-DD."""

        if not isinstance(value, str):
            return None

        value = value.strip()

        if re.match(r"^\d{4}-\d{2}-\d{2}", value):
            return value[:10]

        return None

    @staticmethod
    def clean_doi(value: Any) -> str | None:
        """Normalize DOI URLs into DOI identifiers."""

        if not isinstance(value, str):
            return None

        value = value.strip()

        if not value:
            return None

        value = re.sub(
            r"^https?://(?:dx\.)?doi\.org/",
            "",
            value,
            flags=re.IGNORECASE,
        )

        return value or None

    @staticmethod
    def _safe_arxiv_url(value: Any, expected_path: str) -> str | None:
        """Accept only arxiv.org URLs with the expected path prefix."""

        if not isinstance(value, str) or not value.strip():
            return None

        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return None

        hostname = (parts.hostname or "").lower()

        if hostname not in {"arxiv.org", "www.arxiv.org"}:
            return None

        if not parts.path.startswith(expected_path):
            return None

        return urlunsplit((
            "https",
            "arxiv.org",
            parts.path,
            "",
            "",
        ))

    def parse_entry(self, entry: ET.Element) -> dict | None:
        """Convert an Atom entry into EasyBee's standard result format."""

        # TITLE
        title_element = entry.find(f"{ATOM_NS}title")

        if title_element is None:
            return None

        title = " ".join((title_element.text or "").split())

        if not title:
            return None

        # ARXIV ID / ABSTRACT URL
        id_element = entry.find(f"{ATOM_NS}id")
        raw_id_url = (
            id_element.text.strip()
            if id_element is not None and id_element.text
            else ""
        )

        arxiv_url = self._safe_arxiv_url(
            raw_id_url,
            "/abs/",
        )

        if not arxiv_url:
            # Fallback to an alternate abstract link if supplied.
            for link in entry.findall(f"{ATOM_NS}link"):
                if link.get("rel") == "alternate":
                    arxiv_url = self._safe_arxiv_url(
                        link.get("href"),
                        "/abs/",
                    )
                    if arxiv_url:
                        break

        if not arxiv_url:
            return None

        arxiv_id = urlsplit(arxiv_url).path.removeprefix("/abs/")

        # ABSTRACT
        summary_element = entry.find(f"{ATOM_NS}summary")
        summary = (
            clean_html(summary_element.text)
            if summary_element is not None
            else ""
        )

        # DATES
        published_element = entry.find(f"{ATOM_NS}published")
        updated_element = entry.find(f"{ATOM_NS}updated")

        published_date = self.clean_date(
            published_element.text
            if published_element is not None
            else None
        )

        updated_date = self.clean_date(
            updated_element.text
            if updated_element is not None
            else None
        )

        # AUTHORS AND AFFILIATIONS
        authors = []
        author_affiliations = []

        for author_element in entry.findall(f"{ATOM_NS}author"):
            name_element = author_element.find(f"{ATOM_NS}name")

            if name_element is None or not name_element.text:
                continue

            author_name = name_element.text.strip()

            if not author_name:
                continue

            authors.append(author_name)

            affiliations = [
                element.text.strip()
                for element in author_element.findall(
                    f"{ARXIV_NS}affiliation"
                )
                if element.text and element.text.strip()
            ]

            if affiliations:
                author_affiliations.append({
                    "author": author_name,
                    "affiliations": affiliations,
                })

            if len(authors) >= MAX_ARXIV_AUTHORS:
                break

        # DOI
        doi_element = entry.find(f"{ARXIV_NS}doi")
        doi = self.clean_doi(
            doi_element.text if doi_element is not None else None
        )

        # CATEGORIES
        categories = []

        for category in entry.findall(f"{ATOM_NS}category"):
            term = category.get("term")

            if isinstance(term, str) and term:
                categories.append(term)

        primary_category_element = entry.find(
            f"{ARXIV_NS}primary_category"
        )

        primary_category = (
            primary_category_element.get("term")
            if primary_category_element is not None
            else None
        )

        # JOURNAL REFERENCE
        journal_element = entry.find(f"{ARXIV_NS}journal_ref")
        journal_ref = (
            " ".join(journal_element.text.split())
            if journal_element is not None and journal_element.text
            else None
        )

        # AUTHOR COMMENT
        comment_element = entry.find(f"{ARXIV_NS}comment")
        comment = (
            " ".join(comment_element.text.split())
            if comment_element is not None and comment_element.text
            else None
        )

        # PDF LINK
        pdf_url = None

        for link in entry.findall(f"{ATOM_NS}link"):
            href = link.get("href")

            if not isinstance(href, str):
                continue

            title_attribute = link.get("title", "").lower()
            link_type = link.get("type", "").lower()

            if (
                title_attribute == "pdf"
                or link_type == "application/pdf"
            ):
                pdf_url = self._safe_arxiv_url(href, "/pdf/")

                if pdf_url:
                    break

        metadata = {
            "arxiv_id": arxiv_id,
            "updated_date": updated_date,
            "primary_category": primary_category,
            "categories": categories,
            "journal_ref": journal_ref,
            "comment": comment,
            "pdf_url": pdf_url,
            "author_affiliations": author_affiliations,
            "source_type": "arxiv_preprint",
        }

        return make_result(
            title=title,
            url=arxiv_url,
            source=self.name,
            content=summary,
            content_type="abstract" if summary else "metadata_only",
            date=published_date,
            doi=doi,
            authors=authors,
            language=None,
            metadata=metadata,
        )

    async def search(
        self,
        query: str,
        client: httpx.AsyncClient,
        limit: int = DEFAULT_LIMIT
    ) -> list[dict]:
        """Search arXiv and parse its Atom XML response."""

        query, limit = validate_search_input(query, limit)

        # Keep the query inside a quoted all-fields phrase.
        # Remove embedded quotes so they cannot break the expression.
        safe_query = query.replace('"', " ").strip()
        safe_query = re.sub(r"\s+", " ", safe_query)

        if not safe_query:
            raise ValueError("Search query is empty after normalization.")

        search_expression = f'all:"{safe_query}"'

        params = {
            "search_query": search_expression,
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }

        await self._respect_rate_limit()

        response = await client.get(
            self.API_URL,
            params=params,
            headers={
                **DEFAULT_HEADERS,
                "Accept": "application/atom+xml, application/xml, text/xml",
            },
        )

        response.raise_for_status()

        # Guard against unexpectedly large responses.
        content_length = response.headers.get("content-length")

        if content_length:
            try:
                declared_size = int(content_length)
            except (TypeError, ValueError):
                declared_size = None

            if (
                declared_size is not None
                and declared_size > MAX_ARXIV_RESPONSE_BYTES
            ):
                raise ValueError(
                    "arXiv response exceeded the allowed size."
                )

        xml_content = response.content

        if len(xml_content) > MAX_ARXIV_RESPONSE_BYTES:
            raise ValueError(
                "arXiv response exceeded the allowed size."
            )

        # Reject DTD/entity declarations before XML parsing.
        upper_content = xml_content.upper()

        if b"<!DOCTYPE" in upper_content or b"<!ENTITY" in upper_content:
            raise ValueError(
                "Unsupported XML declaration in arXiv response."
            )

        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError as error:
            raise ValueError(
                "arXiv returned an invalid Atom XML response."
            ) from error

        if root.tag != f"{ATOM_NS}feed":
            raise ValueError(
                "arXiv returned an unexpected XML document."
            )

        # arXiv also represents API errors as Atom feeds.
        # Detect an error feed rather than silently treating it
        # as a successful empty search.
        entries = root.findall(f"{ATOM_NS}entry")

        if not entries:
            feed_title = root.find(f"{ATOM_NS}title")
            error_title = (
                feed_title.text.strip()
                if feed_title is not None and feed_title.text
                else ""
            )

            if error_title.lower().startswith("error"):
                raise ValueError("arXiv returned an API error feed.")

        results = []

        for entry in entries:
            result = self.parse_entry(entry)

            if result is not None:
                results.append(result)

        return results


# ============================================================
# PROVIDER REGISTRY
# ============================================================

# All providers are queried independently. A failure in one
# provider does not prevent successful results from others.
PROVIDERS: list[SourceProvider] = [
    WikipediaProvider(),
    CrossrefProvider(),
    OpenAlexProvider(),
    ArxivProvider(),
]


# ============================================================
# SOURCE IDENTITY AND DEDUPLICATION
# ============================================================

def get_source_identity(result: dict) -> str:
    """
    Build a stable identity for duplicate detection.

    Priority:
        1. Normalized DOI.
        2. Normalized URL.
        3. Provider and normalized title.

    DOI-first identity helps deduplicate Crossref and OpenAlex
    records that describe the same publication.
    """

    doi = result.get("doi")

    if isinstance(doi, str) and doi.strip():
        normalized_doi = re.sub(
            r"^https?://(?:dx\.)?doi\.org/",
            "",
            doi.strip(),
            flags=re.IGNORECASE,
        ).strip().rstrip(".").lower()

        if normalized_doi:
            return f"doi:{normalized_doi}"

    url = normalize_url(result.get("url", ""))

    if url:
        return f"url:{url}"

    provider = result.get(
        "provider",
        result.get("source", "unknown")
    )

    title = re.sub(
        r"\s+",
        " ",
        str(result.get("title", "")).strip().lower()
    )

    return f"title:{str(provider).lower()}:{title}"


def merge_duplicate_results(
    existing: dict,
    incoming: dict
) -> dict:
    """
    Merge duplicate records without discarding useful data.

    - Prefer the longer available content.
    - Preserve the original provider/source compatibility fields.
    - Track all providers that found the record.
    - Merge nested metadata.
    """

    existing_content = existing.get("content", "")
    incoming_content = incoming.get("content", "")

    if not isinstance(existing_content, str):
        existing_content = ""

    if not isinstance(incoming_content, str):
        incoming_content = ""

    existing_provider = existing.get(
        "provider",
        existing.get("source", "unknown")
    )

    incoming_provider = incoming.get(
        "provider",
        incoming.get("source", "unknown")
    )

    providers = existing.get("providers", [])

    if not isinstance(providers, list):
        providers = []

    if existing_provider not in providers:
        providers.append(existing_provider)

    if incoming_provider not in providers:
        providers.append(incoming_provider)

    # Prefer the record with longer comparable text.
    if len(incoming_content.strip()) > len(existing_content.strip()):
        for key, value in incoming.items():
            if key in ("provider", "source", "providers", "metadata"):
                continue

            if value is not None and value != "":
                existing[key] = value

    else:
        # Fill missing scalar fields without replacing good values.
        for key, value in incoming.items():
            if key in (
                "content",
                "metadata",
                "provider",
                "source",
                "providers",
            ):
                continue

            if existing.get(key) in (None, "") and value not in (None, ""):
                existing[key] = value

    # Merge metadata, preserving non-empty existing values.
    existing_metadata = existing.get("metadata")
    incoming_metadata = incoming.get("metadata")

    if not isinstance(existing_metadata, dict):
        existing_metadata = {}

    if isinstance(incoming_metadata, dict):
        for key, value in incoming_metadata.items():
            if value in (None, "", []):
                existing_metadata.setdefault(key, value)
                continue

            if existing_metadata.get(key) in (None, "", []):
                existing_metadata[key] = value

    existing["metadata"] = existing_metadata
    existing["providers"] = providers

    return existing


# ============================================================
# PROVIDER MANAGER
# ============================================================

async def _search_with_client(
    query: str,
    limit_per_provider: int,
    client: httpx.AsyncClient,
) -> dict:
    """
    Execute all registered providers.

    Features:
        - Sequential provider execution.
        - Provider-level failure isolation.
        - URL normalization.
        - DOI, URL and title fallback deduplication.
        - Duplicate metadata merging.
        - Comparable and metadata-only separation.
        - Provider provenance tracking for duplicate records.
    """

    query, limit_per_provider = validate_search_input(
        query,
        limit_per_provider
    )

    all_results_by_identity = {}
    providers_checked = []
    provider_errors = []

    for provider in PROVIDERS:
        providers_checked.append(provider.name)

        try:
            provider_results = await provider.search(
                query,
                client,
                limit_per_provider
            )

            if not isinstance(provider_results, list):
                continue

            for result in provider_results:
                if not isinstance(result, dict):
                    continue

                result = dict(result)
                result["url"] = normalize_url(result.get("url", ""))

                result.setdefault("provider", provider.name)
                result.setdefault("source", provider.name)

                providers = result.get("providers", [])

                if not isinstance(providers, list):
                    providers = []

                if result["provider"] not in providers:
                    providers.append(result["provider"])

                result["providers"] = providers

                identity = get_source_identity(result)

                if identity in all_results_by_identity:
                    all_results_by_identity[identity] = (
                        merge_duplicate_results(
                            all_results_by_identity[identity],
                            result
                        )
                    )
                else:
                    all_results_by_identity[identity] = result

        except Exception as error:
            # Keep errors generic. Never expose request details,
            # credentials, or untrusted provider response bodies.
            provider_errors.append({
                "provider": provider.name,
                "error": type(error).__name__,
            })

    all_results = list(all_results_by_identity.values())

    comparable_results = [
        result
        for result in all_results
        if (
            isinstance(result.get("content"), str)
            and result["content"].strip()
        )
    ]

    reference_results = [
        result
        for result in all_results
        if not (
            isinstance(result.get("content"), str)
            and result["content"].strip()
        )
    ]

    return {
        "query": query,
        "providers_checked": providers_checked,
        "result_count": len(all_results),
        "results": all_results,
        "comparable_result_count": len(comparable_results),
        "comparable_results": comparable_results,
        "reference_result_count": len(reference_results),
        "reference_results": reference_results,
        "provider_errors": provider_errors,
    }


# ============================================================
# PUBLIC SEARCH FUNCTION
# ============================================================

async def search_sources(
    query: str,
    limit_per_provider: int = DEFAULT_LIMIT,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """
    Main public function for external source discovery.

    Example:
        result = await search_sources(
            "artificial intelligence",
            limit_per_provider=5
        )

    An optional HTTPX client can be injected for tests
    or application-level client reuse.
    """

    query, limit_per_provider = validate_search_input(
        query,
        limit_per_provider
    )

    if client is not None:
        return await _search_with_client(
            query,
            limit_per_provider,
            client
        )

    async with httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT,
        headers=DEFAULT_HEADERS,
        follow_redirects=True,
    ) as new_client:
        return await _search_with_client(
            query,
            limit_per_provider,
            new_client
        )
