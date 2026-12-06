
import asyncio

from backend.source_providers import search_sources


# ============================================================
# CONFIGURATION
# ============================================================

SEARCH_QUERY = "artificial intelligence"
RESULTS_PER_PROVIDER = 3


# ============================================================
# DISPLAY HELPERS
# ============================================================

def display_result(index: int, result: dict) -> None:
    """Print one source result without assuming optional fields exist."""

    title = result.get("title") or "Untitled"
    url = result.get("url") or "No URL"
    provider = result.get("provider") or "Unknown"
    published_date = result.get("published_date") or result.get("date")
    doi = result.get("doi")
    content_type = result.get("content_type") or "Unknown"
    content = result.get("content") or ""

    print(f"\n--- Result {index} ---")
    print(f"Provider: {provider}")
    print(f"Title: {title}")
    print(f"URL: {url}")
    print(f"Date: {published_date}")
    print(f"DOI: {doi}")
    print(f"Content type: {content_type}")

    preview = " ".join(str(content).split())

    if preview:
        print(f"Content preview: {preview[:350]}")
    else:
        print("Content preview: [No accessible text]")


def display_provider_error(error) -> None:
    """Safely display provider errors using the available error fields."""

    if isinstance(error, dict):
        provider = error.get("provider") or "Unknown provider"

        message = (
            error.get("error")
            or error.get("message")
            or error.get("detail")
            or "Unknown error"
        )
    else:
        provider = "Unknown provider"
        message = str(error)

    print(f"- {provider}: {message}")


# ============================================================
# MAIN LIVE TEST
# ============================================================

async def main() -> None:
    print("EasyBee - Live Source Provider Test")
    print("=" * 45)

    print(f"\nSearch query: {SEARCH_QUERY}")
    print(f"Results per provider: {RESULTS_PER_PROVIDER}")

    try:
        result = await search_sources(
            SEARCH_QUERY,
            limit_per_provider=RESULTS_PER_PROVIDER,
        )

    except Exception as exc:
        print("\nThe source search failed.")
        print(f"Error type: {type(exc).__name__}")
        print(f"Error details: {exc}")
        raise

    if not isinstance(result, dict):
        raise TypeError(
            "search_sources() did not return a dictionary."
        )

    # --------------------------------------------------------
    # PROVIDERS CHECKED
    # --------------------------------------------------------

    providers_checked = result.get("providers_checked") or []

    print("\nProviders checked:")

    if providers_checked:
        for provider in providers_checked:
            print(f"- {provider}")
    else:
        print("- No provider information returned")

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    results = result.get("results") or []

    total_results = result.get(
        "result_count",
        len(results),
    )

    print(f"\nTotal results: {total_results}")

    for index, item in enumerate(results, start=1):
        if isinstance(item, dict):
            display_result(index, item)
        else:
            print(f"\n--- Result {index} ---")
            print(f"Unexpected result format: {item!r}")

    # --------------------------------------------------------
    # RESULT CATEGORIES
    # --------------------------------------------------------

    comparable_count = result.get("comparable_result_count")
    reference_count = result.get("reference_result_count")

    if comparable_count is not None:
        print(f"\nComparable results: {comparable_count}")

    if reference_count is not None:
        print(f"Reference results: {reference_count}")

    # --------------------------------------------------------
    # PROVIDER ERRORS
    # --------------------------------------------------------

    provider_errors = (
        result.get("provider_errors")
        or result.get("errors")
        or []
    )

    print("\nProvider errors:")

    if provider_errors:
        for error in provider_errors:
            display_provider_error(error)
    else:
        print("None")

    # --------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------

    print("\n" + "=" * 45)

    if provider_errors:
        print(
            "Test completed with provider errors. "
            "Check the messages above."
        )
    elif not results:
        print(
            "Test completed, but no sources were returned."
        )
    else:
        print(
            f"Test completed successfully: "
            f"{len(results)} source results returned."
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())
