
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
)

from fastapi.middleware.cors import CORSMiddleware

from backend.document_reader import extract_text
from backend.similarity import compare_documents
from backend.external_plagiarism import check_external_sources


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

API_VERSION = "2.1.0"

app = FastAPI(
    title="EasyBee API",
    description=(
        "EasyBee document similarity, external plagiarism "
        "discovery and analysis engine."
    ),
    version=API_VERSION,
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

# Local development origins.
# Add your exact Firebase Hosting domain before deployment.

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# UPLOAD CONFIGURATION
# ============================================================

MAX_FILE_SIZE = 10 * 1024 * 1024


# ============================================================
# BASIC ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "name": "EasyBee",
        "version": API_VERSION,
        "status": "online",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "EasyBee API",
        "version": API_VERSION,
    }


# ============================================================
# DOCUMENT UPLOAD AND EXTRACTION
# ============================================================

async def read_uploaded_document(
    file: UploadFile,
    label: str,
) -> str:
    """
    Read and extract text from an uploaded document.

    Enforces the 10 MB upload limit before extraction.
    """

    if not file.filename:
        raise ValueError(
            f"{label} needs a filename."
        )

    if (
        file.size is not None
        and file.size > MAX_FILE_SIZE
    ):
        raise ValueError(
            f"{label} exceeds the 10 MB limit."
        )

    content = await file.read(
        MAX_FILE_SIZE + 1
    )

    if len(content) > MAX_FILE_SIZE:
        raise ValueError(
            f"{label} exceeds the 10 MB limit."
        )

    return extract_text(
        file.filename,
        content,
    )


# ============================================================
# DOCUMENT-TO-DOCUMENT SIMILARITY
# ============================================================

@app.post("/api/similarity")
async def document_similarity(
    document_a: UploadFile = File(...),
    document_b: UploadFile = File(...),
):
    """
    Compare two uploaded documents.

    This endpoint does not send document content
    to external search providers.
    """

    try:

        text_a = await read_uploaded_document(
            document_a,
            "Document A",
        )

        text_b = await read_uploaded_document(
            document_b,
            "Document B",
        )

        result = compare_documents(
            text_a,
            text_b,
        )

        return {
            "success": True,

            "documents": {
                "document_a": document_a.filename,
                "document_b": document_b.filename,
            },

            "result": result,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred "
                "while comparing documents."
            ),
        )

    finally:
        await document_a.close()
        await document_b.close()


# ============================================================
# EXTERNAL-SOURCE PLAGIARISM CHECK
# ============================================================

@app.post("/api/plagiarism-check")
async def external_plagiarism_check(
    document: UploadFile = File(...),

    # Users must explicitly agree before external searches.
    external_search_consent: bool = Form(False),

    # Search configuration.
    max_queries: int = Form(3),

    limit_per_provider: int = Form(5),

    max_source_comparisons: int = Form(10),
):
    """
    Search external sources and compare retrieved text
    against an uploaded document.

    Important:
        Document excerpts are sent to external search
        providers when the user gives consent.

    Returns:
        - Search queries.
        - Discovered external sources.
        - Source-by-source comparison results.
        - Matching passages and phrases.
        - Metadata-only references.
        - Provider errors.
    """

    try:

        # ----------------------------------------------------
        # 1. REQUIRE EXPLICIT CONSENT
        # ----------------------------------------------------

        if external_search_consent is not True:

            raise HTTPException(
                status_code=400,
                detail=(
                    "External search requires your consent. "
                    "Selected document excerpts will be sent "
                    "to external search providers."
                ),
            )

        # ----------------------------------------------------
        # 2. EXTRACT DOCUMENT TEXT
        # ----------------------------------------------------

        document_text = await read_uploaded_document(
            document,
            "Document",
        )

        # ----------------------------------------------------
        # 3. RUN EXTERNAL PLAGIARISM WORKFLOW
        # ----------------------------------------------------

        result = await check_external_sources(
            document_text=document_text,
            max_queries=max_queries,
            limit_per_provider=limit_per_provider,
            max_source_comparisons=max_source_comparisons,
        )

        # ----------------------------------------------------
        # 4. RETURN RESULTS
        # ----------------------------------------------------

        return {
            "success": True,

            "document": {
                "filename": document.filename,
                "extracted_characters": len(document_text),
            },

            "result": result,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred "
                "during the external plagiarism check."
            ),
        )

    finally:
        await document.close()
