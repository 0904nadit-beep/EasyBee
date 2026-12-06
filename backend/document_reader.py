
from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}
MAX_EXTRACTED_CHARACTERS = 1_000_000
MAX_PDF_PAGES = 300


def extract_text(filename: str, file_bytes: bytes) -> str:
    if not filename:
        raise ValueError("The uploaded file has no filename.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported format. Upload TXT, PDF or DOCX.")

    if not file_bytes:
        raise ValueError("The uploaded document is empty.")

    try:
        if extension == ".txt":
            text = file_bytes.decode("utf-8-sig", errors="replace")

        elif extension == ".pdf":
            reader = PdfReader(BytesIO(file_bytes), strict=False)

            if reader.is_encrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            if len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError(
                    f"PDF exceeds the {MAX_PDF_PAGES}-page limit."
                )

            pages = []

            for page in reader.pages:
                pages.append(page.extract_text() or "")

            text = "\n".join(pages)

        else:
            document = Document(BytesIO(file_bytes))

            paragraphs = [
                paragraph.text
                for paragraph in document.paragraphs
            ]

            tables = []

            for table in document.tables:
                for row in table.rows:
                    for cell in row.cells:
                        tables.append(cell.text)

            text = "\n".join(paragraphs + tables)

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            "Could not read this document. Check that the file is valid "
            "and is not damaged."
        ) from error

    text = text.strip()

    if not text:
        raise ValueError(
            "No readable text found. The PDF might be scanned."
        )

    if len(text) > MAX_EXTRACTED_CHARACTERS:
        raise ValueError(
            "The extracted document is too large to process."
        )

    return text
