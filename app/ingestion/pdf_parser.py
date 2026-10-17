from pathlib import Path
import pymupdf

def extract_document(file_path: str) -> dict:
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    pages = []

    with pymupdf.open(path) as document:
        for page_index in range(document.page_count):

            page = document.load_page(page_index)
            
            page_number = page_index + 1

            extracted_text = str(page.get_text("text", sort=True))

            lines = [
                {
                    "line_number": line_number,
                    "text": line.strip(),
                }
                for line_number, line in enumerate(
                    extracted_text.splitlines(), start=1
                )
                if line.strip()
            ]

            pages.append({
                "page_number": page_number,
                "text": extracted_text,
                "lines": lines,
            })

    return {
        "document_name": path.name,
        "page_count": len(pages),
        "pages": pages,
    }