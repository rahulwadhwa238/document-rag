import pymupdf
from app.ingestion.pdf_parser import extract_document

def test_extract_document(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    # Generate a small test PDF locally.
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "Document RAG test content",
        )
        pdf.save(pdf_path)

    document = extract_document(str(pdf_path))

    assert document["document_name"] == "sample.pdf"
    assert document["page_count"] == 1
    assert document["pages"][0]["page_number"] == 1
    assert "Document RAG test content" in document["pages"][0]["text"]
