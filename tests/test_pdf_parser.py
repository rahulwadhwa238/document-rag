from app.ingestion.pdf_parser import extract_document


def test_extract_document():
    document = extract_document("data/documents/sample.pdf")

    assert document["document_name"] == "sample.pdf"
    assert document["page_count"] == 5
    assert len(document["pages"]) == 5

    first_page = document["pages"][0]

    assert first_page["page_number"] == 1
    assert len(first_page["lines"]) > 0
    assert all(
        line["text"].strip()
        for line in first_page["lines"]
    )