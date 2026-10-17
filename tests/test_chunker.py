
import pytest

from app.ingestion.chunker import chunk_document


def make_document(page_lines, name="sample.pdf"):
    pages = [
        {
            "page_number": page_number,
            "lines": [
                {"line_number": line_number, "text": text}
                for line_number, text in enumerate(lines, start=1)
            ],
        }
        for page_number, lines in enumerate(page_lines, start=1)
    ]

    return {
        "document_name": name,
        "page_count": len(pages),
        "pages": pages,
    }


def test_chunk_size_and_overlap():
    document = make_document([
        [f"Line {i}" for i in range(1, 8)]
    ])

    chunks = chunk_document(
        document,
        space_id="space_a",
        document_id="doc_1",
        max_lines=4,
        overlap_lines=1,
    )

    assert len(chunks) == 2
    assert chunks[0]["text"].splitlines() == [
        "Line 1", "Line 2", "Line 3", "Line 4"
    ]
    assert chunks[1]["text"].splitlines() == [
        "Line 4", "Line 5", "Line 6", "Line 7"
    ]


def test_chunk_metadata():
    document = make_document([["Alpha", "Beta", "Gamma"]])

    chunks = chunk_document(
        document, "space_a", "doc_1", max_lines=3
    )

    assert chunks[0]["space_id"] == "space_a"
    assert chunks[0]["document_id"] == "doc_1"
    assert chunks[0]["document_name"] == "sample.pdf"
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["line_start"] == 1
    assert chunks[0]["line_end"] == 3


def test_chunks_do_not_cross_pages():
    document = make_document([
        ["Page one text"],
        ["Page two text"],
    ])

    chunks = chunk_document(
        document, "space_a", "doc_2"
    )

    assert len(chunks) == 2
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2


@pytest.mark.parametrize(
    "max_lines,overlap_lines",
    [
        (0, 0),
        (-1, 0),
        (4, -1),
        (4, 4),
        (4, 5),
    ],
)
def test_invalid_chunk_configuration(max_lines, overlap_lines):
    document = make_document([["Example"]])

    with pytest.raises(ValueError):
        chunk_document(
            document,
            "space_a",
            "doc_3",
            max_lines=max_lines,
            overlap_lines=overlap_lines,
        )
