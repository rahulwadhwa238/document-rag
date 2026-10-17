
def chunk_document(
    document: dict,
    space_id: str,
    document_id: str,
    max_lines: int = 12,
    overlap_lines: int = 2,
) -> list[dict]:
    if max_lines <= 0:
        raise ValueError("max_lines must be positive")

    if overlap_lines < 0 or overlap_lines >= max_lines:
        raise ValueError(
            "overlap_lines must be non-negative and smaller than max_lines"
        )

    chunks = []
    chunk_number = 0

    for page in document["pages"]:
        lines = page["lines"]

        start = 0

        while start < len(lines):
            selected_lines = lines[start : start + max_lines]

            if not selected_lines:
                break

            chunk_number += 1

            chunks.append({
                "chunk_id": f"{document_id}_chunk_{chunk_number}",
                "space_id": space_id,
                "document_id": document_id,
                "document_name": document["document_name"],
                "page_number": page["page_number"],
                "line_start": selected_lines[0]["line_number"],
                "line_end": selected_lines[-1]["line_number"],
                "text": "\n".join(
                    line["text"] for line in selected_lines
                ),
            })

            if start + max_lines >= len(lines):
                break

            start += max_lines - overlap_lines

    return chunks