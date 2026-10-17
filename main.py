import json

from app.ingestion.pdf_parser import extract_document
from app.ingestion.chunker import chunk_document
from app.retrieval.embedding_service import EmbeddingService
from app.retrieval.retriever import SemanticRetriever

PDF_PATH = "data/documents/sample.pdf"


def main():
    document = extract_document(PDF_PATH)
    
    chunks = chunk_document(
        document=document,
        space_id="space_demo",
        document_id="doc_sample",
        max_lines=12,
        overlap_lines=2,
    )

    embedding_service = EmbeddingService()

    retriever = SemanticRetriever(embedding_service)

    query = "Whose height is short, Giraffe or Lion?"

    results = retriever.search(
        query=query,
        chunks=chunks,
        space_id="space_demo"
    )

    print(f"\nQuery: {query}")
    print("\nTop matching passages:")

    if not results:
        print("No sufficiently relevant passages found.")
    else:
        for result in results:
            print("-" * 60)
            print(f"Document: {result['document_name']}")
            print(f"Page: {result['page_number']}")
            print(f"Lines: {result['line_start']}-{result['line_end']}")
            print(f"Similarity: {result['score']:.4f}")
            print(result["text"])

    output_path = "data/processed/sample.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=2)

    print(f"\nProcessed document saved to: {output_path}")

if __name__ == "__main__":
    main()