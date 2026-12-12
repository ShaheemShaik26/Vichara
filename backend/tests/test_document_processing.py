from app.services.document_service import normalize_text, segment_text, detect_section


def test_normalize_preserves_citations():
    text = "sec. 21 is part of Article 21.\r\n\r\nThe court held  it."
    normalized = normalize_text(text)
    assert "Section 21" in normalized
    assert "Article 21" in normalized


def test_segment_text_overlaps_and_preserves_sections():
    text = "\n\n".join([f"This is paragraph {i} concerning the court reasoning and judgment." for i in range(20)])
    chunks = segment_text("doc", text, chunk_size=20, overlap=3)
    assert len(chunks) >= 2
    assert all(chunk["document_id"] == "doc" for chunk in chunks)
    assert all(chunk["char_end"] >= chunk["char_start"] for chunk in chunks)


def test_section_detection():
    assert detect_section("The appellant arguments explain the issue.") == "appellant_arguments"
