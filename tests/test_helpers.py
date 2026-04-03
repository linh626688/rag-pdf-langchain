"""
Tests for utils/helpers.py

US-03: Users want to know which page the answer came from.
"""
import pytest
from langchain_core.documents import Document
from utils.helpers import get_sources_citation


class TestGetSourcesCitation:
    """Tests for the get_sources_citation() citation formatter."""

    # ------------------------------------------------------------------
    # US-03: Hiển thị số trang nguồn trong câu trả lời
    # ------------------------------------------------------------------

    def test_returns_empty_string_for_empty_list(self):
        """US-03: No sources → no citation text."""
        assert get_sources_citation([]) == ""

    def test_returns_empty_string_for_none_like_falsy(self):
        """US-03: Falsy input → no citation text."""
        assert get_sources_citation(None) == ""

    def test_single_page_citation(self):
        """US-03: Single-page source returns correctly formatted citation."""
        docs = [Document(page_content="content", metadata={"page": 0})]
        result = get_sources_citation(docs)
        assert "Page 1" in result

    def test_converts_zero_indexed_to_one_indexed(self):
        """
        US-03: PyPDFLoader uses 0-based page index.
        Citation must display 1-based page numbers for users.
        """
        docs = [
            Document(page_content="p0", metadata={"page": 0}),
            Document(page_content="p4", metadata={"page": 4}),
        ]
        result = get_sources_citation(docs)
        assert "Page 1" in result
        assert "Page 5" in result
        # Raw 0-indexed numbers must NOT appear as citation labels
        assert "Page 0" not in result
        assert "Page 4" not in result

    def test_deduplicates_repeated_pages(self):
        """US-03: Multiple chunks from the same page produce one citation entry."""
        docs = [
            Document(page_content="chunk 1", metadata={"page": 1}),
            Document(page_content="chunk 2", metadata={"page": 1}),
            Document(page_content="chunk 3", metadata={"page": 1}),
        ]
        result = get_sources_citation(docs)
        assert result.count("Page 2") == 1

    def test_multiple_pages_sorted_numerically(self):
        """US-03: Pages from multiple sources are sorted in ascending order."""
        docs = [
            Document(page_content="c", metadata={"page": 9}),
            Document(page_content="c", metadata={"page": 2}),
            Document(page_content="c", metadata={"page": 0}),
        ]
        result = get_sources_citation(docs)
        # Pages should appear in order: 1, 3, 10
        page1_pos = result.index("Page 1")
        page3_pos = result.index("Page 3")
        page10_pos = result.index("Page 10")
        assert page1_pos < page3_pos < page10_pos

    def test_citation_contains_bilingual_label(self):
        """US-03: Citation label must be bilingual (Vietnamese + English)."""
        docs = [Document(page_content="c", metadata={"page": 0})]
        result = get_sources_citation(docs)
        assert "Nguồn trích dẫn" in result
        assert "Sources" in result

    def test_citation_starts_with_newlines(self):
        """US-03: Citation is visually separated from the answer text."""
        docs = [Document(page_content="c", metadata={"page": 0})]
        result = get_sources_citation(docs)
        assert result.startswith("\n\n")

    def test_documents_without_page_metadata_produce_no_citation(self):
        """US-03: Documents missing page metadata are silently ignored."""
        docs = [Document(page_content="c", metadata={"source": "file.pdf"})]
        result = get_sources_citation(docs)
        assert result == ""

    def test_mixed_metadata_only_cites_pages_with_metadata(self):
        """US-03: Only docs that carry page metadata contribute to citations."""
        docs = [
            Document(page_content="has page", metadata={"page": 2}),
            Document(page_content="no page", metadata={"source": "file.pdf"}),
        ]
        result = get_sources_citation(docs)
        assert "Page 3" in result

    def test_large_page_numbers_sorted_correctly(self):
        """US-03: Sorting must be numeric, not lexicographic (Page 10 > Page 9)."""
        docs = [
            Document(page_content="c", metadata={"page": 9}),   # → Page 10
            Document(page_content="c", metadata={"page": 10}),  # → Page 11
        ]
        result = get_sources_citation(docs)
        pos10 = result.index("Page 10")
        pos11 = result.index("Page 11")
        assert pos10 < pos11

    def test_returns_string_type(self):
        """get_sources_citation must always return a str."""
        docs = [Document(page_content="c", metadata={"page": 0})]
        assert isinstance(get_sources_citation(docs), str)
        assert isinstance(get_sources_citation([]), str)
