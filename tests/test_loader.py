"""
Tests for rag/loader.py

US-01: Users want to upload PDF files for the chatbot to read content.
"""
import os
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from rag.loader import load_and_split_pdf


def _make_mock_doc(page_content: str, page: int = 0, source: str = "test.pdf") -> Document:
    return Document(page_content=page_content, metadata={"page": page, "source": source})


class TestLoadAndSplitPDF:
    """Tests for load_and_split_pdf()."""

    # ------------------------------------------------------------------
    # US-01: Upload PDF → parse → return chunks
    # ------------------------------------------------------------------

    def test_returns_list_of_documents(self, mock_uploaded_file):
        """US-01: Processing a valid PDF must return a non-empty list of Documents."""
        raw_pages = [_make_mock_doc("Hello World from page 1.", page=0)]

        with patch("rag.loader.PyPDFLoader") as MockLoader:
            MockLoader.return_value.load.return_value = raw_pages
            result = load_and_split_pdf(mock_uploaded_file)

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(doc, Document) for doc in result)

    def test_preserves_page_metadata(self, mock_uploaded_file):
        """US-01 / US-03: Each chunk must carry page metadata for citation purposes."""
        raw_pages = [
            _make_mock_doc("Content on page one.", page=0),
            _make_mock_doc("Content on page two.", page=1),
        ]

        with patch("rag.loader.PyPDFLoader") as MockLoader:
            MockLoader.return_value.load.return_value = raw_pages
            result = load_and_split_pdf(mock_uploaded_file)

        pages_in_result = {doc.metadata.get("page") for doc in result}
        assert 0 in pages_in_result
        assert 1 in pages_in_result

    def test_chunk_size_does_not_exceed_limit(self, mock_uploaded_file):
        """
        US-01: PRD specifies chunk_size=1000.
        No resulting chunk's content should exceed that limit.
        """
        long_text = "A" * 3000  # Intentionally longer than chunk_size
        raw_pages = [_make_mock_doc(long_text, page=0)]

        with patch("rag.loader.PyPDFLoader") as MockLoader:
            MockLoader.return_value.load.return_value = raw_pages
            result = load_and_split_pdf(mock_uploaded_file)

        for doc in result:
            assert len(doc.page_content) <= 1200, (
                f"Chunk too large: {len(doc.page_content)} chars"
            )

    def test_long_pdf_produces_multiple_chunks(self, mock_uploaded_file):
        """US-01: A large PDF must be split into multiple chunks for retrieval."""
        long_text = "Word " * 600  # ~3000 chars → at least 3 chunks
        raw_pages = [_make_mock_doc(long_text, page=0)]

        with patch("rag.loader.PyPDFLoader") as MockLoader:
            MockLoader.return_value.load.return_value = raw_pages
            result = load_and_split_pdf(mock_uploaded_file)

        assert len(result) > 1

    def test_temp_file_is_cleaned_up_on_success(self, mock_uploaded_file):
        """
        US-01: Temporary disk files created during upload processing must be
        deleted after loading to avoid disk leaks.
        """
        raw_pages = [_make_mock_doc("Some content", page=0)]
        captured_paths = []

        original_namedtemp = __import__("tempfile").NamedTemporaryFile

        def capturing_tempfile(*args, **kwargs):
            tmp = original_namedtemp(*args, **kwargs)
            captured_paths.append(tmp.name)
            return tmp

        with patch("rag.loader.PyPDFLoader") as MockLoader, \
             patch("tempfile.NamedTemporaryFile", side_effect=capturing_tempfile):
            MockLoader.return_value.load.return_value = raw_pages
            load_and_split_pdf(mock_uploaded_file)

        for path in captured_paths:
            assert not os.path.exists(path), f"Temp file not cleaned up: {path}"

    def test_temp_file_is_cleaned_up_on_loader_error(self, mock_uploaded_file):
        """
        US-01: Temp file must also be cleaned up if PyPDFLoader raises an exception,
        so corrupted/invalid uploads don't leave orphaned files.
        """
        captured_paths = []
        original_namedtemp = __import__("tempfile").NamedTemporaryFile

        def capturing_tempfile(*args, **kwargs):
            tmp = original_namedtemp(*args, **kwargs)
            captured_paths.append(tmp.name)
            return tmp

        with patch("rag.loader.PyPDFLoader") as MockLoader, \
             patch("tempfile.NamedTemporaryFile", side_effect=capturing_tempfile):
            MockLoader.return_value.load.side_effect = Exception("Corrupt PDF")
            with pytest.raises(Exception):
                load_and_split_pdf(mock_uploaded_file)

        for path in captured_paths:
            assert not os.path.exists(path), f"Temp file not cleaned up after error: {path}"

    def test_reads_uploaded_file_bytes(self, mock_uploaded_file):
        """US-01: The loader must call getvalue() on the UploadedFile to access its bytes."""
        raw_pages = [_make_mock_doc("content", page=0)]

        with patch("rag.loader.PyPDFLoader") as MockLoader:
            MockLoader.return_value.load.return_value = raw_pages
            load_and_split_pdf(mock_uploaded_file)

        mock_uploaded_file.getvalue.assert_called_once()

    def test_multipage_pdf_all_pages_represented(self, mock_uploaded_file):
        """US-01: All pages from the PDF must be present in the output chunks."""
        raw_pages = [
            _make_mock_doc("Page 1 content.", page=0),
            _make_mock_doc("Page 2 content.", page=1),
            _make_mock_doc("Page 3 content.", page=2),
        ]

        with patch("rag.loader.PyPDFLoader") as MockLoader:
            MockLoader.return_value.load.return_value = raw_pages
            result = load_and_split_pdf(mock_uploaded_file)

        pages = {doc.metadata["page"] for doc in result}
        assert {0, 1, 2}.issubset(pages)

    def test_pdf_loader_receives_temp_file_path(self, mock_uploaded_file):
        """US-01: PyPDFLoader must be initialised with a real file path, not a file object."""
        raw_pages = [_make_mock_doc("content", page=0)]

        with patch("rag.loader.PyPDFLoader") as MockLoader:
            MockLoader.return_value.load.return_value = raw_pages
            load_and_split_pdf(mock_uploaded_file)

        call_args = MockLoader.call_args
        path_arg = call_args[0][0]
        assert isinstance(path_arg, str)
        assert path_arg.endswith(".pdf")
