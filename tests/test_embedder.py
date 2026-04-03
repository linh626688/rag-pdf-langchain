"""
Tests for rag/embedder.py

US-01: PDF is embedded and stored so it can be searched.
US-02: Retriever must return top-k relevant chunks for a user query.
"""
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document


class TestGetVectorstore:
    """Tests for get_vectorstore()."""

    def test_creates_vectorstore_from_documents(self, sample_documents):
        """
        US-01: When documents are passed after PDF upload,
        a new vectorstore is created from those document chunks.
        """
        mock_vs = MagicMock()

        with patch("rag.embedder.GoogleGenerativeAIEmbeddings"), \
             patch("rag.embedder.Chroma") as MockChroma:
            MockChroma.from_documents.return_value = mock_vs

            from rag.embedder import get_vectorstore
            result = get_vectorstore(documents=sample_documents)

        MockChroma.from_documents.assert_called_once()
        assert result is mock_vs

    def test_creates_vectorstore_with_correct_persist_dir(self, sample_documents):
        """
        US-01: Vectorstore must be persisted to disk so it survives page reloads.
        PRD specifies persist_directory='chroma_db'.
        """
        with patch("rag.embedder.GoogleGenerativeAIEmbeddings"), \
             patch("rag.embedder.Chroma") as MockChroma:
            MockChroma.from_documents.return_value = MagicMock()

            from rag.embedder import get_vectorstore, CHROMA_PERSIST_DIR
            get_vectorstore(documents=sample_documents)

        _, kwargs = MockChroma.from_documents.call_args
        assert kwargs.get("persist_directory") == CHROMA_PERSIST_DIR

    def test_loads_existing_vectorstore_when_no_documents(self):
        """
        US-01: When no documents are passed (query time), the existing
        persisted vectorstore is loaded rather than re-creating it.
        """
        mock_vs = MagicMock()

        with patch("rag.embedder.GoogleGenerativeAIEmbeddings"), \
             patch("rag.embedder.Chroma") as MockChroma:
            MockChroma.return_value = mock_vs

            from rag.embedder import get_vectorstore
            result = get_vectorstore()

        # Should call Chroma() directly (load), not Chroma.from_documents (create)
        MockChroma.assert_called_once()
        MockChroma.from_documents.assert_not_called()
        assert result is mock_vs

    def test_uses_gemini_embedding_model(self, sample_documents):
        """
        US-02: PRD specifies GoogleGenerativeAIEmbeddings with
        model='models/gemini-embedding-001'.
        """
        with patch("rag.embedder.GoogleGenerativeAIEmbeddings") as MockEmbed, \
             patch("rag.embedder.Chroma") as MockChroma:
            MockChroma.from_documents.return_value = MagicMock()

            from rag.embedder import get_vectorstore
            get_vectorstore(documents=sample_documents)

        MockEmbed.assert_called_once_with(model="models/gemini-embedding-001")

    def test_passes_documents_to_chroma(self, sample_documents):
        """US-01: All document chunks must be stored in ChromaDB after PDF upload."""
        with patch("rag.embedder.GoogleGenerativeAIEmbeddings"), \
             patch("rag.embedder.Chroma") as MockChroma:
            MockChroma.from_documents.return_value = MagicMock()

            from rag.embedder import get_vectorstore
            get_vectorstore(documents=sample_documents)

        _, kwargs = MockChroma.from_documents.call_args
        assert kwargs.get("documents") == sample_documents or \
               MockChroma.from_documents.call_args[0][0] == sample_documents


class TestGetRetriever:
    """Tests for get_retriever()."""

    def test_returns_retriever(self):
        """US-02: get_retriever must return a retriever that can be queried."""
        mock_retriever = MagicMock()
        mock_vs = MagicMock()
        mock_vs.as_retriever.return_value = mock_retriever

        with patch("rag.embedder.get_vectorstore", return_value=mock_vs):
            from rag.embedder import get_retriever
            result = get_retriever()

        assert result is mock_retriever

    def test_retriever_configured_with_k_equals_4(self):
        """
        US-02: PRD specifies k=4 — the retriever must return the top 4
        most relevant chunks so answers are well-supported.
        """
        mock_vs = MagicMock()
        mock_vs.as_retriever.return_value = MagicMock()

        with patch("rag.embedder.get_vectorstore", return_value=mock_vs):
            from rag.embedder import get_retriever
            get_retriever()

        mock_vs.as_retriever.assert_called_once_with(search_kwargs={"k": 4})

    def test_retriever_uses_persistent_vectorstore(self):
        """US-02: Retriever loads from persistent storage, not an empty store."""
        mock_vs = MagicMock()

        with patch("rag.embedder.get_vectorstore", return_value=mock_vs) as mock_get_vs:
            from rag.embedder import get_retriever
            get_retriever()

        # get_vectorstore called with no documents → loads existing index
        mock_get_vs.assert_called_once_with()
