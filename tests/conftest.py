"""
Shared fixtures for DocChat test suite.
"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.documents import Document

RESOURCES_DIR = Path(__file__).parent / "resources"


# Minimal valid PDF bytes for testing
MINIMAL_PDF_BYTES = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
    b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
    b"4 0 obj<</Length 44>>stream\n"
    b"BT /F1 12 Tf 100 700 Td (Hello World) Tj ET\n"
    b"endstream\nendobj\n"
    b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
    b"xref\n0 6\n"
    b"0000000000 65535 f \n"
    b"0000000009 00000 n \n"
    b"0000000058 00000 n \n"
    b"0000000115 00000 n \n"
    b"0000000266 00000 n \n"
    b"0000000360 00000 n \n"
    b"trailer<</Size 6/Root 1 0 R>>\n"
    b"startxref\n441\n%%EOF"
)


@pytest.fixture
def sample_pdf_path():
    """Path to the minimal sample PDF resource file."""
    return RESOURCES_DIR / "sample.pdf"


@pytest.fixture
def mock_uploaded_file():
    """Mock Streamlit UploadedFile object."""
    mock_file = MagicMock()
    mock_file.name = "test.pdf"
    mock_file.getvalue.return_value = MINIMAL_PDF_BYTES
    return mock_file


@pytest.fixture
def sample_documents():
    """Sample Document chunks simulating processed PDF pages."""
    return [
        Document(
            page_content="This is page 1 content about Python programming.",
            metadata={"page": 0, "source": "test.pdf"},
        ),
        Document(
            page_content="This is page 2 content about LangChain framework.",
            metadata={"page": 1, "source": "test.pdf"},
        ),
        Document(
            page_content="This is also page 2 content, second chunk.",
            metadata={"page": 1, "source": "test.pdf"},
        ),
        Document(
            page_content="This is page 5 content about RAG pipeline.",
            metadata={"page": 4, "source": "test.pdf"},
        ),
    ]


@pytest.fixture
def mock_retriever():
    """Mock LangChain retriever."""
    retriever = MagicMock()
    retriever.invoke.return_value = []
    return retriever


@pytest.fixture
def mock_vectorstore(sample_documents, mock_retriever):
    """Mock ChromaDB vectorstore."""
    vs = MagicMock()
    vs.as_retriever.return_value = mock_retriever
    vs.similarity_search.return_value = sample_documents
    return vs
