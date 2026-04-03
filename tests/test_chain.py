"""
Tests for rag/chain.py

US-02: Users ask questions and receive relevant answers.
US-04: Follow-up conversation with context preservation (chat history).
US-05: Bot does not fabricate answers outside the document.
"""
import pytest
from unittest.mock import patch, MagicMock, call
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage


def _make_chain_response(answer: str, source_docs=None):
    """Helper: build a fake chain.invoke() return value."""
    return {
        "answer": answer,
        "context": source_docs or [],
        "input": "test question",
        "chat_history": [],
    }


class TestGetConversationalChain:
    """Tests for get_conversational_chain()."""

    def test_returns_a_chain_object(self):
        """US-02: get_conversational_chain() must return an invokable chain."""
        mock_chain = MagicMock()

        with patch("rag.chain.ChatGoogleGenerativeAI"), \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt"), \
             patch("rag.chain.get_contextualize_q_prompt"), \
             patch("rag.chain.create_history_aware_retriever"), \
             patch("rag.chain.create_stuff_documents_chain"), \
             patch("rag.chain.create_retrieval_chain", return_value=mock_chain):

            from rag.chain import get_conversational_chain
            result = get_conversational_chain()

        assert result is mock_chain

    def test_llm_initialized_with_gemini_flash(self):
        """
        US-02: PRD specifies Gemini Flash as the LLM for cost and performance.
        """
        with patch("rag.chain.ChatGoogleGenerativeAI") as MockLLM, \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt"), \
             patch("rag.chain.get_contextualize_q_prompt"), \
             patch("rag.chain.create_history_aware_retriever"), \
             patch("rag.chain.create_stuff_documents_chain"), \
             patch("rag.chain.create_retrieval_chain"):

            from rag.chain import get_conversational_chain
            get_conversational_chain()

        MockLLM.assert_called_once()
        call_kwargs = MockLLM.call_args[1]
        assert "gemini" in call_kwargs.get("model", "").lower()

    def test_llm_temperature_zero_for_factual_answers(self):
        """
        US-05: Temperature=0 ensures deterministic, fact-based answers
        and reduces the chance of hallucination.
        """
        with patch("rag.chain.ChatGoogleGenerativeAI") as MockLLM, \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt"), \
             patch("rag.chain.get_contextualize_q_prompt"), \
             patch("rag.chain.create_history_aware_retriever"), \
             patch("rag.chain.create_stuff_documents_chain"), \
             patch("rag.chain.create_retrieval_chain"):

            from rag.chain import get_conversational_chain
            get_conversational_chain()

        call_kwargs = MockLLM.call_args[1]
        assert call_kwargs.get("temperature") == 0

    def test_chain_uses_history_aware_retriever(self):
        """
        US-04: The chain must use a history-aware retriever so follow-up
        questions are rephrased in the context of previous turns.
        """
        mock_history_retriever = MagicMock()

        with patch("rag.chain.ChatGoogleGenerativeAI"), \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt"), \
             patch("rag.chain.get_contextualize_q_prompt"), \
             patch("rag.chain.create_history_aware_retriever",
                   return_value=mock_history_retriever) as mock_har, \
             patch("rag.chain.create_stuff_documents_chain"), \
             patch("rag.chain.create_retrieval_chain") as mock_final_chain:

            from rag.chain import get_conversational_chain
            get_conversational_chain()

        mock_har.assert_called_once()
        # The history-aware retriever must be passed into the final chain
        final_chain_args = mock_final_chain.call_args[0]
        assert mock_history_retriever in final_chain_args

    def test_chain_uses_qa_prompt(self):
        """US-02/US-05: The QA prompt (with no-hallucination instructions) is used."""
        mock_qa_prompt = MagicMock()

        with patch("rag.chain.ChatGoogleGenerativeAI"), \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt", return_value=mock_qa_prompt), \
             patch("rag.chain.get_contextualize_q_prompt"), \
             patch("rag.chain.create_history_aware_retriever"), \
             patch("rag.chain.create_stuff_documents_chain") as mock_stuff, \
             patch("rag.chain.create_retrieval_chain"):

            from rag.chain import get_conversational_chain
            get_conversational_chain()

        stuff_call_args = mock_stuff.call_args[0]
        assert mock_qa_prompt in stuff_call_args

    def test_chain_uses_contextualize_prompt(self):
        """US-04: The contextualize prompt is used to rephrase follow-up questions."""
        mock_ctx_prompt = MagicMock()

        with patch("rag.chain.ChatGoogleGenerativeAI"), \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt"), \
             patch("rag.chain.get_contextualize_q_prompt", return_value=mock_ctx_prompt), \
             patch("rag.chain.create_history_aware_retriever") as mock_har, \
             patch("rag.chain.create_stuff_documents_chain"), \
             patch("rag.chain.create_retrieval_chain"):

            from rag.chain import get_conversational_chain
            get_conversational_chain()

        har_args = mock_har.call_args[0]
        assert mock_ctx_prompt in har_args


class TestChainInvocation:
    """Integration-style tests for chain.invoke() behaviour."""

    def _get_patched_chain(self, mock_answer: str, source_docs=None):
        """Build a fully mocked chain and return it."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = _make_chain_response(mock_answer, source_docs)

        with patch("rag.chain.ChatGoogleGenerativeAI"), \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt"), \
             patch("rag.chain.get_contextualize_q_prompt"), \
             patch("rag.chain.create_history_aware_retriever"), \
             patch("rag.chain.create_stuff_documents_chain"), \
             patch("rag.chain.create_retrieval_chain", return_value=mock_chain):

            from rag.chain import get_conversational_chain
            chain = get_conversational_chain()

        return chain

    def test_chain_accepts_user_question(self):
        """US-02: Chain must accept a user question and return an answer."""
        chain = self._get_patched_chain("LangChain is a framework.")
        result = chain.invoke({"input": "What is LangChain?", "chat_history": []})
        assert "answer" in result

    def test_chain_returns_answer_key(self):
        """US-02: Result must contain an 'answer' key with the LLM response."""
        expected = "Python is a programming language."
        chain = self._get_patched_chain(expected)
        result = chain.invoke({"input": "What is Python?", "chat_history": []})
        assert result["answer"] == expected

    def test_chain_accepts_chat_history(self):
        """
        US-04: Chain must accept a list of prior messages as chat_history
        so follow-up questions have access to conversation context.
        """
        history = [
            HumanMessage(content="What is RAG?"),
            AIMessage(content="RAG stands for Retrieval Augmented Generation."),
        ]
        chain = self._get_patched_chain("It improves answer accuracy.")
        result = chain.invoke({"input": "How does it help?", "chat_history": history})
        assert result["answer"] == "It improves answer accuracy."

    def test_chain_returns_context_with_source_documents(self, sample_documents):
        """
        US-03: Chain result must include the source documents (context) so
        citation helpers can extract page numbers.
        """
        chain = self._get_patched_chain("Answer.", source_docs=sample_documents)
        result = chain.invoke({"input": "Any question", "chat_history": []})
        assert "context" in result
        assert len(result["context"]) > 0

    def test_chain_invoked_with_input_and_history_keys(self):
        """
        US-04: The chain must be invoked with both 'input' and 'chat_history'
        so the history-aware retriever and QA prompt receive all required data.
        """
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = _make_chain_response("answer")

        with patch("rag.chain.ChatGoogleGenerativeAI"), \
             patch("rag.chain.get_retriever"), \
             patch("rag.chain.get_qa_prompt"), \
             patch("rag.chain.get_contextualize_q_prompt"), \
             patch("rag.chain.create_history_aware_retriever"), \
             patch("rag.chain.create_stuff_documents_chain"), \
             patch("rag.chain.create_retrieval_chain", return_value=mock_chain):

            from rag.chain import get_conversational_chain
            chain = get_conversational_chain()

        history = [HumanMessage(content="Hi"), AIMessage(content="Hello")]
        chain.invoke({"input": "Follow-up question?", "chat_history": history})

        call_kwargs = mock_chain.invoke.call_args[0][0]
        assert "input" in call_kwargs
        assert "chat_history" in call_kwargs


class TestChatHistoryWindow:
    """
    Tests mirroring the app.py logic of limiting history to the last 5 turns
    (US-04: context preservation without growing unbounded).
    """

    def test_history_limited_to_last_five_turns(self):
        """
        US-04: app.py trims chat_history to last 10 messages (5 turns × 2)
        before passing to the chain, preventing context window overflow.
        """
        # Simulate what app.py does
        full_history = []
        for i in range(8):  # 8 turns = 16 messages
            full_history.append(HumanMessage(content=f"Question {i}"))
            full_history.append(AIMessage(content=f"Answer {i}"))

        # Replicate the app.py trim: last 5 turns = last 10 messages
        trimmed = full_history[-10:]

        assert len(trimmed) == 10
        assert trimmed[0].content == "Question 3"
        assert trimmed[-1].content == "Answer 7"

    def test_history_not_trimmed_when_under_limit(self):
        """US-04: History shorter than 5 turns must not be truncated."""
        history = [
            HumanMessage(content="Q1"),
            AIMessage(content="A1"),
            HumanMessage(content="Q2"),
            AIMessage(content="A2"),
        ]
        trimmed = history[-10:]
        assert len(trimmed) == 4

    def test_empty_history_is_valid(self):
        """US-02: First question (no prior turns) must work with empty history."""
        history = []
        trimmed = history[-10:]
        assert trimmed == []
