"""
Tests for rag/prompts.py

US-02: Users ask questions in Vietnamese or English and receive relevant answers.
US-05: Users expect "not found" instead of fabricated answers.
"""
import pytest
from langchain_core.prompts import ChatPromptTemplate
from rag.prompts import (
    get_qa_prompt,
    get_contextualize_q_prompt,
    system_prompt,
    contextualize_q_system_prompt,
)


class TestQAPrompt:
    """Tests for the main QA answer-generation prompt."""

    def test_returns_chat_prompt_template(self):
        """Prompt must be a ChatPromptTemplate usable by LangChain chains."""
        prompt = get_qa_prompt()
        assert isinstance(prompt, ChatPromptTemplate)

    def test_contains_context_variable(self):
        """
        US-02: The prompt must pass retrieved document context to the LLM
        so answers are grounded in the PDF content.
        """
        prompt = get_qa_prompt()
        input_vars = prompt.input_variables
        assert "context" in input_vars

    def test_contains_input_variable(self):
        """US-02: The user's question must be forwarded to the LLM."""
        prompt = get_qa_prompt()
        input_vars = prompt.input_variables
        assert "input" in input_vars

    def test_contains_chat_history_placeholder(self):
        """
        US-04: The prompt must include chat_history so follow-up questions
        can reference previous conversation turns.
        """
        prompt = get_qa_prompt()
        # chat_history comes from a MessagesPlaceholder
        assert "chat_history" in prompt.input_variables

    def test_system_prompt_forbids_speculation(self):
        """
        US-05: The system prompt must explicitly instruct the LLM NOT to
        speculate or add information beyond the document content.
        """
        assert "Không được suy đoán" in system_prompt or "not speculate" in system_prompt.lower()

    def test_system_prompt_instructs_context_only_answers(self):
        """
        US-05: The system prompt must instruct the LLM to only answer
        based on the provided context (the PDF).
        """
        assert "context" in system_prompt.lower() or "tài liệu" in system_prompt

    def test_system_prompt_contains_not_found_response(self):
        """
        US-05: The system prompt must specify the exact fallback phrase
        'Tôi không tìm thấy thông tin này trong tài liệu' so the bot
        never fabricates answers.
        """
        assert "Tôi không tìm thấy thông tin này trong tài liệu" in system_prompt

    def test_system_prompt_is_in_system_message(self):
        """US-02/US-05: The instruction must be in the 'system' role, not human."""
        prompt = get_qa_prompt()
        messages = prompt.messages
        system_messages = [m for m in messages if hasattr(m, "role") and m.role == "system"
                           or type(m).__name__ in ("SystemMessagePromptTemplate",
                                                    "SystemMessage")]
        assert len(system_messages) >= 1


class TestContextualizePrompt:
    """Tests for the question-rephrasing prompt used with chat history."""

    def test_returns_chat_prompt_template(self):
        """Prompt must be a ChatPromptTemplate."""
        prompt = get_contextualize_q_prompt()
        assert isinstance(prompt, ChatPromptTemplate)

    def test_contains_chat_history_placeholder(self):
        """
        US-04: The contextualize prompt must accept chat_history so the
        history-aware retriever can rewrite follow-up questions.
        """
        prompt = get_contextualize_q_prompt()
        assert "chat_history" in prompt.input_variables

    def test_contains_input_variable(self):
        """US-04: The new user question must be passed to the rephrasing step."""
        prompt = get_contextualize_q_prompt()
        assert "input" in prompt.input_variables

    def test_contextualize_system_instructs_standalone_question(self):
        """
        US-04: The contextualize prompt must instruct the LLM to produce a
        standalone question that is interpretable without chat history context.
        """
        assert (
            "standalone" in contextualize_q_system_prompt.lower()
            or "độc lập" in contextualize_q_system_prompt
        )

    def test_contextualize_system_forbids_answering(self):
        """
        US-04: The contextualize prompt must tell the LLM NOT to answer
        the question — only rephrase it for retrieval.
        """
        assert (
            "KHÔNG ĐƯỢC trả lời" in contextualize_q_system_prompt
            or "do not answer" in contextualize_q_system_prompt.lower()
        )
