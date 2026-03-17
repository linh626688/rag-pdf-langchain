from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

# System prompt from PRD
system_prompt = """Bạn là trợ lý phân tích tài liệu. Chỉ trả lời dựa trên context được cung cấp.
Nếu không tìm thấy thông tin trong context, hãy nói rõ "Tôi không tìm thấy thông tin này trong tài liệu."
Không được suy đoán hoặc thêm thông tin ngoài tài liệu.

Context: {context}"""

# For the conversational aspect, the LLM needs a prompt to evaluate chat context
# We use create_history_aware_retriever to condense questions in LangChain 0.2
contextualize_q_system_prompt = """Bạn là trợ lý ảo hỗ trợ người dùng dựa trên lịch sử hội thoại.
Với lịch sử trò chuyện và câu hỏi mới nhất từ người dùng (có thể tham chiếu lịch sử), 
hãy diễn đạt lại câu hỏi thành một câu hỏi độc lập (standalone question) có thể dễ dàng hiểu được nếu không có lịch sử.
KHÔNG ĐƯỢC trả lời câu hỏi, chỉ cần diễn đạt lại nếu cần, hoặc trả lại nguyên vẹn nếu nó đã rõ ràng."""

def get_qa_prompt():
    """Prompt template for the final answer generation."""
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    return qa_prompt

def get_contextualize_q_prompt():
    """Prompt template for rephrasing the question with chat history."""
    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    return contextualize_q_prompt
