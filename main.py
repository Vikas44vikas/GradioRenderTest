import os
import gradio as gr

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# Load local environment variables
load_dotenv()


# Initialize Groq LLM
def get_llm():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is not configured.")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.7,
        max_tokens=1024,
        api_key=api_key,
    )


def _content_to_text(content):
    """Gradio may send content as a string, a list of parts, or a dict."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content) if content is not None else ""


# AI response function
def chat_with_ai(message, history):
    try:
        llm = get_llm()

        messages = [
            SystemMessage(
                content="You are a helpful AI assistant. "
                        "Answer clearly and accurately."
            )
        ]

        # Include previous conversation (works with both Gradio history formats)
        for item in history:
            if isinstance(item, dict):
                # "messages" format: {"role": ..., "content": ..., ...}
                text = _content_to_text(item.get("content"))
                if not text:
                    continue
                if item.get("role") == "user":
                    messages.append(HumanMessage(content=text))
                elif item.get("role") == "assistant":
                    messages.append(AIMessage(content=text))
            else:
                # Legacy "tuples" format: [user_message, assistant_message]
                user_message, assistant_message = item[0], item[1]
                if user_message:
                    messages.append(HumanMessage(content=_content_to_text(user_message)))
                if assistant_message:
                    messages.append(AIMessage(content=_content_to_text(assistant_message)))

        messages.append(HumanMessage(content=_content_to_text(message)))

        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        return f"Error: {str(e)}"


# Gradio Interface
demo = gr.ChatInterface(
    fn=chat_with_ai,
    type="messages",
    title="My AI Assistant",
    description="AI Chatbot powered by LangChain and Groq",
    examples=[
        "Explain Python inheritance.",
        "What is LangChain?",
        "Explain RAG architecture.",
    ],
)


# Start application
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
    )
