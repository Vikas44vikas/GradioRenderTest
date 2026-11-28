import os
import gradio as gr

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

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
        api_key=api_key
    )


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

        # Include previous conversation
        for user_message, assistant_message in history:
            messages.append(HumanMessage(content=user_message))
            messages.append(
                SystemMessage(content=assistant_message)
            )

        messages.append(HumanMessage(content=message))

        response = llm.invoke(messages)

        return response.content

    except Exception as e:
        return f"Error: {str(e)}"


# Gradio Interface
demo = gr.ChatInterface(
    fn=chat_with_ai,
    title="My AI Assistant",
    description="AI Chatbot powered by LangChain and Groq",
    examples=[
        "Explain Python inheritance.",
        "What is LangChain?",
        "Explain RAG architecture."
    ]
)


# Start application
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )