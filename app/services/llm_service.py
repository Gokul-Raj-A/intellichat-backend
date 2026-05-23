import os
from dotenv import load_dotenv
from groq import Groq, RateLimitError, AuthenticationError
from typing import Generator

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

session_conversations = {}

SYSTEM_PROMPT = (
    "You are IntelliChat, a helpful, friendly, and intelligent AI assistant. "
    "You provide clear, concise, and accurate responses. "
    "You remember the full conversation context and refer to it when needed."
)

def get_llm_response(session_id: str, user_message: str) -> str:
    """Non-streaming response (used for DB saving)."""
    if session_id not in session_conversations:
        session_conversations[session_id] = []
    conversation = session_conversations[session_id]
    conversation.append({"role": "user", "content": user_message})
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation,
            max_tokens=1024,
            temperature=0.7,
        )
        bot_reply = response.choices[0].message.content
        conversation.append({"role": "assistant", "content": bot_reply})
        return bot_reply
    except AuthenticationError:
        conversation.pop()
        return "⚠️ Invalid API key. Please check your GROQ_API_KEY in the .env file."
    except RateLimitError:
        conversation.pop()
        return "⚠️ Rate limit reached. Please wait a moment and try again."
    except Exception as e:
        conversation.pop()
        return f"⚠️ Unexpected error: {str(e)}"


def stream_llm_response(session_id: str, user_message: str) -> Generator[str, None, None]:
    """
    Streaming response — yields text chunks as they arrive from Groq.
    Saves complete reply to session history when done.
    Yields: plain text chunks, or starts with '⚠️' on error.
    """
    if session_id not in session_conversations:
        session_conversations[session_id] = []
    conversation = session_conversations[session_id]
    conversation.append({"role": "user", "content": user_message})

    full_reply = ""
    try:
        stream = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation,
            max_tokens=1024,
            temperature=0.7,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                full_reply += delta
                yield delta

        # Save complete reply to session memory
        conversation.append({"role": "assistant", "content": full_reply})

    except AuthenticationError:
        conversation.pop()
        yield "⚠️ Invalid API key. Please check your GROQ_API_KEY in the .env file."
    except RateLimitError:
        conversation.pop()
        yield "⚠️ Rate limit reached. Please wait a moment and try again."
    except Exception as e:
        if full_reply:
            # Partial reply received — save what we got
            conversation.append({"role": "assistant", "content": full_reply})
        else:
            conversation.pop()
            yield f"⚠️ Unexpected error: {str(e)}"


def clear_session(session_id: str):
    session_conversations.pop(session_id, None)

def get_session_history(session_id: str) -> list:
    return session_conversations.get(session_id, [])
