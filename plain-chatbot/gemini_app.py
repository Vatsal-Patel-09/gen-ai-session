"""
=============================================================
  Gemini Chatbot – An Educational Streamlit App
=============================================================

  1. SETUP          – Load environment, configure page
  2. LLM CLIENT     – Initialize the Gemini client
  3. CHAT HISTORY   – Manage conversation state (session)
  4. USER INPUT     – Capture the user's message
  5. LLM CALL       – Send conversation to the model, get reply
  6. TOKEN USAGE    – Display input/output/cached token stats

KEY CONCEPTS:
  • Tokens       – LLMs don't read words; they read "tokens".
                   A token ≈ ¾ of a word (e.g. "chatbot" = 2 tokens).
  • Input Tokens – Tokens YOU send (your prompt + conversation history).
  • Output Tokens– Tokens the MODEL generates (the reply).
  • Cached Tokens– When the same prompt prefix is sent again, the API
                   can reuse previously computed results. These reused
                   tokens are "cached input tokens" – they're faster
                   and often cheaper.
  • Total Tokens – input_tokens + output_tokens for a single call.
  • System Prompt– An invisible instruction given to the model that
                   shapes its personality / behavior. The user never
                   sees it, but it's sent with every request.
=============================================================
"""

import os

import google.genai as genai
import streamlit as st
from dotenv import load_dotenv


# ─────────────────────────────────────────────
# 1. SETUP – Load environment variables & page
# ─────────────────────────────────────────────
# load_dotenv() reads key-value pairs from a ".env" file and
# sets them as environment variables so we don't hard-code secrets.
load_dotenv()

st.set_page_config(page_title="Gemini Chatbot", page_icon="🤖")
st.title("🤖 Gemini Chatbot")
st.caption("An educational chatbot powered by Google Gemini")


# ─────────────────────────────────────────────
# 2. LLM CLIENT – Authenticate & pick a model
# ─────────────────────────────────────────────
# The API key authenticates us with Google's servers.
# The model name tells which LLM to use (e.g. gemini-2.5-flash).
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("🔑 GOOGLE_API_KEY not found. Add it to your `.env` file.")
    st.info("Example:  `GOOGLE_API_KEY=your_key_here`")
    st.stop()

model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# The Client object handles all HTTP communication with the Gemini API.
client = genai.Client(api_key=api_key)


# ─────────────────────────────────────────────
# 3. CHAT HISTORY – Streamlit Session State
# ─────────────────────────────────────────────
# Streamlit reruns the entire script on every interaction.
# `st.session_state` persists data across those reruns.
#
# We store two things:
#   • messages  – the conversation (list of {role, content} dicts)
#   • usage_log – token usage stats from each API call
#
# WHY send full history every time?
#   LLMs are *stateless* – they don't remember past messages.
#   To continue a conversation, we must re-send the entire chat
#   history with every new request. This is why long conversations
#   use more input tokens (and cost more).

if "messages" not in st.session_state:
    st.session_state.messages = []

if "usage_log" not in st.session_state:
    st.session_state.usage_log = []

# A system prompt sets the model's behavior. Feel free to edit this!
SYSTEM_PROMPT = (
    "You are a friendly and helpful AI assistant. "
    "Keep answers concise and clear."
)

# Display all previous messages in the chat UI.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ─────────────────────────────────────────────
# 4. USER INPUT – Capture the user's message
# ─────────────────────────────────────────────
prompt = st.chat_input("Type your message...")

if prompt:
    # Save the user message to session state.
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Show it immediately in the chat window.
    with st.chat_message("user"):
        st.markdown(prompt)

    # ─────────────────────────────────────────
    # 5. LLM CALL – Build contents & call API
    # ─────────────────────────────────────────
    # The Gemini API expects a list of Content objects.
    # Each Content has:
    #   • role  – "user" or "model" (Gemini uses "model", not "assistant")
    #   • parts – list of Part objects containing the text
    #
    # We rebuild the full conversation from session state every time
    # because the LLM is stateless (see note in Section 3).

    try:
        contents = []

        # (Optional) Add system instruction as the first "user" turn.
        # Some models support a dedicated system_instruction param,
        # but wrapping it as a user message works universally.
        contents.append(
            genai.types.Content(
                role="user",
                parts=[genai.types.Part(text=f"[System]: {SYSTEM_PROMPT}")],
            )
        )
        # Acknowledge it as the model so the conversation alternates.
        contents.append(
            genai.types.Content(
                role="model",
                parts=[genai.types.Part(text="Understood.")],
            )
        )

        # Now add the real conversation history.
        for msg in st.session_state.messages:
            # Map "assistant" → "model" because Gemini API uses "model".
            role = "model" if msg["role"] == "assistant" else msg["role"]
            contents.append(
                genai.types.Content(
                    role=role,
                    parts=[genai.types.Part(text=msg["content"])],
                )
            )

        # ── The actual API call ──
        # This sends all our contents (tokens) to Gemini and gets a reply.
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
        )

        reply = response.text

        # ─────────────────────────────────────
        # 6. TOKEN USAGE – Extract metadata
        # ─────────────────────────────────────
        # The API response includes a `usage_metadata` object that
        # tells us exactly how many tokens were used:
        #
        #   • prompt_token_count    – tokens in our INPUT (history + prompt)
        #   • candidates_token_count– tokens in the OUTPUT (model's reply)
        #   • cached_content_token_count – tokens served from cache
        #                                  (faster & cheaper)
        #   • total_token_count     – prompt + candidates combined
        #
        # Cache kicks in when the API recognises that the beginning of
        # your prompt hasn't changed since the last call. As your
        # conversation grows, more tokens get cached because only the
        # latest message is "new".

        usage = response.usage_metadata
        if usage:
            usage_entry = {
                "turn": len(st.session_state.usage_log) + 1,
                "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                "cached_tokens": getattr(usage, "cached_content_token_count", 0) or 0,
                "total_tokens": getattr(usage, "total_token_count", 0) or 0,
            }
            st.session_state.usage_log.append(usage_entry)

    except Exception as exc:
        reply = f"⚠️ Error: {exc}"

    # Save assistant reply to session state.
    st.session_state.messages.append({"role": "assistant", "content": reply})

    # Show the reply in the chat window.
    with st.chat_message("assistant"):
        st.markdown(reply)


# ─────────────────────────────────────────────
# SIDEBAR – Token Usage Dashboard
# ─────────────────────────────────────────────
# This sidebar gives learners a live view of token economics.
# Watch the numbers grow as the conversation gets longer!

with st.sidebar:
    st.header("📊 LLM Concepts")

    # Quick explainer card
    with st.expander("💡 What are Tokens?", expanded=False):
        st.markdown(
            """
            **Tokens** are the smallest units an LLM processes.
            They're not exactly words — a token is roughly **¾ of a word**.

            | Example Text | Token Count |
            |---|---|
            | `Hello` | 1 token |
            | `chatbot` | 2 tokens |
            | `I love programming` | 3 tokens |

            **Why it matters:** You're billed per token, and models
            have a maximum **context window** (e.g. 1M tokens for
            Gemini 2.5 Flash). Longer conversations = more tokens.
            """
        )

    with st.expander("📥 Input vs 📤 Output Tokens", expanded=False):
        st.markdown(
            """
            - **Input tokens** = everything YOU send to the model
              (system prompt + full chat history + your new message).
            - **Output tokens** = the model's reply.

            Input tokens grow with every turn because we re-send
            the entire conversation history (LLMs are stateless!).
            """
        )

    with st.expander("⚡ Cached Tokens", expanded=False):
        st.markdown(
            """
            When you send the same conversation prefix repeatedly,
            the API can **cache** the unchanged portion.

            - Cached tokens are **faster** to process.
            - They often cost **less** (up to 75% cheaper).
            - The cache grows as your conversation gets longer,
              because only the newest message is truly "new".

            Watch the cached token count climb in the table below!
            """
        )

    with st.expander("🧠 System Prompt", expanded=False):
        st.markdown(
            f"""
            A **system prompt** is a hidden instruction that sets
            the model's personality and behavior.

            Current system prompt:
            > *{SYSTEM_PROMPT}*

            The user never sees it, but it's sent with every request
            and counts toward your input tokens.
            """
        )

    st.divider()

    # Live token usage table
    st.subheader("📈 Token Usage (Live)")

    if st.session_state.usage_log:
        # Show a running total
        total_input = sum(u["input_tokens"] for u in st.session_state.usage_log)
        total_output = sum(u["output_tokens"] for u in st.session_state.usage_log)
        total_cached = sum(u["cached_tokens"] for u in st.session_state.usage_log)

        col1, col2 = st.columns(2)
        col1.metric("Total Input Tokens", f"{total_input:,}")
        col2.metric("Total Output Tokens", f"{total_output:,}")

        col3, col4 = st.columns(2)
        col3.metric("Total Cached Tokens", f"{total_cached:,}")
        col4.metric("Model", model_name)

        # Per-turn breakdown
        st.markdown("**Per-turn breakdown:**")
        st.dataframe(
            st.session_state.usage_log,
            use_container_width=True,
            hide_index=True,
            column_config={
                "turn": st.column_config.NumberColumn("Turn"),
                "input_tokens": st.column_config.NumberColumn("📥 Input"),
                "output_tokens": st.column_config.NumberColumn("📤 Output"),
                "cached_tokens": st.column_config.NumberColumn("⚡ Cached"),
                "total_tokens": st.column_config.NumberColumn("Σ Total"),
            },
        )

        # Tip about growing tokens
        if len(st.session_state.usage_log) >= 2:
            prev = st.session_state.usage_log[-2]["input_tokens"]
            curr = st.session_state.usage_log[-1]["input_tokens"]
            if curr > prev:
                st.info(
                    f"📈 Input tokens grew from **{prev:,}** → **{curr:,}** "
                    f"because the full chat history is re-sent each turn!"
                )
    else:
        st.info("Send a message to see token usage stats here!")

    # Clear chat button
    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.usage_log = []
        st.rerun()
