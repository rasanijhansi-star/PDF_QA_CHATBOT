# from langchain_google_genai import ChatGoogleGenerativeAI


# def get_answer(question, vector_store, gemini_key):

#     # ---- LLM ----
#     llm = ChatGoogleGenerativeAI(
#         model="gemini-2.5-flash-lite",
#         temperature=0.0,
#         google_api_key=gemini_key
#     )

#     # ---- Retriever ----
#     retriever = vector_store.as_retriever(search_kwargs={"k": 3})

#     # ---- Retrieve relevant documents ----
#     docs = retriever.invoke(question)

#     # ---- Combine into context ----
#     context = "\n\n".join(doc.page_content for doc in docs)

#     # ---- Prompt ----
#     prompt = f"""
#     You are a helpful assistant.
#     Answer the question ONLY from the provided context.

#     Context:
#     {context}

#     Question:
#     {question}
#     """

#     # ---- Call Gemini directly ----
#     response = llm.invoke(prompt)

#     return response.content


from google import genai


# ===============================
# 🧠 FUNCTION 1 — Format chat history
# ===============================
def format_chat_history(messages):
    history = ""

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        history += f"{role.upper()}: {content}\n"

    return history


# ===============================
# 🚀 FUNCTION 2 — Rewrite Question
# ===============================
def rewrite_question(question, chat_history, client):

    history_text = format_chat_history(chat_history)

    prompt = f"""
Rewrite the user's question into a standalone question.

Conversation:
{history_text}

Follow-up question:
{question}

Standalone question:
"""

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    return response.text.strip()


# ===============================
# 🏆 FUNCTION 3 — MAIN RAG ANSWER
# ===============================
def get_answer(question, vector_store, gemini_key, chat_history):

    # Create Gemini client
    client = genai.Client(api_key=gemini_key)

    # ⭐ Rewrite follow-up question using memory
    standalone_question = rewrite_question(
        question,
        chat_history,
        client
    )

    # ---- Retriever ----
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(standalone_question)

    # ---- Build context ----
    context = ""
    sources = []

    for doc in docs:
        context += doc.page_content + "\n\n"
        page_num = doc.metadata.get("page", 0) + 1
        sources.append(f"Page {page_num}")

    history_text = format_chat_history(chat_history)

    # ---- Final Prompt ----
    prompt = f"""
You are a helpful assistant answering questions from a PDF.

Conversation:
{history_text}

Context from PDF:
{context}

Current Question:
{question}

Answer clearly using both conversation and context.
"""

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    answer = response.text

    return answer, sources, docs