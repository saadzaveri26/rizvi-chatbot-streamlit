# llm_chains.py
"""Handles LLM initialization and RAG chain creation."""

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS # Needed for type hinting

def get_llm(api_key: str):
    """Initializes the Language Model for RAG answers."""
    if not api_key:
        st.error("Google API Key not found. Please configure Streamlit Secrets.")
        st.stop()
    try:
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-pro",
            google_api_key=api_key,
            temperature=0.1,
            max_output_tokens=1024,
        )
    except Exception as e:
        st.error(f"Error initializing RAG LLM: {e}")
        st.stop()

def get_followup_llm(api_key: str):
    """Initializes the Language Model for follow-up questions."""
    if not api_key:
        print("Warning: API Key not found for follow-up LLM.")
        return None
    try:
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-pro",
            google_api_key=api_key,
            temperature=0.5,
            max_output_tokens=256,
        )
    except Exception as e:
        print(f"Warning: Error initializing follow-up LLM: {e}")
        return None

def format_docs(docs: list) -> str:
    """Helper function to format retrieved documents."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

def get_rag_chain(vectorstore: FAISS, llm: ChatGoogleGenerativeAI):
    """Creates the optimized RAG chain using LCEL."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

    template = """You are a highly accurate assistant for Rizvi College of Engineering. Your task is to answer the user's question based *SOLELY* on the provided context.
Carefully analyze the context below. If the answer is present in the context, provide it concisely.
If the answer is NOT found within the context, you MUST explicitly state: "Based on the provided information, I cannot answer that question."
Do not add any information not present in the context. Do not make assumptions.

Context:
{context}

Question:
{question}

Answer:
"""
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        RunnableParallel(
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
        )
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

def generate_followups(followup_llm: ChatGoogleGenerativeAI, user_question: str, assistant_answer: str) -> list[str]:
    """Generates suggested follow-up questions using a separate LLM."""
    if not followup_llm:
        return []
    if "cannot answer" in assistant_answer:
        return []

    followup_prompt_text = f"""Based on the following user question and assistant answer about Rizvi College of Engineering, suggest 2-3 relevant and concise follow-up questions that the user might ask next. Provide ONLY the questions, each on a new line. Do not number them or add any other text.

User Question: {user_question}
Assistant Answer: {assistant_answer}

Suggested Follow-up Questions:
"""
    try:
        response = followup_llm.invoke(followup_prompt_text)
        questions = response.content.strip().split('\n')
        return [q.strip() for q in questions if q.strip() and len(q.strip()) > 5]
    except Exception as e:
        print(f"Error generating follow-ups: {e}")
        return []