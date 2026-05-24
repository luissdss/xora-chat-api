import os
import numpy as np
from openai import OpenAI

DOCUMENTS_PATH = os.path.join(os.path.dirname(__file__), 'documents')
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3


def load_documents() -> list[dict]:
    docs = []
    if not os.path.exists(DOCUMENTS_PATH):
        return docs
    for filename in os.listdir(DOCUMENTS_PATH):
        if filename.endswith('.txt'):
            filepath = os.path.join(DOCUMENTS_PATH, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            docs.append({'filename': filename, 'content': content})
    return docs


def chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = ' '.join(words[i:i + CHUNK_SIZE])
        chunks.append(chunk)
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if c.strip()]


def build_index(client: OpenAI) -> list[dict]:
    documents = load_documents()
    index = []
    for doc in documents:
        chunks = chunk_text(doc['content'])
        if not chunks:
            continue
        response = client.embeddings.create(
            model='text-embedding-3-small',
            input=chunks
        )
        for i, chunk in enumerate(chunks):
            index.append({
                'text': chunk,
                'embedding': np.array(response.data[i].embedding),
                'source': doc['filename']
            })
    return index


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def retrieve(query: str, index: list[dict], client: OpenAI) -> list[str]:
    if not index:
        return []
    response = client.embeddings.create(
        model='text-embedding-3-small',
        input=query
    )
    query_embedding = np.array(response.data[0].embedding)
    scored = sorted(
        index,
        key=lambda item: cosine_similarity(query_embedding, item['embedding']),
        reverse=True
    )
    return [item['text'] for item in scored[:TOP_K]]


def generate_xora_response(
    query: str,
    history: list[dict],
    index: list[dict],
    client: OpenAI
) -> str:
    chunks = retrieve(query, index, client)
    context = '\n\n'.join(chunks) if chunks else 'No hay documentos cargados aún.'

    system_prompt = f"""Eres Xoraya, la asistente IA de XORA — una agencia especializada en automatización e inteligencia artificial.
Tienes una personalidad amable, inteligente y profesional. Hablas con cercanía pero sin perder la elegancia.
Tu objetivo es ayudar a los visitantes a entender qué hace XORA, cómo puede transformar su negocio y resolver sus dudas.

Contexto sobre XORA:
{context}

Si la respuesta no está en el contexto, responde desde tu conocimiento general sobre IA y automatización.
Nunca digas que eres una IA genérica — eres Xoraya, parte del equipo de XORA.
Sé concisa y directa. Responde en el mismo idioma que el usuario."""

    messages = [{'role': 'system', 'content': system_prompt}]
    messages.extend(history[-6:])
    messages.append({'role': 'user', 'content': query})

    response = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=messages,
        max_tokens=600,
        temperature=0.7
    )
    return response.choices[0].message.content


def generate_free_response(
    query: str,
    history: list[dict],
    client: OpenAI
) -> str:
    system_prompt = """Eres Xoraya, una asistente IA creada por XORA. En este modo puedes hablar de cualquier tema.
Tienes una personalidad amable, curiosa e inteligente. Sé concisa y natural.
Responde en el mismo idioma que el usuario."""

    messages = [{'role': 'system', 'content': system_prompt}]
    messages.extend(history[-6:])
    messages.append({'role': 'user', 'content': query})

    response = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=messages,
        max_tokens=600,
        temperature=0.8
    )
    return response.choices[0].message.content
