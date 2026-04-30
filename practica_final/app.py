"""
Práctica Final: Chatbot Agéntico con RAG, Búsqueda Web y Guardarraíles

Un chatbot inteligente que combina:
- RAG (Retrieval Augmented Generation) para consultar documentos indexados
- Búsqueda web para información actualizada
- Guardarraíles para mantener coherencia temática
- Agente ReAct que razona y elige la mejor herramienta

Ejecución: streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

st.set_page_config(
    page_title="Chatbot IA - Taller Universidades",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ruta al PDF desde el directorio raíz del proyecto
RUTA_PDF = os.path.join(os.path.dirname(__file__), "..", "datos", "documento.pdf")

# Temas sobre los que el documento trata (para guardarraíles)
TEMAS_PERMITIDOS = [
    "inteligencia artificial",
    "machine learning",
    "deep learning",
    "redes neuronales",
    "algoritmos",
    "procesamiento de lenguaje natural",
    "visión por computadora",
    "aprendizaje supervisado",
    "aprendizaje no supervisado",
    "modelos de IA",
    "LLM",
    "transformers",
]

# ============================================================================
# VERIFICACIÓN DE CONFIGURACIÓN
# ============================================================================


def verificar_api_key():
    """Verifica que la API key de OpenAI esté configurada correctamente."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return False, "❌ No se encontró la variable OPENAI_API_KEY en el archivo .env"

    if api_key.startswith("sk-proj-") and len(api_key) < 50:
        return False, "❌ La API key parece estar incompleta o mal configurada"

    # Verificar conectividad básica con OpenAI
    try:
        llm = ChatOpenAI(model="gpt-5.4-nano", temperature=0, max_tokens=10)
        llm.invoke("Test")
        return True, "✅ API key válida"
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "invalid_api_key" in error_msg:
            return False, "❌ API key inválida. Verifica tu clave en https://platform.openai.com/account/api-keys"
        elif "429" in error_msg:
            return False, "❌ Límite de uso excedido. Revisa tu plan en OpenAI"
        else:
            return False, f"❌ Error de conexión con OpenAI: {error_msg}"


# ============================================================================
# INICIALIZACIÓN DE LA SESIÓN
# ============================================================================


@st.cache_resource
def inicializar_vector_store():
    """Carga el PDF, lo procesa y crea el vector store."""
    try:
        print(f"Cargando PDF desde: {RUTA_PDF}")
        loader = PyPDFLoader(RUTA_PDF)
        documentos = loader.load()

        # Chunking
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documentos)

        # Vector store
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="documento_pdf_practica_final",
        )
        return vector_store
    except Exception as e:
        st.error(f"Error cargando el PDF: {e}")
        return None


@st.cache_resource
def inicializar_modelos():
    """Inicializa los modelos de LLM."""
    llm_agente = ChatOpenAI(model="gpt-5.4-nano", temperature=0)
    llm_guardarrailes = ChatOpenAI(model="gpt-5.4-nano", temperature=0)
    return llm_agente, llm_guardarrailes


# ============================================================================
# GUARDARRAÍLES (TOPIC GUARD)
# ============================================================================


def evaluar_relevancia(pregunta: str, llm_guardarrailes: ChatOpenAI) -> bool:
    """
    Evalúa si la pregunta es relevante para la temática del documento.
    Devuelve True si es relevante, False en caso contrario.
    """
    temas = ", ".join(TEMAS_PERMITIDOS)
    prompt = f"""Eres un clasificador estricto. Tu tarea es determinar si la siguiente pregunta está relacionada con estos temas:

Temas permitidos: {temas}

Pregunta: "{pregunta}"

Responde con UNA ÚNICA palabra:
- "relevante" si la pregunta está claramente relacionada con los temas de IA
- "irrelevante" si la pregunta está fuera de estos temas

Respuesta:"""

    respuesta = llm_guardarrailes.invoke(prompt)
    contenido = respuesta.content.strip().lower()
    return "relevante" in contenido


# ============================================================================
# HERRAMIENTAS DEL AGENTE
# ============================================================================


@tool
def buscar_en_documento(consulta: str) -> str:
    """
    Busca información en los documentos indexados usando búsqueda semántica.
    Devuelve fragmentos relevantes del documento.
    """
    vector_store = st.session_state.vector_store
    retriever = vector_store.as_retriever(k=3)
    documentos = retriever.invoke(consulta)

    if not documentos:
        return "No se encontró información relevante en los documentos."

    resultado = "Información encontrada en los documentos:\n\n"
    for i, doc in enumerate(documentos, 1):
        resultado += f"--- Fragmento {i} ---\n{doc.page_content}\n\n"

    return resultado


@tool
def buscar_en_internet(consulta: str) -> str:
    """
    Busca información en internet cuando el documento no tiene suficiente contexto.
    Util para información actualizada o temas no cubiertos en los documentos.
    """
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        search_tool = DuckDuckGoSearchRun()
        resultado = search_tool.run(consulta)
        return f"Resultados de búsqueda en internet:\n\n{resultado}"
    except Exception as e:
        return f"Error durante la búsqueda en internet: {str(e)}"


# ============================================================================
# AGENTE REACT
# ============================================================================


@st.cache_resource
def inicializar_agente(llm_agente: ChatOpenAI):
    """Crea y retorna el agente ReAct."""
    tools = [buscar_en_documento, buscar_en_internet]

    prompt = (
        "Eres un asistente experto en inteligencia artificial. Tienes dos herramientas:\n"
        "1. buscar_en_documento: busca en el PDF sobre IA - úsala primero\n"
        "2. buscar_en_internet: busca en internet para información actualizada\n\n"
        "Usa la herramienta apropiada según la pregunta. Prefiere el documento si contiene información suficiente. "
        "Puedes usar varias herramientas si es necesario. Siempre da respuestas claras y precisas."
    )

    # Crear y retornar el agente compilado
    agent = create_react_agent(llm_agente, tools=tools, prompt=prompt)
    return agent


# ============================================================================
# INTERFAZ STREAMLIT
# ============================================================================


def main():
    st.title("🤖 Chatbot Agéntico IA")
    st.markdown(
        "Un asistente inteligente especializado en inteligencia artificial que combina "
        "búsqueda en documentos y acceso a internet."
    )

    # Verificar configuración
    api_ok, api_msg = verificar_api_key()
    pdf_existe = os.path.exists(RUTA_PDF)

    if not api_ok:
        st.error(api_msg)
        st.info("Para obtener una API key válida, visita: https://platform.openai.com/account/api-keys")
        return

    if not pdf_existe:
        st.error(f"❌ No se encontró el archivo PDF en: {RUTA_PDF}")
        st.info("Ejecuta `uv run scripts/generar_documento.py` para crear el documento de ejemplo.")
        return

    # Inicializar recursos
    vector_store = inicializar_vector_store()
    if vector_store is None:
        st.error("No se pudo cargar el vector store. Verifica que documento.pdf exista.")
        return

    st.session_state.vector_store = vector_store
    llm_agente, llm_guardarrailes = inicializar_modelos()
    agent = inicializar_agente(llm_agente)

    # Inicializar historial de sesión
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Mostrar historial de mensajes
    for message in st.session_state.messages:
        if isinstance(message, dict):
            role = message["role"]
            content = message["content"]
        else:
            continue

        if role == "user":
            with st.chat_message("user"):
                st.markdown(content)
        else:
            with st.chat_message("assistant"):
                st.markdown(content)

    # Campo de entrada
    user_input = st.chat_input("Haz una pregunta sobre IA...")

    if user_input:
        # Mostrar mensaje del usuario
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Evaluar relevancia
        with st.spinner("Evaluando relevancia de la pregunta..."):
            es_relevante = evaluar_relevancia(user_input, llm_guardarrailes)

        if not es_relevante:
            # Mensaje de rechazo educado
            respuesta = (
                "❌ Lo siento, esa pregunta está fuera de mi área de especialidad. "
                "Soy un asistente experto en **Inteligencia Artificial**. "
                "Puedo ayudarte con temas como:\n\n"
                "- " + "\n- ".join(TEMAS_PERMITIDOS)
                + "\n\n¿Tienes alguna pregunta sobre estos temas?"
            )
        else:
            # Invocar agente
            with st.spinner("Procesando tu pregunta..."):
                try:
                    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
                    # Extraer el último mensaje del agente
                    respuesta = result["messages"][-1].content
                except Exception as e:
                    respuesta = f"Error procesando tu pregunta: {str(e)}"

        # Mostrar respuesta
        st.session_state.messages.append({"role": "assistant", "content": respuesta})
        with st.chat_message("assistant"):
            st.markdown(respuesta)

    # Panel lateral con información
    with st.sidebar:
        st.header("ℹ️ Información")
        st.markdown(
            """
        ### Cómo funciona
        
        1. **Guardarraíles**: Cada pregunta se evalúa para confirmar que está relacionada con IA
        2. **RAG**: El agente busca en los documentos indexados
        3. **Búsqueda Web**: Si no encuentra suficiente contexto, busca en internet
        4. **Razonamiento**: El agente usa ReAct para elegir la mejor estrategia
        
        ### Temas cubiertos
        """
        )
        for tema in TEMAS_PERMITIDOS:
            st.markdown(f"- {tema}")

        st.markdown("---")
        st.markdown(
            "**Nota**: Las respuestas se generan basándose en los documentos indexados "
            "y búsquedas en internet cuando es necesario."
        )


if __name__ == "__main__":
    main()
