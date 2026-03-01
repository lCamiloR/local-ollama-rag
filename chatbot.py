# import basics
import os
from dotenv import load_dotenv

# import streamlit
from pydantic_settings import BaseSettings
import streamlit as st

# import langchain
from langchain.agents import AgentExecutor
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain.agents import create_tool_calling_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from logging import getLogger

load_dotenv()

logger = getLogger(__name__)

# load environment variables
class BotSettings(BaseSettings):
    EMBEDDING_MODEL: str
    COLLECTION_NAME: str
    DATABASE_LOCATION: str
    CHAT_MODEL: str
    MODEL_PROVIDER: str

BOT_SETTINGS = BotSettings()

class Chatbot:

    def __init__(self):
        # Initialize Ollama embeddings
        self.embeddings = OllamaEmbeddings(
            model=BOT_SETTINGS.EMBEDDING_MODEL,
        )
        # Initialize Chroma vectore store
        self.vector_store = Chroma(
            collection_name=BOT_SETTINGS.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=BOT_SETTINGS.DATABASE_LOCATION,
        )
        # Initialize chat model
        self.llm = init_chat_model(
            BOT_SETTINGS.CHAT_MODEL,
            model_provider=BOT_SETTINGS.MODEL_PROVIDER,
            temperature=0
        )
    
    @property
    def custom_prompt(self) -> PromptTemplate:
        """pulling prompt from hub"""
        return PromptTemplate.from_template("""                                
        You are a helpful assistant. You will be provided with a query and a chat history.
        Your task is to retrieve relevant information from the vector store and provide a response.
        For this you use the tool 'retrieve' to get the relevant information.
                                            
        The query is as follows:                    
        {input}

        The chat history is as follows:
        {chat_history}

        Please provide a concise and informative response based on the retrieved information.
        If you don't know the answer, say "I don't know" (and don't provide a source).
                                            
        You can use the scratchpad to store any intermediate results or notes.
        The scratchpad is as follows:
        {agent_scratchpad}

        For every piece of information you provide, also provide the source.

        Return text as follows:

        <Answer to the question>
        Source: source_title
        """)
    
    def run(self):
        """Run the chatbot application."""
        @tool
        def retrieve(query):
            """Retrieve information related to a query."""

            if isinstance(query, dict):
                query = query.get("value") or query.get("query") or str(query)
            logger.info(f"Query: {query}")

            retrieved_docs = self.vector_store.similarity_search(query, k=10, filter={"title": "sr71_blackbird.txt"})

            serialized = ""

            for doc in retrieved_docs:
                serialized += f"Source: {doc.metadata['title']}\nContent: {doc.page_content}\n\n"

            return serialized

        tools = [retrieve]

        # initiating the agent
        agent = create_tool_calling_agent(self.llm, tools, self.custom_prompt)

        # create the agent executor
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

        # initiating streamlit app
        st.set_page_config(page_title="Agentic RAG Chatbot", page_icon="🦜")
        st.title("🦜 Agentic RAG Chatbot")

        # initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # display chat messages from history on app rerun
        for message in st.session_state.messages:
            if isinstance(message, HumanMessage):
                with st.chat_message("user"):
                    st.markdown(message.content)
            elif isinstance(message, AIMessage):
                with st.chat_message("assistant"):
                    st.markdown(message.content)


        # create the bar where we can type messages
        user_question = st.chat_input("How are you?")

        # did the user submit a prompt?
        if user_question:

            # add the message from the user (prompt) to the screen with streamlit
            with st.chat_message("user"):
                st.markdown(user_question)

                st.session_state.messages.append(HumanMessage(user_question))

            # invoking the agent
            print(f"{user_question=}")
            print(f"{st.session_state.messages=}")
            result = agent_executor.invoke({"input": user_question, "chat_history":st.session_state.messages})

            ai_message = result["output"]

            # adding the response from the llm to the screen (and chat)
            with st.chat_message("assistant"):
                st.markdown(ai_message)

                st.session_state.messages.append(AIMessage(ai_message))

if __name__ == "__main__":
    chatbot = Chatbot()
    chatbot.run()