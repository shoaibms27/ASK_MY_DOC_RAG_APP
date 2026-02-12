import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.title("RAG PDF Q&A App")

st.write("Upload a PDF and ask questions about its content using AI-powered retrieval.")

uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file is not None:
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        temp_path = tmp_file.name

    try:
       
        st.info("Loading and processing the PDF...")
        loader = PyPDFLoader(temp_path)
        documents = loader.load()
        st.success(f"Loaded {len(documents)} pages from the PDF.")

        
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = text_splitter.split_documents(documents)
        st.info(f"Split into {len(docs)} text chunks.")

       
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        
        vectorstore = Chroma.from_documents(docs, embedding=embeddings, persist_directory="./chroma_db")
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

      
        llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

        
        template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}

Answer:"""
        prompt = PromptTemplate.from_template(template)

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        st.success("PDF processed successfully! You can now ask questions.")

        
        query = st.text_input("Ask a question about the PDF:")

        if query:
            with st.spinner("Generating answer..."):
                result = rag_chain.invoke(query)
            st.write("**Answer:**", result)

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
    finally:
        
        os.unlink(temp_path)
else:
    st.info("Please upload a PDF file to get started.")