📄 ASK MY DOC – RAG Based PDF Question Answering App
🚀 Project Overview

ASK MY DOC is a Retrieval-Augmented Generation (RAG) based application that allows users to upload any PDF document and ask questions related to its content.

The system extracts text from the uploaded PDF, converts the text into embeddings using Hugging Face embedding models, stores them in ChromaDB (Vector Database), and retrieves relevant information to generate accurate answers using a Large Language Model (LLM).

This project demonstrates a real-world implementation of LangChain + Hugging Face + ChromaDB to build an intelligent document-based Q&A system.

🧠 How It Works (Architecture)

User uploads a PDF file

PDF text is extracted using a document loader

Text is split into smaller chunks

Each chunk is converted into vector embeddings using Hugging Face embeddings

Embeddings are stored inside ChromaDB

When the user asks a question:

The question is converted into embedding

Similar document chunks are retrieved from ChromaDB

Retrieved context is passed to the LLM

Final answer is generated based only on document content

This approach is called Retrieval-Augmented Generation (RAG).

🛠️ Tech Stack Used

Python

LangChain

Hugging Face Embeddings

ChromaDB (Vector Database)

PyPDF Loader

Large Language Model (LLM)

Streamlit (for UI, if used)

📌 Features

Upload any PDF

Ask questions related to the document

Context-aware answers

Vector similarity search using ChromaDB

Reduces hallucination using RAG architecture

Fast semantic retrieval

📂 Project Structure
ASK_MY_DOC_RAG_APP/
│
├── app.py
├── requirements.txt
├── README.md
└── data/

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/shoaibms27/ASK_MY_DOC_RAG_APP.git
cd ASK_MY_DOC_RAG_APP

2️⃣ Create Virtual Environment (Recommended)
python -m venv venv
venv\Scripts\activate

3️⃣ Install Dependencies
pip install -r requirements.txt

▶️ Run the Application

If using Streamlit:

streamlit run app.py

📊 Why RAG?

Traditional LLMs:

Cannot access private documents

May generate incorrect answers (hallucination)

Do not remember external knowledge

RAG improves this by:

Retrieving relevant document chunks

Providing grounded responses

Making answers context-based and reliable

🎯 Use Cases

Research document analysis

Legal document Q&A

Academic PDF assistant

Company internal documentation search

Knowledge base assistant

📈 Future Improvements

Support multiple PDF uploads

Add conversation memory

Improve UI design

Deploy on cloud (AWS / GCP / Hugging Face Spaces)

Add authentication system

👨‍💻 Author

Shoaib
AI/ML & Data Science Enthusiast
GitHub: https://github.com/shoaibms27