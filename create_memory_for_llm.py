from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
load_dotenv()

 #Reading the PDF File
file_path = "The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND (2).pdf"
loader = PyPDFLoader(file_path)

docs = loader.load()

#Splitting The Parsed Data into chunks

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(docs)
                       

# Embedding Model for Vector Embeddings
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large",
)
 
#Using embedding_model for creating embedding of split docs and storing them in faiss
DB_FAISS_PATH="vectorstore/db-faiss"
db = FAISS.from_documents(texts, embedding_model)
db.save_local(DB_FAISS_PATH)