from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage
load_dotenv()

#Load Database
DB_FAISS_PATH="vectorstore/db-faiss"
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large",
)
db=FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)

#Took User Query and did similarity search on the database to find most relevant chunks

#Setting up Base retriever for ContextualCompressionRetriever

base_retriever=db.as_retriever(search_kwargs={"k": 5})

#Setting Up Compressor Using a llm
llm = ChatOpenAI(model="gpt-4o")
compressor= LLMChainExtractor.from_llm(llm)

#Creating the Contextual Compression Retriever
compression_retriever=ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)

query=input("> ")
search_results =compression_retriever.invoke(query)


context="\n\n\n".join([f"Page Content:{result.page_content}\nPage Number: {result.metadata['page_label']}\n " for result in search_results ])
 
SYSTEM_PROMPT=f""" 
You are a helpful AI Medical Assistant. 
Provide a detailed, thorough explanation to the user’s question based strictly on the provided context.  
If relevant, include definitions, causes, symptoms, and treatment options.  
Always mention the correct page numbers where the information can be found.

context:{context}

"""

llm = ChatOpenAI(
    model="gpt-4o",  
    temperature=0.5
)
messages = [
    SystemMessage(content=SYSTEM_PROMPT),
    HumanMessage(content=query)
]
response = llm.invoke(messages)
print(response.content)

