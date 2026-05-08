from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

docs = [
    Document(page_content="This is the first document.", metadata={"source": "doc1"}),
    Document(page_content="This is the second document.", metadata={"source": "doc2"}), 
    Document(page_content="This is the third document.", metadata={"source": "doc3"})
]
embeddings = MistralAIEmbeddings()

vectorstore = Chroma.from_documents(
    documents = docs, 
    embedding = embeddings,
    persist_directory="chroma_db"

)

result = vectorstore.similarity_search("second document", k=2)   #here I give query, vector store will not generate answer, they only helpful for retriveal, LLM will generate answer based on retrieved documents.here 2 means top 2 results dedo

for r in result:
    print(r.page_content)
    print(r.metadata)

print("************************")

retriver = vectorstore.as_retriever()  #retriever ban gaya, ab is retriever se query kar sakte hai, retriever vector store ke andar se relevant documents ko retrieve karega based on query

docs = retriver.invoke("second document")

for d in docs:
    print(d.page_content)
    print(d.metadata)




