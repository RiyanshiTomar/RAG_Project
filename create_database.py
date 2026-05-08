#load pdf
#split into chunks
#create the embeddings
#store in vector store
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma

load_dotenv()

loader = PyPDFLoader("document Loaders/deeplearning.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

embeddings = MistralAIEmbeddings()

vectorstore = Chroma.from_documents(
    documents = chunks, #chunks pass karna hai docs nahi, kyuki chunks me split ho chuka hai
    embedding = embeddings,
    persist_directory="chroma_db"

)
