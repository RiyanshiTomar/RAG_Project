from langchain_community.document_loaders import PyPDFLoader

#from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter


data = PyPDFLoader("GRU.pdf")

docs = data.load()  #it is like a list --ak page ka ak document banta h pdf m...

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap= 100


)

chunks = splitter.split_documents(docs)  #it will split the documents into chunks of 1000 characters with an overlap of 100 characters between chunks.

print(chunks[0].page_content)  #we can also do indexing here..like docs[0].page_content to get the content of the first page...
#page_content because docs contain both meta data and page content...so we want content only...