from langchain_community.document_loaders import WebBaseLoader

url = "https://www.krishnaik.in/ai-roadmaps"

data = WebBaseLoader(url)

docs = data.load()
print(docs[0].page_content)