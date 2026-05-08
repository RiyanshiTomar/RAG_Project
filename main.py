from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = MistralAIEmbeddings()

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5  #lambda_mult is the parameter that controls the balance between relevance and diversity in the retrieved results. A higher lambda_mult value will prioritize relevance, while a lower value will prioritize diversity.
        }
)

llm = ChatMistralAI(model="mistral-small-2506")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant for answering questions based on retrieved documents."
        " If you don't know the answer, say you don't know. Always use all the relevant documents to answer the question."),

        ("human", 
         """Context: {context}
         Question: {question}
         """)


    ]
)

print("Rag system ready to answer your questions based on retrieved documents.\n")
print("press 0 to exit")

while True:
    query = input("\nEnter your question: ")

    if query == "0":
        print("Exiting the RAG system. Goodbye!")
        break

    retrieved_docs = retriever.invoke(query)

    context = "\n".join([doc.page_content for doc in retrieved_docs])

    final_prompt = prompt.format_prompt(context=context, question=query)

    answer = llm.invoke(final_prompt.to_messages())

    print("\nAnswer:\n")
    print(answer.content)
