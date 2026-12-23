from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openrouter import ChatOpenRouter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# embedding = HuggingFaceEmbeddings()
embedding_model = GoogleGenerativeAIEmbeddings(
    model= 'gemini-embedding-2',
    dimensions=52
)

vectorstore= Chroma(
    persist_directory="c-db",
    embedding_function=embedding_model
)

mretriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":3,
        "fetch_k":7,
        "lambda_mult":0.5
    }
)

llm= ChatOpenRouter(model="auto")

multiR = MultiQueryRetriever.from_llm(
    retriever=mretriever,
    llm=llm
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         """
            You are a helpful AI assistant.
            Use only The provided context to answer the question.
            if the answer is not present in the context,
            say: "I could not find the answer in the document."
         """),
         (
             "human",
             """
                Context: {context}
                Question: {question}
             """
         )
    ]
)

print("RAG system created")

print("press 0 to exit")

while True:
    query= input("You : ")
    if query=="0":
        break

    docs = multiR.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    finalP = prompt.invoke({
        "context":context,
        "question":query
    })

    response= llm.invoke(finalP)

    print(f"\n AI: {response.content}")