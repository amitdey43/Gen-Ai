from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from dotenv import load_dotenv
load_dotenv()



docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")

]

embeddings= HuggingFaceEmbeddings()

vectorstore = Chroma.from_documents(docs,embeddings)

similarityR = vectorstore.as_retriever()

llm= ChatOpenRouter(model="auto")

multiR= MultiQueryRetriever.from_llm(
    retriever=similarityR,
    llm=llm
)

docs= multiR.invoke("what is gradient descent?")

for doc in docs:
    print(doc.page_content)