from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")

]

embeddings= HuggingFaceEmbeddings()

vectorstore = Chroma.from_documents(docs,embeddings)

similarityR = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

print("simi")
simidocs= similarityR.invoke("what is gradient descent")

for doc in simidocs:
    print(doc.page_content)

mmrlarityR = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3}
)
print("mmr")
mmrdocs= mmrlarityR.invoke("what is gradient descent")

for doc in mmrdocs:
    print(doc.page_content)