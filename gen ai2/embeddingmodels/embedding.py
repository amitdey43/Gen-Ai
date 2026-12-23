from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model= 'gemini-embedding-2',
    dimensions=5
)

texts=[
    "heloo modna",
    "modna gandu max",
    "dge fbfd fdgdffg"
]
vector = embeddings.embed_documents(texts)

print(vector)