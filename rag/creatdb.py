from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma 
from dotenv import load_dotenv
load_dotenv()

text = TextLoader("test/random.txt")
data= text.load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=10,
)
chunks= splitter.split_documents(data)
embedding_model = GoogleGenerativeAIEmbeddings(
    model= 'gemini-embedding-2',
    dimensions=52
)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="c-db"
)