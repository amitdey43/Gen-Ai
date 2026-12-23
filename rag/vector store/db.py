from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter
load_dotenv()

text = TextLoader("test/random.txt")
data= text.load()

splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=10,
    chunk_overlap=0,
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

result=vectorstore.similarity_search("what is uswed for data analysis?",k=2)

for r in result:
    print(r.page_content)
    print()