from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

data = TextLoader("test/random.txt")
res= data.load()
splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=10,
    chunk_overlap=0,
)

splitterr = CharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=50,
    chunk_overlap=0,
)
text=splitter.split_documents(res)
for tex in text:
    print(tex.page_content)

print()
print()

chunks = splitterr.create_documents(
    [doc.page_content for doc in res]
)

for chunk in chunks:
    print(chunk.page_content)