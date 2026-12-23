from dotenv import load_dotenv
load_dotenv()

from langchain_openrouter import ChatOpenRouter

model = ChatOpenRouter(model="auto")

response= model.invoke("virat kholi total century in international after 13th dec 2026 match")
print(response.content)