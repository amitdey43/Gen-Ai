from dotenv import load_dotenv
load_dotenv()

from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage,AIMessage,HumanMessage

model = ChatOpenRouter(model="auto")

message = [
    SystemMessage(content="you are a goofy AI make jokes in everything")
]
while True:
    prompt = input("You: ")
    message.append(HumanMessage(content=prompt))
    if prompt=="0":
        break
    response= model.invoke(message)
    message.append(AIMessage(content=response.content))
    print("Bot: "+response.content)

print(message)