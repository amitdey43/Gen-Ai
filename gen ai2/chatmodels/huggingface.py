from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
llm = HuggingFaceEndpoint(
    repo_id="microsoft/Phi-3-mini-4k-instruct"
    
   
)
model= ChatHuggingFace(llm=llm)
response = model.invoke("Why kholi is king?")
print(response.content)



