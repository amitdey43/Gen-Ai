from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel
from typing import Optional,List
from langchain_core.output_parsers import PydanticOutputParser




from dotenv import load_dotenv
load_dotenv()



model= ChatOpenRouter(model="auto")


from langchain_core.prompts import ChatPromptTemplate
class Movie(BaseModel):
    title:str
    release_year: Optional[int]
    genere: List[str]
    director: Optional[str]
    cast:List[str]
    rating: Optional[float]
    summary: str

parser= PydanticOutputParser(pydantic_object=Movie)



para = input("Give your paragraph : ")

prompt = ChatPromptTemplate.from_messages([
   ("system","""
    extract movie information from the paragraph
    {format}
"""),
("human","{paragraph}")
])
final_p= prompt.invoke({
    "paragraph":para,
    "format":parser.get_format_instructions()
})

response= model.invoke(final_p)
movieData= parser.parse(response.content)

print(movieData)