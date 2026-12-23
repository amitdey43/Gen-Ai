
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Load a small Hugging Face model locally
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 512,
        "do_sample":False,
        "temperature": 0.7,
        "repetition_penalty": 1.2
    }
)

# Ask a question
response = llm.invoke("Who is Virat Kohli?")

print(response)
