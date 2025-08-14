from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

app = FastAPI(title="Gemini Chat API", version="1.0")

chat_model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY
)

class ChatRequest(BaseModel):
    prompt: str
    context: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str

@app.post("/chat", response_model=ChatResponse)
async def chat_with_gemini(request: ChatRequest):

    prompt_template = ChatPromptTemplate.from_template(
        "You are a friendly assistant. {context} Question: {question}"
    )


    chain = prompt_template | chat_model | StrOutputParser()


    inputs = {
        "context": request.context or "",
        "question": request.prompt
    }

    answer = chain.invoke(inputs)

    return ChatResponse(answer=answer)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)