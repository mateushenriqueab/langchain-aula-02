from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        description="Pergunta que será enviada para a IA"
    )


class QuestionResponse(BaseModel):
    answer: str