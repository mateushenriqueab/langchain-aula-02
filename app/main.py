from dotenv import load_dotenv
from fastapi import FastAPI

# Declaro que vou usar a integração do LangChain com o Gemini.
# Poderia utilizar também outros provedores, como Claude ou OpenAI.
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore

from app.schemas import QuestionRequest, QuestionResponse


# Carrego as variáveis que incluímos no arquivo .env,
# incluindo a chave do Google gerada no AI Studio.
load_dotenv()

# Criamos nosso servidor HTTP utilizando FastAPI.
app = FastAPI(
    title="Minha primeira API com IA",
    version="1.0.0"
)

# Declaramos o modelo de LLM que vamos utilizar
# e configuramos sua temperatura.
#
# A temperatura controla o nível de variação das respostas.
# Valores menores deixam as respostas mais previsíveis;
# valores maiores permitem respostas mais variadas e criativas.
model = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)

vector_store = InMemoryVectorStore(
    embeddings
)

with open("app/contexto.txt", "r", encoding="utf-8") as file:
    texto = file.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

documentos = text_splitter.create_documents([
    texto
])

vector_store.add_documents(
    documentos
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Você é um assistente especializado em responder sobre uma meta de empresa.

        Responda sempre:
        - em português;
        - de forma objetiva;
        - utilizando linguagem didática;
        - utilizar apenas o contexto fornecido
        - Se a resposta não estiver no contexto, informe que não possui essa informação.

        "{context}"
        
        """
    ),
    (
        "human",
        "{question}"
    )
])


@app.post(
    "/ask",
    response_model=QuestionResponse
)
def ask(request: QuestionRequest):

    #realizando uma busca por similaridade convertendo o texto da request em vetor numérico
    documentos = vector_store.similarity_search(
    request.question
    )

    #encontrado os textos para fornecer contexto
    context = "\n\n".join(
    documento.page_content
    for documento in documentos
    )

    #processamos o template do prompt agora adicionando contexto
    prompt_formatado = prompt.invoke({
        "question": request.question,
        "context": context
    })

    # 2. Depois enviamos o resultado para o modelo
    response = model.invoke(prompt_formatado)


    return QuestionResponse(
        answer=response.content
    )