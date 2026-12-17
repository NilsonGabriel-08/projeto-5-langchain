import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

loader = CSVLoader(file_path="dados_clima_sao_luis/clima_sao_luis.csv",encoding="utf-8")
documentos = loader.load()

divisor = RecursiveCharacterTextSplitter(
    chunk_size = 150,
    chunk_overlap = 20
)

chunks = divisor.split_documents(documentos)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key = os.getenv("GEMINI_API_KEY")
)
llm = ChatGoogleGenerativeAI(
        model = "gemini-3.5-flash-lite",
        google_api_key = os.getenv("GEMINI_API_KEY")
    )
banco_vetorial = FAISS.from_documents(chunks,embeddings)
while True:
    pergunta = input("Qual sua duvida sobre Sao Luis-MA")
    if pergunta.lower() == 'sair':
        print("programa encerrado")
        break
    trechos_relevantes = banco_vetorial.similarity_search(pergunta, k=3)
    contexto = "\n\n".join([t.page_content for t in trechos_relevantes])

    resposta = llm.invoke(f"resposta usando apenas estes dados: \n{contexto}\n\nPerdunta: {pergunta}")
    print(f"\nChunks selecionados pelo banco vetorial: {len(trechos_relevantes)}")
    print('\nresposta gemini via LangChain:')
    print(resposta.content[0] ["text"])
