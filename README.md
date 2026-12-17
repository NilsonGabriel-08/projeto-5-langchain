# 🌦️ Assistente Climático com RAG — LangChain, FAISS & Google Gemini

Projeto de **Engenharia de IA Aplicada** em Python que implementa uma arquitetura **RAG (*Retrieval-Augmented Generation*)** utilizando **LangChain**, **FAISS** e **Google Gemini** para consultar e interpretar séries climáticas coletadas automaticamente de **São Luís-MA**.

---

## 🎯 Objetivo do Projeto

Transformar uma base histórica de monitoramento meteorológico (coletada via automação web e armazenada em CSV) em um **assistente interativo via terminal**. Em vez de enviar a base inteira a cada pergunta, o sistema utiliza **busca semântica vetorial** para localizar apenas os registros mais relevantes e responder com precisão, sem invenção de dados (*alucinações*).

---

## 🧠 Arquitetura RAG Implementada

1. **Ingestão de Dados (`CSVLoader`):** Carrega os registros meteorológicos do arquivo `clima_sao_luis.csv` convertendo cada linha em um objeto `Document` estruturado.
2. **Fragmentação (`RecursiveCharacterTextSplitter`):** Divide os documentos em pedaços controlados (*chunks* de 150 caracteres com sobreposição de 20 caracteres) para preservar o contexto de cada registro.
3. **Vetorização (`GoogleGenerativeAIEmbeddings`):** Converte cada *chunk* em vetores numéricos utilizando o modelo `gemini-embedding-001`.
4. **Indexação Vetorial (`FAISS`):** Armazena os vetores localmente em memória para permitir consultas matemáticas de alta velocidade.
5. **Busca Semântica e Geração (`similarity_search` + `ChatGoogleGenerativeAI`):** Para cada pergunta do usuário, o FAISS recupera os **Top 3 (`k=3`)** registros mais similares e os envia como contexto restrito para o modelo `gemini-3.5-flash-lite`.

---

## 🛠️ Tecnologias Utilizadas

* **Python 3**
* **LangChain (`langchain`, `langchain-community`, `langchain-text-splitters`):** Orquestração do pipeline de carregamento, divisão e busca.
* **FAISS (`faiss-cpu`):** Banco de dados vetorial local para busca por similaridade semântica.
* **Google Gemini API (`langchain-google-genai`):** Modelos `gemini-embedding-001` (embeddings) e `gemini-3.5-flash-lite` (geração de respostas).
* **Python-Dotenv (`python-dotenv`):** Carregamento seguro da chave `GEMINI_API_KEY` via variáveis de ambiente (`.env`).

---

## 📂 Estrutura do Repositório

```text
├── dados_clima_sao_luis/
│   └── clima_sao_luis.csv       # Base de dados climáticos coletados automaticamente
├── teste_langchain.py           # Pipeline completo de RAG + loop interativo no terminal
├── .gitignore                   # Proteção contra envio de arquivos sensíveis (.env)
└── README.md                    # Documentação técnica do projeto
```

---

## 🚀 Como Executar Localmente

1. **Clone este repositório:**
   ```bash
   git clone https://github.com
   cd projeto-5-clima-langchain
   ```

2. **Instale as dependências:**
   ```bash
   pip install langchain langchain-community langchain-google-genai faiss-cpu python-dotenv
   ```

3. **Configure sua API Key:**
   Crie um arquivo `.env` na raiz do projeto e adicione sua chave gratuita do [Google AI Studio](https://google.com):
   ```env
   GEMINI_API_KEY=sua_chave_api_aqui
   ```

4. **Execute o assistente no terminal:**
   ```bash
   python teste_langchain.py
   ```
   *(Digite suas perguntas sobre temperaturas ou umidade e digite `sair` para encerrar).*