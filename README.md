Edital IA — Assistente Inteligente para Consulta de Editais

1. Sobre o projeto

O Edital IA é uma aplicação desenvolvida em Python que utiliza a técnica RAG (Retrieval-Augmented Generation) para permitir consultas inteligentes a documentos PDF de concursos públicos.

O sistema permite que o usuário envie um edital em PDF e faça perguntas sobre seu conteúdo. A aplicação recupera trechos relevantes do documento e utiliza inteligência artificial para elaborar respostas fundamentadas nas informações encontradas.

2. Objetivo

Facilitar a consulta de informações presentes em editais de concursos públicos, permitindo localizar dados como:

* Cargos e requisitos de escolaridade;
* Jornada de trabalho;
* Remuneração;
* Etapas do concurso;
* Datas e prazos;
* Regras previstas no edital.

O objetivo é oferecer respostas contextualizadas, com indicação das páginas utilizadas como fonte.

3. Tecnologias utilizadas

* Python: linguagem de programação principal.
* Streamlit: desenvolvimento da interface web.
* PyMuPDF: extração de texto dos arquivos PDF.
* Sentence Transformers: geração de embeddings para representação semântica dos textos.
* ChromaDB: armazenamento e recuperação dos trechos vetorizados.
* Google Gemini: geração das respostas com inteligência artificial.
* Python-dotenv: gerenciamento de variáveis de ambiente.

4. Funcionamento do sistema

O projeto utiliza o fluxo RAG, dividido nas seguintes etapas:

1. O usuário envia um edital em PDF.
2. O sistema extrai o texto do documento.
3. O conteúdo é dividido em trechos menores (chunks).
4. São gerados embeddings para representar semanticamente os trechos.
5. Os dados são armazenados no ChromaDB.
6. O usuário realiza uma pergunta.
7. O sistema recupera os trechos mais relevantes.
8. O Gemini utiliza o contexto recuperado para elaborar a resposta.
9. A aplicação apresenta a resposta e as páginas consultadas.

Funcionamento do sistema
Estratégia de recuperação de informações

O sistema utiliza uma estratégia híbrida de recuperação, combinando:

• Busca vetorial: localiza trechos semanticamente relacionados à pergunta.
• Busca textual: identifica trechos que apresentam palavras coincidentes com os termos da consulta.
• Filtro por documento: permite restringir a recuperação ao arquivo selecionado.
• Eliminação de duplicidades: evita encaminhar trechos repetidos ao modelo generativo.

Parâmetros técnicos identificados na implementação:

• Tamanho dos chunks: 800 caracteres.
• Sobreposição (overlap): 200 caracteres.
• Resultados da busca vetorial: até 10 por consulta.
• Resultados da busca textual: até 10.
• Contexto final: até 20 trechos.

5. Base de conhecimento

Para o desenvolvimento e a validação inicial, foi utilizado o Edital nº 001/2026 do Concurso Público da Prefeitura Municipal de Tangará/RN.

O documento possui 44 páginas, com conteúdo útil selecionado para compor a base de conhecimento do projeto.

Base de conhecimento

O edital utilizado como referência possui 44 páginas, das quais 25 páginas foram consideradas conteúdo útil para a construção e validação da base de conhecimento.

Os trechos armazenados possuem metadados que identificam o nome do arquivo e a página de origem, permitindo relacionar as respostas às partes correspondentes do documento.

6. Como executar o projeto

Pré-requisitos

* Python instalado;
* Visual Studio Code;
* Chave de API do Google Gemini.

Instalação

Abra o terminal na pasta do projeto e execute:

python -m venv .venv

Instale as bibliotecas necessárias:

.\.venv\Scripts\python.exe -m pip install streamlit pymupdf chromadb langchain sentence-transformers google-genai python-dotenv

Configuração da API

Crie um arquivo .env na pasta principal do projeto:

GEMINI_API_KEY=sua_chave_de_api

Substitua o texto de exemplo pela sua própria chave, sem compartilhá-la publicamente.

Inicialização

Execute:

.\.venv\Scripts\python.exe -m streamlit run app.py

A aplicação será aberta no navegador, normalmente no endereço:

http://localhost:8501

7. Resultados esperados

A aplicação permite consultar informações do edital por meio de perguntas em linguagem natural, apresentando respostas baseadas nos trechos recuperados e indicando as páginas utilizadas.

O sistema também possui instruções para evitar respostas inventadas quando as informações não são encontradas no contexto recuperado.

8. Considerações finais

O desenvolvimento do Edital IA permitiu aplicar conceitos de processamento de documentos, embeddings, bancos de dados vetoriais, recuperação semântica e integração com modelos de inteligência artificial.

O projeto demonstra uma aplicação prática da arquitetura RAG para facilitar o acesso a informações de documentos extensos.