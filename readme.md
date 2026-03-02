<h1>Local RAG with Ollama Prof of Concept</h1>

<h2>Prerequisites</h2>
<ul>
  <li>Python 3.11+</li>
  <li>uv 0.10.4+</li>
</ul>

<h2>Installation</h2>
<h3>1. Clone the repository:</h3>

```
git clone https://github.com/lCamiloR/local-ollama-rag
cd local-ollama-rag
```

<h3>2. Create a virtual environment</h3>

```
uv init
```

<h3>3. Activate the virtual environment</h3>

```
.venv\Scripts\Activate
(or on Mac): source .venv/bin/activate
```

<h3>4. Install libraries</h3>

```
uv sync
```

<h2>Executing the scripts</h2>

- Open a terminal in VS Code

- Execute the following command:

```
python run src/embedding_ingestion.py
streamlit run src/chatbot.py
```

<h2>Further reading</h2>
<ul>
<li>https://www.ibm.com/think/topics/vector-embedding</li>
<li>https://ollama.com/blog/embedding-models</li>
<li>https://python.langchain.com/docs/integrations/vectorstores/chroma/</li>
<li>https://python.langchain.com/docs/integrations/text_embedding/ollama/</li>
<li>https://ollama.com/library/mxbai-embed-large</li>
<li>https://ollama.com/library/qwen3</li>
</ul>
