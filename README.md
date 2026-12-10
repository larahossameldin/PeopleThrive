# 🍀 PeopleThrive

**An Agentic AI-powered HR Assistant**

PeopleThrive is an AI-powered HR assistant designed to help organizations explore employee attrition factors and discover supportive retention options.

It combines Large Language Models (LLMs), Machine Learning, Retrieval-Augmented Generation (RAG), and Knowledge Graphs in a tool-using agent built with **LangGraph**.

> **Disclaimer:** PeopleThrive is an educational decision-support project. Its predictions are based on a public synthetic dataset and must never be used to make or justify real employment decisions, such as hiring, firing, promotion, or compensation.

## Features

- **Attrition Prediction:** Estimate an employee's attrition risk and identify relevant risk and protective factors.
- **What-if Analysis:** Explore how hypothetical changes in employee circumstances affect the model's estimate.
- **Retention Suggestions:** Explore supportive options that may help improve employee experience.
- **HR Knowledge Retrieval:** Search HR documents and policies using RAG.
- **Knowledge Graph Queries:** Explore relationships between departments, job roles, retention factors, benefits, training programs, and HR policies.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangGraph | Agent workflow and state management |
| Google Gemini | LLM reasoning and tool selection |
| Scikit-learn | Attrition prediction and ML analysis |
| ChromaDB | Vector database for document retrieval |
| Neo4j | HR knowledge graph |
| Docker | Running Neo4j locally |
| Streamlit | User interface |

## How the Agent Works

PeopleThrive uses an LLM-powered agent that decides which action to take based on the user's request.

The agent can:

1. **Call a tool:** Execute an ML, RAG, or knowledge graph operation.
2. **Ask the user:** Request missing information when necessary.
3. **Finish:** Generate a response when sufficient information is available or when a request must be refused.

The workflow is managed by LangGraph, with the agent's state carrying conversation messages, tool results, and execution information between nodes.

### Available Tools

| Tool | Description |
|---|---|
| `predict_attrition_risk` | Estimates an employee's attrition risk. |
| `what_if_attrition` | Compares baseline and hypothetical attrition estimates. |
| `suggest_retention_levers` | Explores supportive retention options. |
| `search_hr_documents` | Retrieves relevant HR information from ChromaDB. |
| `query_hr_graph` | Queries HR relationships stored in Neo4j. |

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/larahossameldin/PeopleThrive.git
cd PeopleThrive
```

### 2. Create and Activate a Virtual Environment

You can use either **Python's built-in `venv`** or **Conda** to create the project environment. Choose one method.

**Option A: Using venv**

Create the environment:

```bash
python -m venv hr
```

Activate it on Windows:

```powershell
.\hr\Scripts\Activate.ps1
```

**Option B: Using Conda**

Create the environment with Python 3.12:

```bash
conda create -n hr python=3.12
```

Activate it:

```bash
conda activate hr
```

**Install the project dependencies**

After activating either environment, run:

```bash
pip install -r requirements.txt
```

Make sure the environment is activated whenever you work on the project.

### 3. Configure Environment Variables

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure the required values, including your Gemini API key and Neo4j connection settings.

Example:

```dotenv
GOOGLE_API_KEY=your_gemini_api_key

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

**Important:**
- Replace the example values with your actual credentials.
- Do not wrap environment variable values in quotation marks.
- Never commit `.env` or share your API keys and passwords.
- If you change environment variables while the application or IDE is running, restart the IDE so the updated values are loaded.

### 4. Build the RAG Index

PeopleThrive uses ChromaDB to store and retrieve information from its HR documents. Run one of the following commands from the project root:

**Download missing documents and build the index:**

```bash
python -m rag.ingest
```

This downloads any missing public documents, then builds the index.

**Build the index using files already on disk:**

```bash
python -m rag.ingest --offline
```

This skips downloading and uses only the documents already available locally.

### 5. Start Neo4j Using Docker

PeopleThrive uses Neo4j as its HR knowledge graph database. Docker allows you to run Neo4j locally without installing it directly on your machine.

First, make sure Docker Desktop is installed and running.

Create and start the Neo4j container:

```bash
docker run -d --name hr-neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:5
```

Replace `your_password` with your chosen password (at least 8 characters).

The command creates a container named `hr-neo4j` and exposes:

- **Neo4j Browser:** http://localhost:7474
- **Bolt connection:** `bolt://localhost:7687`

The Neo4j credentials must match the values configured in `.env`:

```dotenv
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

Keep the password consistent between Docker and `.env`.

**Starting Neo4j in subsequent sessions**

Once the container has been created, you do not need to create it again. Simply start it:

```bash
docker start hr-neo4j
```

To check its status:

```bash
docker ps -a
```

### 6. Test the Neo4j Connection

With the container running and `.env` configured, execute:

```bash
python -m test_neo4j
```

Expected output:

```text
URI: bolt://localhost:7687
User: neo4j
Password set: True
Connected to Neo4j
```

### 7. Run the Application

After configuring the environment and starting the required services, launch the project using its entry point:

```bash
python main.py
```

If using the Streamlit interface, launch its application entry-point file:

```bash
python -m streamlit run interface/app.py
```

## Project Structure

```text
PeopleThrive/
│
├── agent/                 # Agent nodes, workflow logic and prompts
├── ml/                    # Attrition prediction and ML tools
├── rag/                   # Document ingestion and retrieval
├── knowledge_graph/       # Neo4j integration and graph queries
├── infrastructure/        # LLM and database infrastructure
├── helpers/               # Settings and shared helpers
├── utils/                 # Logging and utilities
│
├── assets/                # Project resources and data
├── .env.example           # Environment variable template
├── requirements.txt       # Python dependencies
├── main.py                # Application entry point
└── README.md
```

## Notes

- Ensure Docker Desktop is running before starting the application.
- Neo4j must be running and accessible through the configured Bolt endpoint.
- Keep model artifacts and their required library versions compatible.
- Make sure the ChromaDB collection and Neo4j graph have been populated before testing their respective tools.
- Keep credentials and private configuration files out of version control.

---

**PeopleThrive — Supporting better employee experiences through AI.**