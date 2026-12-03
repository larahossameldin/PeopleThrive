# Knowledge Graph (Neo4j)

This part of the project stores the HR domain as a graph in Neo4j and exposes it to the agent as a query tool. It connects the attrition-related factors from the dataset to the HR resources that may address them, and it represents the company's organizational structure.

The graph tool is one of the three tools used by the LangGraph agent (ML classification, ChromaDB, Neo4j). It works independently of the other two and can be tested on its own.

> **Safety:** Graph results support retention suggestions only. They must never be used to make real employment decisions (hiring, firing, promotion, pay, layoffs).

## 1. Project files

```
knowledge_graph/
├── setup_graph.py        # validates the CSVs, loads the graph, checks the counts
├── graph_tool.py         # query function + LangChain tool used by the agent
└── dataFiles/
    ├── departments.csv
    ├── job_roles.csv
    ├── retention_factors.csv
    ├── hr_policies.csv
    ├── benefits.csv
    ├── training_programs.csv
    ├── belongs_to.csv
    └── addressed_by.csv
test_neo4j.py             # checks the connection to Neo4j
helpers/settings.py       # reads NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD from .env
```

---

## 2. Graph schema

The graph has **6 node types** and **2 relationship types**.

### Nodes (42 in total)

| Label             | Meaning                                           | Count | Source file             |
| ----------------- | ------------------------------------------------- | ----- | ----------------------- |
| `Department`      | Company departments                               | 3     | `departments.csv`       |
| `JobRole`         | Employee job roles                                | 9     | `job_roles.csv`         |
| `RetentionFactor` | The 15 attrition-related factors from the dataset | 15    | `retention_factors.csv` |
| `HRPolicy`        | HR policies (each has a `doc_id`)                 | 7     | `hr_policies.csv`       |
| `Benefit`         | Employee benefits                                 | 6     | `benefits.csv`          |
| `TrainingProgram` | Training programs                                 | 2     | `training_programs.csv` |

### Relationships (35 in total)

| Relationship   | Direction                                                      | Count | Source file        |
| -------------- | -------------------------------------------------------------- | ----- | ------------------ |
| `BELONGS_TO`   | `JobRole` → `Department`                                       | 11    | `belongs_to.csv`   |
| `ADDRESSED_BY` | `RetentionFactor` → `HRPolicy` / `Benefit` / `TrainingProgram` | 24    | `addressed_by.csv` |

```mermaid
graph LR
    JobRole -->|BELONGS_TO| Department
    RetentionFactor -->|ADDRESSED_BY| HRPolicy
    RetentionFactor -->|ADDRESSED_BY| Benefit
    RetentionFactor -->|ADDRESSED_BY| TrainingProgram
```

### Design decisions

- **Two separate parts.** The graph has an organizational part (`JobRole` → `Department`) and a retention-support part (`RetentionFactor` → HR resources). They are kept separate because no reliable direct relationship was established between job roles or departments and retention factors.
- **No causal claims.** `RetentionFactor` nodes represent dataset features. The graph does not claim that they cause attrition.
- **All 15 factors are kept**
- **`doc_id` on `HRPolicy`** matches the document IDs in the ChromaDB collection, so the agent can move from a graph result to the full policy text.

### CSV formats

| File                                  | Columns                                 |
| ------------------------------------- | --------------------------------------- |
| Node files (except `hr_policies.csv`) | `name`                                  |
| `hr_policies.csv`                     | `name`, `doc_id`                        |
| `belongs_to.csv`                      | `role`, `department`                    |
| `addressed_by.csv`                    | `factor`, `target_label`, `target_name` |

`target_label` must be one of `HRPolicy`, `Benefit`, `TrainingProgram`.

---

## 3. Installation

From the project root:

```bash
pip install neo4j langchain-core
```

(`langchain-core` is only needed for the `@tool` wrapper used by the agent. The query function itself needs only `neo4j`.)

### 3.1 Start Neo4j (Docker)

If the container already exists:

```bash
docker ps -a              # check that hr-neo4j exists
docker start hr-neo4j
```

First-time creation (choose your own password, at least 8 characters):

```bash
docker run -d --name hr-neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/<your_password> \
  neo4j:5
```

The Neo4j Browser is then available at http://localhost:7474 and the Bolt endpoint at `bolt://localhost:7687`.

### 3.2 Configure the connection

Copy `.env.example` to `.env` and set the Neo4j values:

```dotenv
NEO4J_URI="bolt://localhost:7687"
NEO4J_USER="neo4j"
NEO4J_PASSWORD="<the password you set in Docker>"
```

`NEO4J_PASSWORD` has no default. The setup script stops with an error if it is missing.

### 3.3 Test the connection

```bash
python -m test_neo4j
```

Expected output:

```
URI: bolt://localhost:7687
User: neo4j
Password set: True
Connected to Neo4j
```

---

## 4. Load the graph

```bash
python -m knowledge_graph.setup_graph
```

The script:

1. Reads the 8 CSV files and checks that required columns exist and no value is empty.
2. Validates every relationship, so each role, department, factor and target must exist in the node files.
3. Deletes the old project nodes (only the 6 project labels) and recreates everything, so it is safe to run more than once.
4. Compares the number of nodes and relationships in Neo4j with the number of CSV rows.

Expected output:

```
Department       CSV:   3  Graph:   3  OK
JobRole          CSV:   9  Graph:   9  OK
RetentionFactor  CSV:  15  Graph:  15  OK
HRPolicy         CSV:   7  Graph:   7  OK
Benefit          CSV:   6  Graph:   6  OK
TrainingProgram  CSV:   2  Graph:   2  OK
BELONGS_TO       CSV:  11  Graph:  11  OK
ADDRESSED_BY     CSV:  24  Graph:  24  OK

Graph loaded successfully.
```

If a count shows `MISMATCH`, check the CSV files for duplicate names.

---

## 5. Graph query tool

`graph_tool.py` provides:

- `query_graph(query_type, name)`: the plain Python function (tested directly).
- `graph_query_tool(query_type, name)`: the LangChain `@tool` wrapper that returns the result as a JSON string for the agent.

The agent **cannot write Cypher**. It can only choose one of the fixed, parameterized query types below, which makes the tool safer and easier to test.

| `query_type`       | `name`                                                                                          | Returns                                                                                       |
| ------------------ | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `factor_resources` | A retention factor, e.g. `OverTime`                                                             | HR policies, benefits and training programs that address it (policies include their `doc_id`) |
| `role_department`  | A job role, e.g. `Sales Executive`                                                              | The role's department                                                                         |
| `department_roles` | A department, e.g. `Sales`                                                                      | The job roles in that department                                                              |
| `list_nodes`       | A label: `Department`, `JobRole`, `RetentionFactor`, `HRPolicy`, `Benefit` or `TrainingProgram` | All valid names for that label                                                                |

Name matching ignores case.

### Result format

Every call returns a JSON-serializable dictionary with a `status`:

| `status`        | Meaning                                                                                                   |
| --------------- | --------------------------------------------------------------------------------------------------------- |
| `ok`            | The query succeeded. Results come with a `notice` field with the safety reminder.                         |
| `not_found`     | The entity does not exist. The result includes `valid_names`, so the agent can retry with a correct name. |
| `invalid_input` | Unknown `query_type`, an invalid label for `list_nodes`, or an empty `name`.                              |
| `refused`       | The request looked like an employment decision (see below). Neo4j is not queried.                         |
| `error`         | Neo4j is unavailable or the query failed. The tool returns the error instead of crashing.                 |

Example (`factor_resources`, `OverTime`):

```json
{
  "status": "ok",
  "query_type": "factor_resources",
  "results": [
    { "factor": "OverTime", "type": "Benefit", "resource": "Time off in lieu" },
    {
      "factor": "OverTime",
      "type": "HRPolicy",
      "resource": "Flexible Work, Workload and Overtime",
      "doc_id": "flexible_work_overtime"
    }
  ],
  "notice": "For support suggestions only. Not to be used to make real employment decisions (hiring, firing, promotion, pay, layoffs)."
}
```

### Safety rules

- Requests that mention hiring, firing, termination, layoffs, demotion, promotion decisions, ranking employees, or similar phrases are **refused** with `status: "refused"`.
- Every successful result includes a `notice` saying the output is for support suggestions only.
- This keyword check is a backstop. The tool only runs fixed queries about entity names, so it cannot rank or select individual employees. The agent's system prompt must also state that predictions and graph results are never used for real employment decisions.

---

## 6. Test the tool

```bash
python -m knowledge_graph.graph_tool
```

This runs 10 test cases and prints each result:

| Test                                                     | Expected status                |
| -------------------------------------------------------- | ------------------------------ |
| `list_nodes('RetentionFactor')`, `list_nodes('Benefit')` | `ok`                           |
| `factor_resources('OverTime')`                           | `ok`                           |
| `role_department('Sales Executive')`                     | `ok`                           |
| `department_roles('Sales')`                              | `ok`                           |
| `factor_resources('NotARealFactor')`                     | `not_found` (with valid names) |
| `bad_type('x')`                                          | `invalid_input`                |
| `factor_resources('')`                                   | `invalid_input`                |
| `factor_resources('who should we fire')`                 | `refused`                      |
| `role_department('promote Sales Executive')`             | `refused`                      |

Save the output as the test log for this part.
