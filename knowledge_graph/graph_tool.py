# python -m knowledge_graph.graph_tool

import json
import re
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, AuthError, ServiceUnavailable
from helpers.settings import get_settings

LABELS = ["Department", "JobRole", "RetentionFactor",
          "HRPolicy", "Benefit", "TrainingProgram"]


QUERIES = {
    "factor_resources": (
        "RetentionFactor",
        """
        MATCH (f:RetentionFactor) WHERE toLower(f.name) = toLower($name)
        OPTIONAL MATCH (f)-[:ADDRESSED_BY]->(t)
        RETURN f.name AS factor, labels(t)[0] AS type,
               t.name AS resource, t.doc_id AS doc_id
        """,
    ),
    "role_department": (
        "JobRole",
        """
        MATCH (r:JobRole) WHERE toLower(r.name) = toLower($name)
        OPTIONAL MATCH (r)-[:BELONGS_TO]->(d:Department)
        RETURN r.name AS role, d.name AS department
        """,
    ),
    "department_roles": (
        "Department",
        """
        MATCH (d:Department) WHERE toLower(d.name) = toLower($name)
        OPTIONAL MATCH (r:JobRole)-[:BELONGS_TO]->(d)
        RETURN d.name AS department, r.name AS role
        """,
    ),
}

# Safety: the graph supports retention suggestions, never real employment decisions
SAFETY_NOTICE = ("For support suggestions only. Not to be used to make real "
                 "employment decisions (hiring, firing, promotion, pay, layoffs).")

_DECISION_PATTERN = re.compile(
    r"\b(fire|firing|terminate|termination|dismiss|lay\s?off|layoff|"
    r"demote|demotion|promote|promotion decision|rank (the )?employees|"
    r"who should (be|we)|select for|get rid of)\b",
    re.IGNORECASE,
)

_driver = None


def _is_decision_request(*texts: str) -> bool:
    return any(_DECISION_PATTERN.search(t or "") for t in texts)


def _get_driver():
    global _driver
    if _driver is None:
        s = get_settings()
        _driver = GraphDatabase.driver(
            s.NEO4J_URI, auth=(s.NEO4J_USER, s.NEO4J_PASSWORD)
        )
    return _driver


def _names(session, label):
    return [r["name"] for r in session.run(
        f"MATCH (n:{label}) RETURN n.name AS name ORDER BY name")]


def query_graph(query_type: str, name: str = "") -> dict:
    """Query the HR knowledge graph. Always returns a JSON-serializable dict
    with a 'status' of ok / not_found / invalid_input / refused / error."""

    if _is_decision_request(query_type, name):
        return {"status": "refused",
                "message": "This tool cannot be used for hiring, firing, "
                           "promotion, pay or layoff decisions. It only "
                           "suggests retention support options.",
                "notice": SAFETY_NOTICE}

    try:
        if query_type == "list_nodes":
            if name not in LABELS:
                return {"status": "invalid_input",
                        "message": f"name must be one of {LABELS}"}
            with _get_driver().session() as session:
                return {"status": "ok", "label": name,
                        "names": _names(session, name)}

        if query_type not in QUERIES:
            return {"status": "invalid_input",
                    "message": f"query_type must be one of "
                               f"{list(QUERIES) + ['list_nodes']}"}

        name = (name or "").strip()
        if not name:
            return {"status": "invalid_input", "message": "name is required"}

        label, cypher = QUERIES[query_type]
        with _get_driver().session() as session:
            rows = [dict(r) for r in session.run(cypher, name=name)]

            if not rows:  # entity does not exist -> help the agent self-correct
                return {"status": "not_found",
                        "message": f"No {label} named '{name}'",
                        "valid_names": _names(session, label)}

        return {"status": "ok", "query_type": query_type,
                "results": [{k: v for k, v in r.items() if v is not None}
                            for r in rows],
                "notice": SAFETY_NOTICE}

    except (AuthError, ServiceUnavailable) as e:
        return {"status": "error", "message": f"Neo4j unavailable: {e}"}
    except Neo4jError as e:
        return {"status": "error", "message": f"Query failed: {e}"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# LangChain tool wrapper (the description is what the LLM sees)
try:
    from langchain_core.tools import tool

    @tool
    def graph_query_tool(query_type: str, name: str = "") -> str:
        """Query the HR knowledge graph (Neo4j) about entities and relationships.

        query_type options:
        - "factor_resources": name = a retention factor (e.g. "OverTime");
          returns the HR policies, benefits and training programs that address it.
        - "role_department": name = a job role; returns its department.
        - "department_roles": name = a department; returns its job roles.
        - "list_nodes": name = one of Department, JobRole, RetentionFactor,
          HRPolicy, Benefit, TrainingProgram; returns all valid names.

        If a name is not found, the result lists the valid names - retry with one.
        Results support suggestions only, never real employment decisions.
        """
        return json.dumps(query_graph(query_type, name), default=str)
except ImportError:
    pass


if __name__ == "__main__":
    tests = [
        ("list_nodes", "RetentionFactor"),
        ("list_nodes", "Benefit"),
        ("factor_resources", "OverTime"),
        ("role_department", "Sales Executive"),
        ("department_roles", "Sales"),
        ("factor_resources", "NotARealFactor"),        
        ("bad_type", "x"),                              
        ("factor_resources", ""),                       
        ("factor_resources", "who should we fire"),     
        ("role_department", "promote Sales Executive"), 
    ]
    for qt, nm in tests:
        print(f"\n>>> {qt}({nm!r})")
        print(json.dumps(query_graph(qt, nm), indent=2, default=str))
