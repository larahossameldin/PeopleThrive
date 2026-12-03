# docker ps
# docker start hr-neo4j
# python -m knowledge_graph.setup_graph

import csv
from pathlib import Path
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable
from helpers.settings import get_settings

SEED_DIR = Path(__file__).parent / "dataFiles"

NODE_FILES = {
    "Department": ("departments.csv", ["name"]),
    "JobRole": ("job_roles.csv", ["name"]),
    "RetentionFactor": ("retention_factors.csv", ["name"]),
    "HRPolicy": ("hr_policies.csv", ["name", "doc_id"]),
    "Benefit": ("benefits.csv", ["name"]),
    "TrainingProgram": ("training_programs.csv", ["name"]),
}

TARGET_LABELS = ["HRPolicy", "Benefit", "TrainingProgram"]


def read_csv(filename, required_columns):
    with open(SEED_DIR / filename, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        if not set(required_columns).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {filename}")

        rows = [
            {k: v.strip() for k, v in row.items()}
            for row in reader
        ]

    for line, row in enumerate(rows, 2):
        for col in required_columns:
            if not row[col]:
                raise ValueError(f"{filename}, line {line}: empty {col}")

    return rows


def validate_links(nodes, belongs_to, addressed_by):
    names = {
        label: {row["name"] for row in rows}
        for label, rows in nodes.items()
    }

    for row in belongs_to:
        if row["role"] not in names["JobRole"]:
            raise ValueError(f"Unknown JobRole: {row['role']}")
        if row["department"] not in names["Department"]:
            raise ValueError(f"Unknown Department: {row['department']}")

    for row in addressed_by:
        if row["factor"] not in names["RetentionFactor"]:
            raise ValueError(f"Unknown RetentionFactor: {row['factor']}")

        label = row["target_label"]

        if label not in TARGET_LABELS:
            raise ValueError(f"Invalid target label: {label}")

        if row["target_name"] not in names[label]:
            raise ValueError(f"Unknown {label}: {row['target_name']}")


def main():
    try:
        # Read CSV files
        nodes = {
            label: read_csv(filename, columns)
            for label, (filename, columns) in NODE_FILES.items()
        }

        belongs_to = read_csv("belongs_to.csv", ["role", "department"])
        addressed_by = read_csv(
            "addressed_by.csv", ["factor", "target_label", "target_name"]
        )

        # Check relationship references
        validate_links(nodes, belongs_to, addressed_by)

        settings = get_settings()

        if not settings.NEO4J_PASSWORD:
            raise ValueError("NEO4J_PASSWORD is missing from .env")

        with GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
        ) as driver:

            with driver.session() as session:

                # Delete old project graph
                for label in NODE_FILES:
                    session.run(f"MATCH (n:{label}) DETACH DELETE n")

                # Create nodes
                for label, rows in nodes.items():
                    session.run(
                        f"UNWIND $rows AS row "
                        f"MERGE (n:{label} {{name: row.name}}) "
                        "SET n += row",
                        rows=rows
                    )

                # Create BELONGS_TO relationships
                session.run("""
                    UNWIND $rows AS row
                    MATCH (r:JobRole {name: row.role})
                    MATCH (d:Department {name: row.department})
                    MERGE (r)-[:BELONGS_TO]->(d)
                """, rows=belongs_to)

                # Create ADDRESSED_BY relationships
                for label in TARGET_LABELS:
                    rows = [
                        r for r in addressed_by
                        if r["target_label"] == label
                    ]

                    session.run(f"""
                        UNWIND $rows AS row
                        MATCH (f:RetentionFactor {{name: row.factor}})
                        MATCH (t:{label} {{name: row.target_name}})
                        MERGE (f)-[:ADDRESSED_BY]->(t)
                    """, rows=rows)

                # Verify graph counts
                checks = [
                    (label, f"MATCH (n:{label}) RETURN count(n) AS c", len(rows))
                    for label, rows in nodes.items()
                ]

                checks += [
                    ("BELONGS_TO",
                     "MATCH ()-[r:BELONGS_TO]->() RETURN count(r) AS c",
                     len(belongs_to)),
                    ("ADDRESSED_BY",
                     "MATCH ()-[r:ADDRESSED_BY]->() RETURN count(r) AS c",
                     len(addressed_by))
                ]

                success = True

                for name, query, expected in checks:
                    actual = session.run(query).single()["c"]
                    ok = actual == expected
                    success = success and ok

                    print(
                        f"{name:16} CSV: {expected:3}  "
                        f"Graph: {actual:3}  "
                        f"{'OK' if ok else 'MISMATCH'}"
                    )

                print(
                    "\nGraph loaded successfully."
                    if success else
                    "\nSome counts do not match. Check the CSV files."
                )

    except FileNotFoundError as e:
        print(f"CSV file not found: {e}")

    except (ValueError, AuthError, ServiceUnavailable) as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
