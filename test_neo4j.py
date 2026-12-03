# python -m test_neo4j

from neo4j import GraphDatabase
from helpers.settings import get_settings

settings = get_settings()
print("URI:", settings.NEO4J_URI)
print("User:", settings.NEO4J_USER)
print("Password set:", settings.NEO4J_PASSWORD is not None)

with GraphDatabase.driver(
    settings.NEO4J_URI,
    auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
) as driver:
    driver.verify_connectivity()
    print("Connected to Neo4j")