from agent.tools import (
    CONTROL_ACTION_NAMES,
    EXECUTABLE_TOOL_NAMES,
    get_tool_registry,
    get_llm_tool_schemas,
)


def test_registry():
    registry = get_tool_registry()

    assert set(registry.keys()) == EXECUTABLE_TOOL_NAMES
    assert len(registry) == 5

    print("Registered tools:")
    for name, spec in registry.items():
        print(f"- {name}: {spec.description[:80]}")


def test_llm_schemas():
    schemas = get_llm_tool_schemas()

    names = {schema["name"] for schema in schemas}

    assert len(schemas) == 7
    assert CONTROL_ACTION_NAMES.issubset(names)
    assert EXECUTABLE_TOOL_NAMES.issubset(names)

    print("\nLLM schemas:")
    for schema in schemas:
        print(f"- {schema['name']}")


if __name__ == "__main__":
    test_registry()
    test_llm_schemas()

    print("\nAll registry tests passed.")
