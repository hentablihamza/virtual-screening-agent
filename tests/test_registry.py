"""Schema generation from signatures and docstrings."""

from __future__ import annotations

from vs_agent.registry import (
    build_schemas,
    parse_docstring,
    to_anthropic_format,
    to_openai_format,
    tool_schema,
)
from vs_agent.tools import ALL_TOOLS, cluster_diverse, load_smiles


def test_parse_docstring_splits_summary_and_args():
    def example(a: int, b: str = "x") -> None:
        """Do a thing.

        More detail here.

        Args:
            a: The first thing.
            b: The second thing,
                wrapped over two lines.

        Returns:
            Nothing at all.
        """

    description, args = parse_docstring(example.__doc__)
    assert description == "Do a thing. More detail here."
    assert args["a"] == "The first thing."
    assert args["b"] == "The second thing, wrapped over two lines."
    assert "Nothing at all." not in description


def test_tool_schema_types_and_required():
    schema = tool_schema(load_smiles)
    assert schema["name"] == "load_smiles"
    properties = schema["parameters"]["properties"]
    assert properties["path"]["type"] == "string"
    assert schema["parameters"]["required"] == ["path"]
    assert properties["smiles_column"]["default"] == "smiles"


def test_tool_schema_numeric_types():
    properties = tool_schema(cluster_diverse)["parameters"]["properties"]
    assert properties["n"]["type"] == "integer"
    assert properties["similarity_threshold"]["type"] == "number"


def test_every_tool_has_a_description_and_documented_arguments():
    for schema in build_schemas(ALL_TOOLS):
        assert len(schema["description"]) > 40, schema["name"]
        for name, prop in schema["parameters"]["properties"].items():
            assert prop.get("description"), f"{schema['name']}.{name} is undocumented"


def test_provider_formats():
    schemas = build_schemas(ALL_TOOLS)
    openai = to_openai_format(schemas)
    assert openai[0]["type"] == "function"
    assert openai[0]["function"]["name"] == "load_smiles"
    anthropic = to_anthropic_format(schemas)
    assert "input_schema" in anthropic[0]
    assert anthropic[0]["input_schema"]["type"] == "object"


def test_demo_scorer_is_labelled_in_the_schema():
    schema = next(s for s in build_schemas(ALL_TOOLS) if s["name"] == "score_compounds")
    assert "DEMO" in schema["description"]
    assert "not an affinity predictor" in schema["description"]
