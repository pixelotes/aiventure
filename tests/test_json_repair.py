from utils import parse_llm_json


def test_clean_json():
    assert parse_llm_json('{"name": "Bree", "value": 3}') == {"name": "Bree", "value": 3}


def test_prose_and_markdown_wrapping():
    raw = "Sure! Here is the location:\n```json\n{\"name\": \"Bree\"}\n```\nHope that helps."
    assert parse_llm_json(raw) == {"name": "Bree"}


def test_single_quotes_python_literals_and_trailing_commas():
    raw = "{'name': 'Bree', 'open': True, 'npc': None, 'tags': ['inn', 'market',],}"
    assert parse_llm_json(raw) == {
        "name": "Bree", "open": True, "npc": None, "tags": ["inn", "market"],
    }


def test_unquoted_keys_and_bare_word_values():
    raw = "{name: Market Square, general_type: clearing, atmosphere: lively}"
    result = parse_llm_json(raw)
    assert result["general_type"] == "clearing"
    assert result["atmosphere"] == "lively"


def test_truncated_object_closes_with_complete_members():
    raw = '{"name": "Market", "buildings": [{"name": "Inn", "type": "tavern"}, {"name": "Smith'
    result = parse_llm_json(raw)
    assert result["name"] == "Market"
    assert result["buildings"][0] == {"name": "Inn", "type": "tavern"}


def test_truncated_dangling_key_is_dropped():
    raw = '{"name": "Bree", "description":'
    assert parse_llm_json(raw) == {"name": "Bree"}


def test_comments_and_missing_commas():
    raw = '{"name": "Bree" /* a town */ "value": 3 // gold\n}'
    assert parse_llm_json(raw) == {"name": "Bree", "value": 3}


def test_literal_newline_inside_string():
    raw = '{"description": "line one\nline two"}'
    assert parse_llm_json(raw) == {"description": "line one\nline two"}


def test_nested_truncation():
    raw = '{"levels": [{"name": "Depth 1", "notable_features": [{"name": "Altar"'
    result = parse_llm_json(raw)
    assert result["levels"][0]["notable_features"][0]["name"] == "Altar"


def test_no_json_returns_none():
    assert parse_llm_json("The AI is silent.") is None
    assert parse_llm_json("") is None
    assert parse_llm_json(None) is None
