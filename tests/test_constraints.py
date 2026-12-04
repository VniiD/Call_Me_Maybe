"""Constraint automata tests."""

from src.constraints import number_status, string_status


def test_number_grammar() -> None:
    """JSON number prefixes are enforced."""
    assert number_status("12.5") == (True, True)
    assert number_status("1e")[0] is True
    assert number_status("01")[0] is False


def test_string_grammar() -> None:
    """JSON strings accept escapes and reject controls."""
    assert string_status("hello") == (True, False)
    assert string_status('hello"') == (True, True)
    assert string_status("bad\n") == (False, False)
