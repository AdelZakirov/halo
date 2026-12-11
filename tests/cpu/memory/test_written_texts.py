"""Written documents: a reply is kept, stripped, only within half to twice the words asked for."""

from memory.written_texts import kept


def test_a_document_is_kept_within_half_to_twice_its_target():
    assert kept("  one two three four  ", 4) == "one two three four"
    assert kept("one two", 4) == "one two"
    assert kept("one", 4) is None
    assert kept(" ".join(["word"] * 9), 4) is None
    assert kept(None, 4) is None
