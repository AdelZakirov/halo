"""The gate check's texts: pieces of the matching files spread evenly over their sorted order, and a request for more
pieces than the files hold refused."""

import pytest

from memory.gate_check import sample_texts


def test_texts_are_pieces_spread_evenly_over_the_sorted_files(tmp_path):
    (tmp_path / "a.md").write_text("aaaabbbbcc")
    (tmp_path / "b.md").write_text("")
    (tmp_path / "c.md").write_text("ddddeeee")
    assert sample_texts("*.md", 5, 4, tmp_path) == ["aaaa", "bbbb", "cc", "dddd", "eeee"]
    assert sample_texts("*.md", 2, 4, tmp_path) == ["aaaa", "cc"]


def test_more_pieces_than_the_files_hold_are_refused(tmp_path):
    (tmp_path / "one.md").write_text("text")
    with pytest.raises(ValueError, match="cuts into 1 pieces"):
        sample_texts("*.md", 2, 10, tmp_path)
