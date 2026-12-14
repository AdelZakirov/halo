"""Whether a tokenized corpus's rows all hold one token count, read off its Arrow list offsets."""

import pyarrow.compute as pc
from datasets import Dataset

from halo.runtime.consensus import rank_min


def _rows_share_one_length(dataset) -> bool:
    if not isinstance(dataset, Dataset) or "input_ids" not in dataset.column_names or len(dataset) == 0:
        return False
    bounds = pc.min_max(pc.list_value_length(dataset.data.column("input_ids")))
    shortest, longest = bounds["min"].as_py(), bounds["max"].as_py()
    return shortest is not None and shortest == longest


def rows_share_one_length_across_ranks(dataset) -> bool:
    """COLLECTIVE: whether every rank's ``dataset`` is a map-style corpus whose ``input_ids`` rows all hold one length;
    False for a streamed corpus, one not yet tokenized, rows all null, or any row of another length. The Arrow table
    under an index mapping counts every row it holds, selected or not."""
    return bool(rank_min([int(_rows_share_one_length(dataset))])[0])
