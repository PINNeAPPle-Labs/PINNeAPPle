"""Train/val/test split strategies — re-exported from pinneapple_data.splits."""
from pinneapple_data.splits import SplitSpec, _counts, split_indices  # noqa: F401

__all__ = ["SplitSpec", "split_indices", "_counts"]
