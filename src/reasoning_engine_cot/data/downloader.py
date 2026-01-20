"""Dataset download helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

SUPPORTED_DATASETS = {
    "isaiahbjork/chain-of-thought",
    "AlekseyKorshuk/chain-of-thoughts-chatml",
}


@dataclass
class DatasetDownloader:
    """Download Chain-of-Thought datasets from Hugging Face with caching."""

    cache_dir: str | None = None

    def download(self, dataset_name: str) -> DatasetDict:
        """Download a supported dataset and return a DatasetDict with splits.

        Args:
            dataset_name: Hugging Face dataset identifier or a local JSONL prefixed with ``local:``.

        Raises:
            ValueError: If the dataset is not supported.
        """
        if dataset_name.startswith("local:"):
            local_path = Path(dataset_name.split("local:", 1)[1]).expanduser()
            if not local_path.exists():
                raise FileNotFoundError(f"Local dataset path does not exist: {local_path}")

            dataset = load_dataset("json", data_files=str(local_path), cache_dir=self.cache_dir)
            if isinstance(dataset, Dataset):
                return DatasetDict({"train": dataset})
            return dataset

        if dataset_name not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset '{dataset_name}'. Supported: {sorted(SUPPORTED_DATASETS)} "
                "or provide a local JSONL via 'local:/path/to/file.jsonl'."
            )

        return load_dataset(path=dataset_name, cache_dir=self.cache_dir)
