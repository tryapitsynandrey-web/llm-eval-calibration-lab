"""Pinned public dataset files."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RemoteFile:
    repo: str
    revision: str
    path: str
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.path}"

    @property
    def filename(self) -> str:
        return self.path.rsplit("/", 1)[-1]


DATASETS: dict[str, RemoteFile] = {
    "mtbench_gpt4": RemoteFile(
        repo="lmsys/mt_bench_human_judgments",
        revision="f7d2896d2cc5d80f8b55c2bbc722613555233c25",
        path="data/gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet",
        sha256="57068327ffb5f8fddb15fedbbfe40b26fe862da2326331e5cf64a42320a00e71",
    ),
    "mtbench_human": RemoteFile(
        repo="lmsys/mt_bench_human_judgments",
        revision="f7d2896d2cc5d80f8b55c2bbc722613555233c25",
        path="data/human-00000-of-00001-25f4910818759289.parquet",
        sha256="4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769",
    ),
    "helpsteer2_disagreements": RemoteFile(
        repo="nvidia/HelpSteer2",
        revision="990b2711a36180dd19d9c94b8627844866f8982a",
        path="disagreements/disagreements.jsonl.gz",
        sha256="53435e0e2926620bf08ce91f278d7368ee6903f416a47764fe8839f3b71b3ab4",
    ),
}
