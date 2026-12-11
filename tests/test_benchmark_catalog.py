from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from environment.benchmark_catalog import BenchmarkCatalog


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/benchmarks.yaml"


class BenchmarkCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = BenchmarkCatalog(MANIFEST)
        with MANIFEST.open("r", encoding="utf-8") as stream:
            cls.manifest = yaml.safe_load(stream)

    def _load_mutated(self, mutation) -> BenchmarkCatalog:
        values = copy.deepcopy(self.manifest)
        mutation(values)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "benchmarks.yaml"
            with path.open("w", encoding="utf-8") as stream:
                yaml.safe_dump(values, stream)
            return BenchmarkCatalog(path)

    def test_corpus_has_exact_split_counts_and_unique_sources(self) -> None:
        expected = {"train": 10, "validation": 4, "test": 6, "external": 2}
        self.assertEqual(22, len(self.catalog.programs))
        self.assertEqual(
            expected,
            {
                split: len(self.catalog.for_split(split))
                for split in expected
            },
        )
        local = [
            program
            for program in self.catalog.programs
            if program.split != "external"
        ]
        self.assertEqual(20, len(local))
        source_paths = [
            source
            for program in self.catalog.programs
            for source in program.sources
        ]
        self.assertEqual(len(source_paths), len(set(source_paths)))
        self.assertEqual(
            20,
            len(
                {
                    program.source
                    for program in local
                    if program.source.parent == ROOT / "benchmarks/programs"
                }
            ),
        )
        retained_ids = {
            "matrix-multiply",
            "jacobi-stencil",
            "vector-reduction",
            "insertion-sort",
            "fibonacci-dp",
            "prime-count",
        }
        self.assertEqual(retained_ids, {program.program_id for program in local} & retained_ids)
        self.assertEqual(14, len({program.program_id for program in local} - retained_ids))
        self.assertTrue(all(program.source.is_file() for program in local))

    def test_every_program_has_nonempty_workload_metadata(self) -> None:
        for program in self.catalog.programs:
            with self.subTest(program=program.program_id):
                self.assertTrue(program.workload_description.strip())
                self.assertTrue(program.input_scale.strip())
                self.assertTrue(program.arithmetic_domain.strip())

    def test_duplicate_sources_are_rejected(self) -> None:
        def duplicate(values) -> None:
            first = values["programs"][0]["source"]
            values["programs"][1]["source"] = first

        with self.assertRaisesRegex(ValueError, "shared by"):
            self._load_mutated(duplicate)

    def test_expected_split_mismatch_is_rejected(self) -> None:
        def mutate(values) -> None:
            values["programs"][-1]["split"] = "test"

        with self.assertRaisesRegex(ValueError, "split"):
            self._load_mutated(mutate)

    def test_missing_metadata_is_rejected(self) -> None:
        def mutate(values) -> None:
            del values["programs"][0]["workload_description"]

        with self.assertRaisesRegex(ValueError, "workload_description"):
            self._load_mutated(mutate)


if __name__ == "__main__":
    unittest.main()
