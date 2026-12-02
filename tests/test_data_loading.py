import csv
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from unittest import mock

import main
from main import discover_raw_files, load_raw_phase_pairs


class DatasetLoadingTests(unittest.TestCase):
    def create_csv(self, path: Path, day: str) -> None:
        timestamp = datetime.fromisoformat(day).replace(hour=7)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Time", "sg1"])
            state, remaining = 0, 20
            for _ in range(35 * 60 * 4):
                writer.writerow([timestamp.isoformat(sep=" "), state])
                timestamp += timedelta(seconds=1)
                remaining -= 1
                if remaining == 0:
                    state = 1 - state
                    remaining = 15 if state == 1 else 20

    def test_loads_all_four_periods(self):
        files = [
            ("intersection_data_set_jan_01_15.csv", "2019-01-05"),
            ("intersection_data_set_jan_16_31.csv", "2019-01-20"),
            ("intersection_data_set_feb_01_15.csv", "2019-02-05"),
            ("intersection_data_set_feb_16_28.csv", "2019-02-20"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            for name, day in files:
                self.create_csv(raw / name, day)
            pairs, coverage = load_raw_phase_pairs(raw)
            self.assertEqual(len(coverage), 4)
            self.assertGreater(len(pairs), 20)

    def test_accepts_january_16_to_30_filename(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            names = [
                "intersection_data_set_jan_01_15.csv",
                "intersection_data_set_jan_16_30.csv",
                "intersection_data_set_feb_01_15.csv",
                "intersection_data_set_feb_16_28.csv",
            ]
            for name in names:
                (raw / name).touch()
            self.assertEqual(len(discover_raw_files(raw)), 4)

    def test_falls_back_to_committed_pairs_without_raw_files(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main, "RAW", Path(folder)):
            pairs, coverage, source = main.load_phase_data()
        self.assertEqual(pairs.shape, (12_636, 2))
        self.assertEqual(sum(row["complete_red_green_pairs"] for row in coverage), len(pairs))
        self.assertIn("sg1_phase_pairs.csv", source)

    def test_rejects_missing_period(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            (raw / "intersection_data_set_jan_01_15.csv").touch()
            with self.assertRaises(FileNotFoundError):
                discover_raw_files(raw)


if __name__ == "__main__":
    unittest.main()
