import csv
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from main import discover_raw_files, load_raw_phase_pairs


class RawDatasetLoaderTests(unittest.TestCase):
    def create_file(self, path: Path, start_date: str) -> None:
        start = datetime.fromisoformat(start_date).replace(hour=7)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Time", "sg1", "det1"])
            timestamp = start
            state = 0
            remaining = 20
            for _ in range(30 * 35):
                writer.writerow([timestamp.isoformat(sep=" "), state, 0])
                timestamp += timedelta(seconds=1)
                remaining -= 1
                if remaining == 0:
                    state = 1 - state
                    remaining = 15 if state == 1 else 20

    def test_discovers_all_four_files_including_jan_16_31(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw_dir = Path(folder)
            names = [
                "intersection_data_set_jan_01_15.csv",
                "intersection_data_set_jan_16_31.csv",
                "intersection_data_set_feb_01_15.csv",
                "intersection_data_set_feb_16_28.csv",
            ]
            for name in names:
                (raw_dir / name).touch()
            self.assertEqual(len(discover_raw_files(raw_dir)), 4)

    def test_extracts_and_combines_all_four_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw_dir = Path(folder)
            files = [
                ("intersection_data_set_jan_01_15.csv", "2019-01-05"),
                ("intersection_data_set_jan_16_31.csv", "2019-01-20"),
                ("intersection_data_set_feb_01_15.csv", "2019-02-05"),
                ("intersection_data_set_feb_16_28.csv", "2019-02-20"),
            ]
            for name, date in files:
                self.create_file(raw_dir / name, date)
            paths = discover_raw_files(raw_dir)
            pairs, coverage = load_raw_phase_pairs(paths)
            self.assertEqual(len(coverage), 4)
            self.assertGreater(len(pairs), 100)
            self.assertTrue((pairs > 0).all())
            self.assertEqual(
                sum(int(row["complete_red_green_pairs"]) for row in coverage),
                len(pairs),
            )

    def test_rejects_incomplete_four_file_set(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw_dir = Path(folder)
            (raw_dir / "intersection_data_set_jan_01_15.csv").touch()
            with self.assertRaises(ValueError):
                discover_raw_files(raw_dir)

    def test_validates_dates_against_each_file_period(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "intersection_data_set_jan_01_15.csv"
            self.create_file(path, "2019-02-05")
            from main import load_raw_phase_file

            with self.assertRaisesRegex(ValueError, "does not belong"):
                load_raw_phase_file(path)


if __name__ == "__main__":
    unittest.main()
