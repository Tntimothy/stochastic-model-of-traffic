from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "Traffic_Signal_Control_Dataset.zip"
URL = "https://www.research-collection.ethz.ch/bitstream/handle/20.500.11850/556642/Traffic_Signal_Control_Dataset.zip?sequence=1&isAllowed=y"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    print("Downloading the official ETH Zurich traffic-signal dataset...")
    with urlopen(request, timeout=120) as response, ZIP_PATH.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
    with ZipFile(ZIP_PATH) as archive:
        bad_file = archive.testzip()
        if bad_file:
            raise RuntimeError(f"The downloaded archive failed its integrity check: {bad_file}")
        archive.extractall(RAW_DIR)
    expected = RAW_DIR / "intersection_data_set_jan_01_15.csv"
    if not expected.exists():
        raise FileNotFoundError(
            "The archive was extracted, but the expected January CSV was not found. "
            "Inspect data/raw/ and update the filename in main.py if the source changes."
        )
    print(f"Dataset extracted to: {RAW_DIR}")
    print(f"Main input file: {expected.name}")


if __name__ == "__main__":
    main()
