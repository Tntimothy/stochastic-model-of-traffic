from pathlib import Path
from shutil import copyfileobj
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "Traffic_Signal_Control_Dataset.zip"
PART_PATH = ZIP_PATH.with_suffix(".zip.part")
URL = "https://www.research-collection.ethz.ch/bitstream/handle/20.500.11850/556642/Traffic_Signal_Control_Dataset.zip?sequence=1&isAllowed=y"
EXPECTED_FILE_GROUPS = {
    "January 1-15": ("intersection_data_set_jan_01_15.csv",),
    "January 16-end": (
        "intersection_data_set_jan_16_30.csv",
        "intersection_data_set_jan_16_31.csv",
    ),
    "February 1-15": ("intersection_data_set_feb_01_15.csv",),
    "February 16-28": ("intersection_data_set_feb_16_28.csv",),
}
MANUAL_URL = "https://doi.org/10.3929/ethz-b-000556642"


def is_zip_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with path.open("rb") as file:
        return file.read(4) in {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}


def download_archive() -> None:
    request = Request(
        URL,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Python traffic simulation",
            "Accept": "application/zip, application/octet-stream;q=0.9, */*;q=0.8",
            "Referer": MANUAL_URL,
        },
    )
    print("Downloading the official ETH Zurich traffic-signal dataset...")
    try:
        with urlopen(request, timeout=180) as response:
            content_type = response.headers.get("Content-Type", "unknown")
            final_url = response.geturl()
            with PART_PATH.open("wb") as output:
                copyfileobj(response, output)
    except HTTPError as error:
        detail = error.read(400).decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ETH Zurich returned HTTP {error.code}. The server did not provide the ZIP file.\n"
            f"Response: {detail[:250]}"
        ) from error
    except URLError as error:
        raise RuntimeError(
            f"Could not reach the ETH Zurich download host: {error.reason}\n"
            "Check your internet connection or download the archive manually."
        ) from error

    if not is_zip_file(PART_PATH):
        with PART_PATH.open("rb") as file:
            preview = file.read(400).decode("utf-8", errors="replace").strip()
        PART_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            "The ETH server responded, but the response was not a ZIP archive.\n"
            f"Final URL: {final_url}\n"
            f"Content-Type: {content_type}\n"
            f"Downloaded size: {ZIP_PATH.stat().st_size if ZIP_PATH.exists() else 0} bytes\n"
            f"Response preview: {preview[:250]!r}\n\n"
            "This usually means the repository returned an HTML page, access-denied page, "
            "or redirect instead of the file. The previous invalid download was not kept."
        )

    PART_PATH.replace(ZIP_PATH)


def extract_dataset() -> None:
    try:
        with ZipFile(ZIP_PATH) as archive:
            bad_file = archive.testzip()
            if bad_file:
                raise RuntimeError(f"The ZIP integrity check failed at: {bad_file}")

            available = {Path(name).name.lower(): name for name in archive.namelist()}
            selected = {}
            for period, candidates in EXPECTED_FILE_GROUPS.items():
                archive_name = next(
                    (available[name.lower()] for name in candidates if name.lower() in available),
                    None,
                )
                if archive_name is not None:
                    selected[period] = archive_name
            missing = set(EXPECTED_FILE_GROUPS) - selected.keys()
            if missing:
                raise FileNotFoundError(
                    "The archive is valid, but expected dataset periods are missing: "
                    + ", ".join(sorted(missing))
                )

            for period, archive_name in selected.items():
                filename = Path(archive_name).name
                destination = RAW_DIR / filename
                for candidate in EXPECTED_FILE_GROUPS[period]:
                    alternate = RAW_DIR / candidate
                    if alternate.name.lower() != filename.lower():
                        alternate.unlink(missing_ok=True)
                with archive.open(archive_name) as source, destination.open("wb") as target:
                    copyfileobj(source, target)
    except BadZipFile as error:
        raise RuntimeError(
            f"{ZIP_PATH.name} is not a valid ZIP archive. Delete it and download the official file again."
        ) from error

    print(f"Dataset extracted to: {RAW_DIR}")
    for period, candidates in EXPECTED_FILE_GROUPS.items():
        matches = [RAW_DIR / name for name in candidates if (RAW_DIR / name).exists()]
        if matches:
            print(f"  {period}: {matches[0].name}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if ZIP_PATH.exists() and not is_zip_file(ZIP_PATH):
        print("A previous invalid download was found. Removing it before retrying.")
        ZIP_PATH.unlink()

    if not ZIP_PATH.exists():
        download_archive()

    extract_dataset()
    print("Dataset download and extraction completed.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, FileNotFoundError) as error:
        print(f"\nDATASET DOWNLOAD FAILED\n{error}")
        print("\nManual option:")
        print(f"1. Open {MANUAL_URL}")
        print("2. Download the official Traffic_Signal_Control_Dataset.zip file.")
        print(f"3. Save it as: {ZIP_PATH}")
        print("4. Run 'python download_data.py' again.")
        raise SystemExit(1)
