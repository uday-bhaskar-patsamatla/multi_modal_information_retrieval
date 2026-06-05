#!/usr/bin/env python3
"""
MMIR Data Download & Extraction Script
--------------------------------------
This script automatically downloads and extracts the necessary datasets 
(PubMed Central open access papers and NIH Chest X-rays) into the 
correct directory structure (`pmc_data/` and `nih_data/`).

Usage:
    python download_data.py
"""

import os
import re
import tarfile
import urllib.request
from pathlib import Path
from urllib.error import URLError

# Configuration
PMC_URL_BASE = "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/oa_bulk/oa_comm/xml/"

PMC_DIR = Path("pmc_data")
NIH_DIR = Path("nih_data")
TMP_DIR = Path("tmp_downloads")


def download_file(url: str, dest: Path) -> None:
    """Download a file with a simple progress indicator."""
    if dest.exists():
        print(f"✅ {dest.name} already exists, skipping download.")
        return

    print(f"⬇️ Downloading {url} ...")
    try:
        # Define a reporthook to print progress
        def reporthook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, downloaded * 100 / total_size)
                print(f"\r   Progress: {percent:.1f}% ({downloaded / (1024*1024):.1f} MB)", end="")
            else:
                print(f"\r   Progress: {downloaded / (1024*1024):.1f} MB downloaded", end="")

        urllib.request.urlretrieve(url, dest, reporthook)
        print("\n✅ Download complete.")
    except URLError as e:
        print(f"\n❌ Error downloading {url}: {e}")
        if dest.exists():
            dest.unlink()
        raise


def extract_tar_gz(archive_path: Path, extract_to: Path) -> None:
    """Extract a tar.gz archive to the target directory."""
    print(f"📦 Extracting {archive_path.name} to {extract_to}/ ...")
    try:
        with tarfile.open(archive_path, "r:gz") as tar:
            # Safe extraction to prevent directory traversal
            def is_within_directory(directory, target):
                abs_directory = os.path.abspath(directory)
                abs_target = os.path.abspath(target)
                prefix = os.path.commonprefix([abs_directory, abs_target])
                return prefix == abs_directory

            def safe_extract(tar, path=".", members=None, *, numeric_owner=False):
                for member in tar.getmembers():
                    member_path = os.path.join(path, member.name)
                    if not is_within_directory(path, member_path):
                        raise Exception("Attempted Path Traversal in Tar File")
                tar.extractall(path, members, numeric_owner=numeric_owner)

            safe_extract(tar, extract_to)
        print("✅ Extraction complete.")
    except Exception as e:
        print(f"❌ Error extracting {archive_path.name}: {e}")


def get_pmc_links(base_url: str, limit: int = 2) -> list[str]:
    """Scrape the NCBI FTP site for the first N PMC tar.gz files."""
    print("🔍 Fetching PMC directory listing...")
    req = urllib.request.Request(base_url)
    with urllib.request.urlopen(req) as response:
        html = response.read().decode("utf-8")
    
    # Extract hrefs ending in .tar.gz
    pattern = re.compile(r'href="(oa_comm_xml\.PMC\d+\.baseline\.\d{4}-\d{2}-\d{2}\.tar\.gz)"')
    files = pattern.findall(html)
    
    # Filter unique files and limit
    unique_files = list(dict.fromkeys(files))
    return [base_url + f for f in unique_files[:limit]]


def main() -> None:
    print("🚀 Starting MMIR Data Download & Extraction\n")

    # Ensure directories exist
    PMC_DIR.mkdir(parents=True, exist_ok=True)
    NIH_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download and Extract PMC Data
    print(f"--- 📚 Section 1: PubMed Central Data ---")
    pmc_links = get_pmc_links(PMC_URL_BASE, limit=2)
    for link in pmc_links:
        filename = link.split("/")[-1]
        archive_path = TMP_DIR / filename
        
        download_file(link, archive_path)
        extract_tar_gz(archive_path, PMC_DIR)
        
        # Clean up archive to save space
        if archive_path.exists():
            archive_path.unlink()
    
    print("\n--- 🖼️ Section 2: NIH Chest X-ray Data ---")
    print("⏳ Downloading NIH dataset via KaggleHub (this is ~40GB and may take a while)...")
    try:
        import kagglehub
        import shutil
    except ImportError:
        print("❌ 'kagglehub' is not installed. Please install it to download NIH data:")
        print("   pip install kagglehub pandas")
        return

    # Download entire dataset to local cache
    dataset_path = kagglehub.dataset_download("nih-chest-xrays/data")
    print(f"✅ Kaggle dataset downloaded to: {dataset_path}")
    
    print(f"📁 Copying dataset files to ./{NIH_DIR.name}/ ...")
    # Copy files from kaggle cache to our nih_data folder
    shutil.copytree(dataset_path, NIH_DIR, dirs_exist_ok=True)            
    # Cleanup tmp dir
    try:
        TMP_DIR.rmdir()
    except OSError:
        pass # Directory not empty if something failed
        
    print("\n🎉 All data successfully downloaded and extracted!")
    print(f"PubMed Data is available in: ./{PMC_DIR.name}/")
    print(f"NIH X-Ray Data is available in: ./{NIH_DIR.name}/")
    print("\nYou can now run `python -m mmir.build` to build the cache indexes.")

if __name__ == "__main__":
    main()
