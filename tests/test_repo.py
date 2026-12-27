"""Nothing personal and no raw data in what goes public."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = {".py", ".js", ".json", ".md", ".toml", ".yml", ".html", ".css"}


def files():
    skip = {".git", ".pytest_cache", "__pycache__", "data"}
    return [p for p in ROOT.rglob("*") if p.is_file()
            and not skip & set(p.relative_to(ROOT).parts)]


def test_no_personal_paths():
    # Assembled from pieces so that this file does not match itself.
    bad = re.compile("|".join(["[A-Z]:[/\\\\]+Us" + "ers", "/ho" + "me/[a-z]", "Meu Dr" + "ive"]))
    found = [p.name for p in files() if p.suffix in KEEP
             and bad.search(p.read_text(encoding="utf-8"))]
    assert found == []


def test_no_raw_data():
    assert [p.name for p in files() if p.suffix in {".parquet", ".csv", ".npz"}] == []


def test_products_on_the_page_are_anonymous():
    text = (ROOT / "app" / "data.json").read_text(encoding="utf-8")
    assert not re.search(r"store|city|product_id|management", text)
