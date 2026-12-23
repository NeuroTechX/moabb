"""Check the dataset metadata and navigation in a Sphinx HTML build."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from bs4 import BeautifulSoup


def read_page(path):
    return BeautifulSoup(path.read_bytes(), "html.parser")


def structured_data(page):
    records = [
        json.loads(tag.string)
        for tag in page.select('script[type="application/ld+json"]')
    ]
    return {record["@type"]: record for record in records}


def check_pages(root):
    generated = root / "generated"
    alex_path = generated / "moabb.datasets.AlexMI.html"
    alex = read_page(alex_path)
    assert "moabb/datasets/alex_mi.py#L" in alex.select_one("a.ds-card-source")["href"]
    assert not alex.select('a[href*="/blob/develop/moabb/../"]')
    dataset = structured_data(alex)["Dataset"]
    summary = read_page(root / "dataset_summary.html")
    catalog = structured_data(summary)["DataCatalog"]
    assert (
        dataset["description"] == alex.select_one('meta[name="description"]')["content"]
    )
    assert "AlexMI" in dataset["description"]
    assert summary.select_one("#imagery")
    ids = json.loads((root / summary.select_one("a[download]")["href"]).read_text())
    rows = summary.select("#moabb-macro-table tbody tr")
    assert ids["AlexMI"] == "nm000138"
    assert len(rows) == len(ids)
    for row in rows:
        link = row.select_one("a.mt-dataset-link")
        assert (root / link["href"]).is_file(), link["href"]
        assert ids[link.get_text()] == (row.select("td")[1].get_text() or None)

    assert dataset["includedInDataCatalog"] == {
        key: catalog[key] for key in ("@type", "name", "url")
    }
    assert "isPartOf" not in dataset
    assert (
        dataset["license"]
        == alex.select_one("a.ds-chip-license")["href"]
        == "https://creativecommons.org/licenses/by-sa/4.0/"
    )

    unknown = read_page(generated / "moabb.datasets.EPFLP300.html")
    assert "license" not in structured_data(unknown)["Dataset"]
    utility = read_page(generated / "moabb.datasets.utils.dataset_search.html")
    assert "Dataset" not in structured_data(utility)

    home = read_page(root / "index.html")
    assert len(home.select("h1")) == 1
    assert home.select_one("h1.moabb-hero-title").get_text(strip=True) == "MOABB"
    assert str(len(ids)) in home.select_one(".moabb-hero-highlights").get_text()
    cards = home.select(".frontpage-gallery img")
    assert len(cards) == 6
    for image in cards:
        assert (root / image["src"]).is_file(), image["src"]
    assert home.select_one("#quickstart")
    assert not home.select('script[src*="datatables.net"]')
    sitemap = root / "sitemap.xml"
    if sitemap.exists():
        urls = [item.text for item in ET.parse(sitemap).iterfind(".//{*}loc")]
        assert catalog["url"] in urls
        excluded = {
            "README.html",
            "sg_execution_times.html",
            "genindex.html",
            "py-modindex.html",
            "search.html",
        }
        assert not excluded.intersection(Path(url).name for url in urls)

    install = root / "install" / "install.html"
    cite = read_page(install).select_one("a.moabb-announcement-cta")["href"]
    assert (install.parent / cite).resolve() == (root / "cite.html").resolve()
    previous = read_page(generated / "moabb.datasets.Lenaig2026.html")
    target = previous.select_one('meta[http-equiv="refresh"]')["content"]
    assert target == "0; url=moabb.datasets.Gueho2026.html"
    assert (generated / "moabb.datasets.Gueho2026.html").is_file()


if __name__ == "__main__":
    check_pages(Path(sys.argv[1]))
