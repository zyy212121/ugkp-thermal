import argparse
from pathlib import Path
import re


ENTRY = re.compile(r'^(\s*\{(\d+),"([^"]+)","[^"]+",)(\d+)(,")', re.MULTILINE)


def refresh(root, write):
    catalogue = root/"common/DiagnosticsCatalogue.H"
    text = catalogue.read_text(encoding="utf-8")
    sources = {}
    changes = []
    review = []

    def replace(match):
        prefix, site, path, number, suffix = match.groups()
        if path not in sources:
            file = root/path
            sources[path] = file.read_text(encoding="utf-8").splitlines() if file.is_file() else []
        lines = sources[path]
        old = int(number)
        marker = re.compile(r"\b"+site+r"\b")
        if 0 < old <= len(lines) and marker.search(lines[old-1].partition("//")[0]):
            return match[0]
        locations = [n for n, line in enumerate(lines, 1) if marker.search(line.partition("//")[0])]
        if len(locations) != 1:
            review.append((site, path, old, locations))
            return match[0]
        changes.append((site, path, old, locations[0]))
        return prefix+str(locations[0])+suffix

    updated, total = ENTRY.subn(replace, text)
    for site, path, old, new in changes:
        print(f"{site}  {path}  {old} -> {new}")
    for site, path, old, locations in review:
        print(f"Review {site}  {path}  {old}  candidates {locations}")
    if write and changes:
        catalogue.write_text(updated, encoding="utf-8")
    print(f"{total} sites, {len(changes)} {'updated' if write else 'would change'}, {len(review)} for review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refresh unique numeric site locations in the host diagnostic catalogue.")
    parser.add_argument("--write", action="store_true", help="apply unambiguous line changes")
    refresh(Path(__file__).resolve().parents[1], parser.parse_args().write)
