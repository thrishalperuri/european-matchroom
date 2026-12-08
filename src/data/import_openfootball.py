"""Rebuild history.json from an openfootball/champions-league checkout."""
import argparse
from collections import Counter
from datetime import date, datetime
import json
import re
from pathlib import Path

from .fetcher import ROOT, SEED, read_json


def extract(folder, season):
    year = season["year"]
    path = folder / f"{year}-{str(year+1)[2:]}" / "cl.txt"
    counts = Counter()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("▪") and rows and not re.match(r"▪ (Group|Gruppe|League)", line):
            break
        day = re.fullmatch(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (\w{3}) (\d+)(?: (\d{4}))?", line)
        if day:
            month = datetime.strptime(day[1], "%b").month
            played = date(int(day[3] or year + (month < 7)), month, int(day[2]))
        game = re.match(r"^(?:\d\d:\d\d\s+)?(.+?)\s+\(\w+\)\s+v\s+(.+?)\s+\(\w+\)\s+(\d+)-(\d+)", line)
        if game:
            home, away, x, y = game.groups()
            counts.update([home, away])
            rows.append([counts[home], home, away, int(x), int(y), played.isoformat()])
    names = {}
    for row, known in zip((r for r in rows if r[0] <= 5), season["matches"], strict=True):
        if row[0] != known[0] or row[3:5] != known[3:5]:
            raise ValueError(f"Score or matchday mismatch in {year}: {row}")
        for raw, canonical in zip(row[1:3], known[1:3]):
            if names.setdefault(raw, canonical) != canonical:
                raise ValueError(f"Inconsistent historical club alias: {raw}")
    if len(rows) != (144 if year >= 2024 else 96) or len(set(names.values())) != len(names):
        raise ValueError(f"Incomplete historical schedule for {year}")
    return [[year, rd, day, names[h], names[a], x, y] for rd, h, a, x, y, day in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    source = parser.parse_args().checkout
    rows = [row for season in read_json(ROOT / "seasons.json") if season["year"] < 2026
            for row in extract(source, season)]
    (SEED / "history.json").write_text(
        "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n",
        encoding="utf-8")
