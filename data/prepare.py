"""Import paired Pascal VOC images into audited Ultralytics detection views."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree.ElementTree import ParseError
import shutil
from contextlib import contextmanager
from uuid import uuid4

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import parse
import yaml

from data.audit import Groups, find_overlaps, fingerprint
from data.schema import CLASSES, mapping_for, source_membership, valid_source


def voc_labels(xml, size, mapping):
    root = parse(xml).getroot()
    width, height = size
    declared = tuple(int(root.findtext(f"size/{axis}", "0")) for axis in ("width", "height"))
    if declared != size:
        raise ValueError(f"{xml}: XML size {declared} disagrees with image size {size}")
    rows, ignored = [], Counter()
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().upper()
        if name not in mapping:
            ignored[name] += 1
            continue
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{key}")) for key in
                          ("xmin", "ymin", "xmax", "ymax"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"{xml}: invalid {name} box {(x1, y1, x2, y2)}")
        rows.append((mapping[name], (x1+x2)/(2*width), (y1+y2)/(2*height),
                     (x2-x1)/width, (y2-y1)/height))
    return sorted(set(rows)), dict(ignored)


def inventory(sources, captures, limit):
    records, unmatched, errors = [], Counter(), []
    for source, folder in sources.items():
        annotations = {}
        for xml in sorted(folder.rglob("*.xml")):
            key = xml.stem.casefold()
            if key in annotations:
                raise ValueError(f"Ambiguous annotation basename in {source}: {xml.stem}")
            annotations[key] = xml
        seen = set()
        count = 0
        for image in sorted(folder.rglob("*")):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            xml = annotations.get(image.stem.casefold())
            if xml is None:
                unmatched[source] += 1
                continue
            if image.stem.casefold() in seen:
                raise ValueError(f"Ambiguous image basename in {source}: {image.stem}")
            seen.add(image.stem.casefold())
            rel = image.relative_to(folder).as_posix()
            try:
                size, digest, bits = fingerprint(image)
                labels, ignored = voc_labels(xml, size, mapping_for(source))
            except (ValueError, TypeError, OSError, ParseError, DefusedXmlException) as exc:
                errors.append({"source": source, "image": rel, "error": str(exc)})
                continue
            records.append(dict(source=source, image=rel, xml=xml.relative_to(folder).as_posix(),
                                sha256_rgb=digest, dhash=bits, size=size, labels=labels,
                                ignored=ignored, capture=captures.get((source, rel), "")))
            count += 1
            if limit and count == limit:
                break
        if not count:
            raise ValueError(f"No valid image/annotation pairs for {source}: {folder}")
    return records, unmatched, errors


def allocate(records, groups, seed, fractions=(.7, .15, .15)):
    splits = {}
    for index, record in enumerate(records):
        root = groups.root(index)
        if root not in splits:
            item = records[root]
            key = f"{seed}:{item['source']}:{item['image']}".encode()
            fraction = int(hashlib.sha256(key).hexdigest()[:12], 16) / 16**12
            splits[root] = "train" if fraction < fractions[0] else "val" if fraction < sum(fractions[:2]) else "test"
        record["group"] = root
        record["split"] = splits[root]


def materialize(output, records, sources, name, selected, balance):
    lists = defaultdict(list)
    seen = set()
    for index in selected:
        record = records[index]
        split = record["split"]
        digest = record["sha256_rgb"]
        if digest in seen or record["excluded"]:
            continue
        seen.add(digest)
        source = sources[record["source"]]
        original = source / record["image"]
        filename = f"{index:07d}{original.suffix.lower()}"
        image = output / "images" / split / filename
        if not image.exists():
            shutil.copyfile(original, image)
            label = output / "labels" / split / Path(filename).with_suffix(".txt")
            label.write_text("".join(
                f"{cls} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n"
                for cls, x, y, w, h in record["labels"]), encoding="utf-8")
        lists[split].append((filename, record["labels"]))
    if not all(lists.values()) or set(lists) != {"train", "val", "test"}:
        raise ValueError(f"{name}: need nonempty train, val and test. Check group sizes and seed.")
    config = {"names": dict(enumerate(CLASSES))}
    for split, samples in lists.items():
        list_file = f"{name}-{split}.txt"
        config[split] = list_file
        counts = Counter(cls for _, rows in samples for cls, *_ in rows)
        if not counts:
            raise ValueError(f"{name}: {split} has no boxes in the common taxonomy")
        largest = max(counts.values())
        lines = []
        for filename, rows in samples:
            copies = 1
            if balance and split == "train":
                copies = max((min(balance, round((largest / counts[row[0]])**.5))
                              for row in rows), default=1)
            lines.append(f"./images/{split}/{filename}\n")
            for copy in range(1, copies):
                file = Path(filename)
                duplicate = f"{file.stem}-repeat{copy}{file.suffix}"
                for folder, suffix in (("images", file.suffix), ("labels", ".txt")):
                    stem = output / folder / split
                    alias = stem / Path(duplicate).with_suffix(suffix)
                    if not alias.exists():
                        original = stem / file.with_suffix(suffix)
                        try:
                            alias.hardlink_to(original)
                        except OSError:
                            shutil.copyfile(original, alias)
                lines.append(f"./images/{split}/{duplicate}\n")
        (output / list_file).write_text("".join(lines), encoding="utf-8")
    (output / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


@contextmanager
def staged(parent):
    stage = parent / (".prepared-" + uuid4().hex)
    stage.mkdir()
    try:
        yield stage
    finally:
        if stage.exists() and stage.resolve().parent == parent:
            shutil.rmtree(stage)


def prepare(sources, output, *, captures=None, seed=26, radius=4, limit=None,
            allow_provisional=False, balance=1, skip_invalid=False, fractions=(.7, .15, .15)):
    output = output.resolve()
    sources = {key: value.resolve(strict=True) for key, value in sorted(sources.items())}
    if output.exists():
        raise FileExistsError(output)
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in sources.values()):
        raise ValueError("Source and destination directory trees must be disjoint")
    if len(fractions) != 3 or any(part <= 0 for part in fractions) or abs(sum(fractions) - 1) > 1e-8:
        raise ValueError("Split fractions must be positive and sum to one.")
    records, unmatched, errors = inventory(sources, captures or {}, limit)
    if errors and not skip_invalid:
        raise ValueError(f"{len(errors)} invalid annotations. First issue: {errors[0]}")
    if not allow_provisional and (limit or any(not item["capture"] for item in records)):
        raise ValueError("Supply verified capture groups for every image or opt into provisional splits")
    groups = Groups(len(records))
    edges = find_overlaps(records, radius, groups)
    allocate(records, groups, seed, fractions)
    by_digest = defaultdict(list)
    for record in records:
        by_digest[record["sha256_rgb"]].append(record)
    for duplicates in by_digest.values():
        conflict = len({tuple(item["labels"]) for item in duplicates}) > 1
        for item in duplicates:
            item["excluded"] = "conflicting_exact_labels" if conflict else ""
    output.parent.mkdir(parents=True, exist_ok=True)
    with staged(output.parent) as stage:
        for split in ("train", "val", "test"):
            for kind in ("images", "labels"):
                (stage / kind / split).mkdir(parents=True)
        views = set(sources)
        for release in ("rdd2022", "rdd2020"):
            if any(name.startswith(release + "-") for name in sources):
                views.add(release)
        for name in sorted(views):
            ids = [i for i, record in enumerate(records) if source_membership(record["source"], name)]
            materialize(stage, records, sources, name, ids, 1)
            if balance > 1:
                materialize(stage, records, sources, f"{name}-balanced", ids, balance)
        if len(sources) > 1:
            ids = range(len(records))
            materialize(stage, records, sources, "pooled", ids, 1)
            if balance > 1:
                materialize(stage, records, sources, "pooled-balanced", ids, balance)
        with (stage / "audit.json").open("w", encoding="utf-8") as file:
            json.dump(dict(seed=seed, radius=radius, limit_per_source=limit,
                           provisional=allow_provisional, unmatched_images=dict(unmatched),
                           errors=errors, overlap_edges=edges, records=records,
                           **({} if tuple(fractions) == (.7, .15, .15) else {"split_fractions": fractions})), file, indent=2)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-fractions", type=float, nargs=3, default=(.7, .15, .15))
    parser.add_argument("--source", action="append", required=True, metavar="DATASET=FOLDER")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-csv", type=Path)
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--radius", type=int, choices=range(7), default=4)
    parser.add_argument("--limit", type=int, choices=range(1, 100000), metavar="N")
    parser.add_argument("--balance", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--skip-invalid", action="store_true")
    args = parser.parse_args()
    sources = {}
    for item in args.source:
        name, sep, folder = item.partition("=")
        if not sep or not valid_source(name) or name in sources:
            parser.error(f"Invalid or repeated source: {item}")
        sources[name] = Path(folder)
    captures = {}
    if args.capture_csv:
        with args.capture_csv.open(newline="", encoding="utf-8-sig") as file:
            captures = {(row["source"], row["image"]): row["group"] for row in csv.DictReader(file)}
    prepare(sources, args.output, captures=captures, seed=args.seed, radius=args.radius,
            limit=args.limit, allow_provisional=args.allow_provisional,
            balance=args.balance, skip_invalid=args.skip_invalid, fractions=args.split_fractions)


if __name__ == "__main__":
    main()
