"""Turn rendered figures into a verified archive and a GitHub README gallery."""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, PngImagePlugin

from gallery.style import plt

CREDITS = {
    "rdd2022": "[RDD2022 Czech, Arya et al.](https://doi.org/10.6084/m9.figshare.21431547.v1) · resized and annotated · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)",
    "uav-pdd2023": "[UAV-PDD2023 v4, HaoHui Yan and JunFei Zhang](https://zenodo.org/records/8429208) · resized and annotated · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
}


@dataclass(frozen=True, slots=True)
class Figure:
    file: str
    group: str
    title: str
    caption: str
    evidence: tuple[str, ...]
    sha256: str
    imagery: str | None
    model_result: bool


class Archive:
    def __init__(self, root):
        self.root = Path(root)
        self.items = []
        self.digests = set()

    def save(self, fig, slug, group, title, caption, *evidence, imagery=None, model_result=None):
        file = f"{len(self.items) + 1:02d}-{slug}.png"
        buffer = BytesIO()
        try:
            fig.savefig(buffer, format="png", dpi=118)
        finally:
            plt.close(fig)
        buffer.seek(0)
        with Image.open(buffer) as image:
            colors = 256 if imagery else 112
            quantized = image.convert("RGB").quantize(colors=colors, dither=Image.Dither.NONE)
        path = self.root / file
        pixels = hashlib.sha256(quantized.convert("RGB").tobytes()).hexdigest()
        if pixels in self.digests:
            raise ValueError(f"Duplicate figure pixels: {file}")
        self.digests.add(pixels)
        meta = PngImagePlugin.PngInfo()
        meta.add_itxt("Title", title)
        meta.add_itxt("Description", caption)
        if imagery:
            meta.add_itxt("Source and license", CREDITS[imagery])
        quantized.save(path, optimize=True, pnginfo=meta)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if model_result is None:
            model_result = group not in {"Architecture", "Dataset and split audit"}
        self.items.append(Figure(file, group, title, caption, tuple(evidence), digest, imagery, model_result))

    def complete(self, minimum=40, minimum_model=0):
        if len(self.items) < minimum:
            raise ValueError(f"Expected at least {minimum} figures, got {len(self.items)}.")
        empirical = sum(item.model_result for item in self.items)
        if empirical < minimum_model:
            raise ValueError(f"Expected at least {minimum_model} model-result figures, got {empirical}.")
        record = {"schema_version": 1, "total": len(self.items), "model_results": empirical,
                  "groups": dict(Counter(item.group for item in self.items)),
                  "figures": [asdict(item) for item in self.items]}
        (self.root / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
        (self.root / "README.md").write_text(markdown(record, prefix=""), encoding="utf-8")
        return record


def markdown(record, *, prefix, collapse=False):
    lines = ["## Architecture and results gallery", "",
             f"**{record['total']} original figures** including {record['model_results']} drawn from training or evaluated checkpoints. The experiments use small, provisional subsets. "
             "Captions distinguish measured training and inference from architecture diagrams and label audits.", ""]
    for group in record["groups"]:
        figures = [(number, item) for number, item in enumerate(record["figures"], 1) if item["group"] == group]
        if collapse:
            lines.extend(["<details open>" if group == "Architecture" else "<details>", f"<summary><strong>{group} ({len(figures)} figures)</strong></summary>", ""])
        else:
            lines.extend([f"### {group}", ""])
        for number, item in figures:
            source = CREDITS.get(item["imagery"], "")
            title = item["title"]
            lines.extend([f"**Figure {number}. {title}**", "",
                          f"![{title}]({prefix}{item['file']})", "",
                          item["caption"] + (f" {source}." if source else ""), ""])
        if collapse:
            lines.extend(["</details>", ""])
    lines.extend([f"[Source manifest and SHA-256 hashes]({prefix}manifest.json)", ""])
    return "\n".join(lines)
