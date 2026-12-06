"""Record actual mini-batches, optimizer steps and accumulation per epoch."""
from collections import Counter
import json
import math

import numpy as np
from ultralytics.utils.torch_utils import de_parallel

from data.schema import CLASSES


def expected_iterations(images, batch, epochs=1):
    if min(images, batch, epochs) < 1:
        raise ValueError("Images, batch and epochs must be positive.")
    per_epoch = math.ceil(images / batch)
    return {"training_list_entries": images, "requested_batch": batch, "iterations_per_epoch": per_epoch,
            "planned_total_iterations": per_epoch * epochs}


def sampling_weights(labels):
    counts = Counter(int(i) for item in labels for i in np.asarray(item["cls"]).ravel())
    positive = [counts[i] for i in range(len(CLASSES)) if counts[i]]
    median = float(np.median(positive)) if positive else 1.
    return [min(4., max(.25, math.sqrt(median / counts[i]))) if counts[i] else 1.
            for i in range(len(CLASSES))]


class Telemetry:
    def __init__(self, trainer):
        self.trainer = trainer
        self.batches = self.updates = 0
        self.steps = Counter()
        self.handle = None
        for signal, callback in (("on_train_start", self.start), ("on_train_epoch_start", self.reset),
                                 ("on_train_batch_end", self.batch), ("on_train_epoch_end", self.epoch),
                                 ("on_train_end", self.close)):
            trainer.add_callback(signal, callback)

    def start(self, trainer):
        self.handle = trainer.optimizer.register_step_post_hook(self.updated)
        model = de_parallel(trainer.model)
        if model.yaml.get("loss_variant") == "class-weighted":
            weights = sampling_weights(trainer.train_loader.dataset.labels)
            model.yaml["classification_weights"] = weights
            trainer.ema.ema.yaml["classification_weights"] = weights
        receipt = {
            **expected_iterations(len(trainer.train_loader.dataset), trainer.batch_size, trainer.epochs),
            "loader_batches": len(trainer.train_loader), "resolved_batch": trainer.batch_size,
            "nominal_batch": trainer.args.nbs, "first_epoch": trainer.start_epoch + 1,
            "device": str(trainer.device), "fp16_amp_enabled": bool(trainer.amp),
            "precision_requested": model.yaml.get("research_precision", "auto"),
            "loss_variant": model.yaml.get("loss_variant", "standard"),
            "classification_weights": model.yaml.get("classification_weights"),
            "initialization": getattr(trainer, "initialization", None),
        }
        with (trainer.save_dir / "training_runtime.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(receipt) + "\n")

    def reset(self, _):
        self.batches = self.updates = 0
        self.steps.clear()

    def updated(self, *_):
        self.updates += 1

    def batch(self, trainer):
        self.batches += 1
        self.steps[int(trainer.accumulate)] += 1

    def epoch(self, trainer):
        record = {"epoch": trainer.epoch + 1, "iterations": self.batches,
                  "actual_optimizer_updates": self.updates, "accumulation_histogram": dict(sorted(self.steps.items())),
                  "nominal_effective_batches": sorted(trainer.batch_size * n for n in self.steps)}
        with (trainer.save_dir / "training_steps.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")

    def close(self, _):
        if self.handle:
            self.handle.remove()
            self.handle = None
