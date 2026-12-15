"""Storage-only reliability layer for the unmodified AMD23 Scenario B runner.

This module intentionally does NOT change training algorithms, architectures,
random seeds, model selection, validation, or the sealed final test set.
It runs on the existing locked experiment and preserves runner source SHA256.

Use only with user-owned, trusted experiment checkpoints. The PyTorch loaders
use weights_only=False because these files contain optimizer and RNG state.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch

PATCH_VERSION = "unattended_verified_storage_v1_20261109"

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_own_checkpoint(path: Path) -> dict:
    # Only load checkpoints created by this experiment, not untrusted files.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint payload is not a dictionary: {path}")
    if not isinstance(state.get("model_state"), dict) or not state["model_state"]:
        raise RuntimeError(f"Missing model_state in checkpoint: {path}")
    return state


def validate_identity(state: dict, digest: str, model: str, seed: int, path: Path):
    if (state.get("experiment_digest") != digest
            or state.get("model_name") != model
            or int(state.get("training_seed", -1)) != seed):
        raise RuntimeError(f"Checkpoint identity does not match the locked experiment: {path}")


def validated_complete(best: Path, metadata_path: Path, digest: str, model: str, seed: int) -> bool:
    if not (best.is_file() and metadata_path.is_file()):
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("experiment_digest") != digest:
        raise RuntimeError(f"Completion metadata has a different experiment digest: {metadata_path}")
    if metadata.get("model") != model or int(metadata.get("seed", -1)) != seed:
        raise RuntimeError(f"Completion metadata model/seed mismatch: {metadata_path}")
    if metadata.get("completed") is not True:
        return False
    saved = read_own_checkpoint(best)
    validate_identity(saved, digest, model, seed, best)
    if int(saved.get("epoch", -1)) != int(metadata.get("best_epoch", -2)):
        raise RuntimeError(f"Best epoch and completion metadata disagree: {best}")
    if abs(float(saved.get("validation_loss", float("inf"))) - float(metadata["best_validation_loss"])) > 1e-6:
        raise RuntimeError(f"Best validation loss and completion metadata disagree: {best}")
    del saved
    gc.collect()
    return True


def checked_transfer(src: Path, dest: Path, expected_hash: str | None = None,
                     max_attempts: int = 3) -> str:
    """Copy a LOCAL verified checkpoint to Drive via verified temp + rename."""
    src = Path(src)
    dest = Path(dest)
    if not src.is_file():
        raise FileNotFoundError(f"Checkpoint source missing: {src}")
    source_hash = expected_hash or sha256_file(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(1, max_attempts + 1):
        temp_target = dest.with_name(dest.name + ".uploading")
        try:
            with src.open("rb") as reader, temp_target.open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
            if sha256_file(temp_target) != source_hash:
                raise IOError(f"Temporary checkpoint checksum mismatch: {temp_target}")
            os.replace(temp_target, dest)
            if not dest.is_file() or sha256_file(dest) != source_hash:
                raise IOError(f"Final checkpoint checksum mismatch: {dest}")
            return source_hash
        except Exception as error:
            last_error = error
            print(f"STORAGE RETRY {attempt}/{max_attempts}: {type(error).__name__}: {error}", flush=True)
            try:
                temp_target.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < max_attempts:
                time.sleep(2 * attempt)
    raise IOError(f"Checkpoint upload failed after {max_attempts} attempts: {dest}") from last_error


class SafeStore:
    def __init__(self, runner, cfg, digest: str, mirror_best: bool = True,
                 compact_resume_after_complete: bool = True):
        self.runner = runner
        self.cfg = cfg
        self.digest = digest
        self.mirror_best = mirror_best
        self.compact_resume_after_complete = compact_resume_after_complete
        self.local_stage = Path("/content/amd23_verified_checkpoint_stage")
        self.local_stage.mkdir(parents=True, exist_ok=True)
        self.root = Path(cfg.run_root)
        self.mirror_root = self.root / "_best_checkpoint_mirror"
        # Reusing the notebook cell must not stack wrappers around wrappers.
        self.original_atomic_torch_save = getattr(
            runner, "_amd23_original_atomic_torch_save", runner.atomic_torch_save
        )
        self.original_atomic_json = getattr(
            runner, "_amd23_original_atomic_json", runner.atomic_json
        )
        self._installed = False

    def mirror_path(self, model: str, seed: int) -> Path:
        return self.mirror_root / self.runner.model_slug(model) / f"seed_{seed}" / "best_model.pt"

    def mirror_verified_best(self, src: Path, model: str, seed: int):
        if not self.mirror_best:
            return
        src_hash = sha256_file(src)
        mirror = self.mirror_path(model, seed)
        if mirror.is_file() and sha256_file(mirror) == src_hash:
            return
        checked_transfer(src, mirror, src_hash)
        saved = read_own_checkpoint(mirror)
        validate_identity(saved, self.digest, model, seed, mirror)
        del saved
        gc.collect()
        print(f"MIRROR VERIFIED: {model} seed {seed} ({mirror.stat().st_size:,} bytes)", flush=True)

    def verified_save(self, path, obj):
        path = Path(path)
        if path.name not in {"best_model.pt", "last_resume.pt"}:
            return self.original_atomic_torch_save(path, obj)
        temp_folder = Path(tempfile.mkdtemp(prefix="amd23_", dir=self.local_stage))
        temp_local = temp_folder / path.name
        completed = False
        try:
            with temp_local.open("wb") as stream:
                torch.save(obj, stream)
                stream.flush()
                os.fsync(stream.fileno())
            expected = sha256_file(temp_local)
            checked_transfer(temp_local, path, expected)
            if path.name == "best_model.pt":
                verified = read_own_checkpoint(path)
                validate_identity(verified, self.digest, obj["model_name"],
                                  int(obj["training_seed"]), path)
                if int(verified.get("epoch", -1)) != int(obj["epoch"]):
                    raise RuntimeError(f"Best checkpoint epoch mismatch after upload: {path}")
                del verified
                gc.collect()
            completed = True
        finally:
            if completed:
                shutil.rmtree(temp_folder)
            else:
                print(f"LOCAL CHECKPOINT RETAINED FOR RECOVERY: {temp_local}", flush=True)
        print(f"CHECKPOINT VERIFIED: {path.name} ({path.stat().st_size:,} bytes)", flush=True)

    def guarded_json(self, path, obj):
        path = Path(path)
        if path.name != "complete.json":
            return self.original_atomic_json(path, obj)
        model = str(obj["model"])
        seed = int(obj["seed"])
        if obj.get("experiment_digest") != self.digest:
            raise RuntimeError("Refusing completion under a different experiment digest.")
        best = path.parent / "best_model.pt"
        if not best.is_file():
            raise RuntimeError(f"Completion blocked: best checkpoint absent: {best}")
        verified = read_own_checkpoint(best)
        validate_identity(verified, self.digest, model, seed, best)
        if int(verified.get("epoch", -1)) != int(obj["best_epoch"]):
            raise RuntimeError("Completion blocked: best epoch differs from the saved checkpoint.")
        if abs(float(verified.get("validation_loss", float("inf"))) - float(obj["best_validation_loss"])) > 1e-6:
            raise RuntimeError("Completion blocked: validation loss mismatch.")
        del verified
        gc.collect()
        self.mirror_verified_best(best, model, seed)
        self.original_atomic_json(path, obj)
        if not validated_complete(best, path, self.digest, model, seed):
            raise RuntimeError("Completion failed post-save validation.")
        if self.compact_resume_after_complete and self.mirror_best:
            resume_path = path.parent / "last_resume.pt"
            if resume_path.exists():
                try:
                    resume_path.unlink()
                    print(f"COMPACTED: deleted redundant resume checkpoint after verified primary + mirror: {model}, {seed}", flush=True)
                except OSError as error:
                    print(f"WARNING: could not compact completed resume checkpoint: {error}", flush=True)

    def install(self):
        if self._installed:
            return
        if not hasattr(self.runner, "_amd23_original_atomic_torch_save"):
            self.runner._amd23_original_atomic_torch_save = self.original_atomic_torch_save
        if not hasattr(self.runner, "_amd23_original_atomic_json"):
            self.runner._amd23_original_atomic_json = self.original_atomic_json
        self.runner.atomic_torch_save = self.verified_save
        self.runner.atomic_json = self.guarded_json
        self._installed = True
        print("Verified checkpoint storage installed; runner source file remains unchanged.")

    def attempt_mirror_restore(self, dest: Path, model: str, seed: int) -> bool:
        mirror = self.mirror_path(model, seed)
        if not mirror.is_file():
            return False
        saved = read_own_checkpoint(mirror)
        validate_identity(saved, self.digest, model, seed, mirror)
        del saved
        gc.collect()
        checked_transfer(mirror, dest)
        restored = read_own_checkpoint(dest)
        validate_identity(restored, self.digest, model, seed, dest)
        del restored
        gc.collect()
        print(f"RESTORED verified best checkpoint from mirror: {model} seed {seed}", flush=True)
        return True

    def quarantine_run(self, folder: Path, model: str, seed: int, reason: str):
        archive = (self.root / "_recovery_archive" / self.runner.model_slug(model))
        archive.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = archive / f"seed_{seed}_{timestamp}_{uuid.uuid4().hex[:8]}"
        # Rename rather than delete so the full history remains auditable.
        os.rename(folder, target)
        print(f"ARCHIVED incomplete run ({reason}): {folder} -> {target}", flush=True)

    def reconcile_existing_runs(self):
        """Never mix incompatible experiments; preserve incomplete history."""
        counts = {"verified_complete": 0, "resumable": 0, "reset_for_rerun": 0, "not_started": 0}
        for model in self.cfg.model_names:
            for seed in self.cfg.training_seeds:
                folder = self.runner.run_dir(self.root, model, seed)
                if not folder.is_dir():
                    counts["not_started"] += 1
                    continue
                best = folder / "best_model.pt"
                resume = folder / "last_resume.pt"
                completion = folder / "complete.json"
                # Detect explicit incompatible metadata before making any changes.
                if completion.is_file():
                    status = json.loads(completion.read_text(encoding="utf-8"))
                    if status.get("experiment_digest") != self.digest:
                        raise RuntimeError(f"Different experiment digest in {completion}; refusing to modify folder.")
                if best.is_file():
                    loaded = read_own_checkpoint(best)
                    validate_identity(loaded, self.digest, model, seed, best)
                    del loaded
                    gc.collect()
                elif completion.is_file():
                    self.attempt_mirror_restore(best, model, seed)
                if completion.is_file():
                    if best.is_file() and validated_complete(best, completion, self.digest, model, seed):
                        self.mirror_verified_best(best, model, seed)
                        counts["verified_complete"] += 1
                        print(f"EXISTING COMPLETE: {model} seed {seed}", flush=True)
                        continue
                    # Metadata alone does not substitute for checkpoint weights.
                    self.quarantine_run(folder, model, seed, "completion marker without usable best weights")
                    counts["reset_for_rerun"] += 1
                    continue
                if resume.is_file():
                    state = read_own_checkpoint(resume)
                    validate_identity(state, self.digest, model, seed, resume)
                    if state.get("best_epoch") is not None and not best.is_file():
                        del state
                        gc.collect()
                        self.quarantine_run(folder, model, seed, "resume refers to missing best checkpoint")
                        counts["reset_for_rerun"] += 1
                    elif best.is_file():
                        selected = read_own_checkpoint(best)
                        matches_resume = (
                            int(selected.get("epoch", -1)) == int(state.get("best_epoch", -2))
                            and abs(float(selected.get("validation_loss", float("inf")))
                                    - float(state.get("best_validation_loss", float("inf")))) <= 1e-6
                        )
                        del state, selected
                        gc.collect()
                        if not matches_resume:
                            self.quarantine_run(folder, model, seed,
                                                "best checkpoint and resume selection metadata disagree")
                            counts["reset_for_rerun"] += 1
                        else:
                            counts["resumable"] += 1
                            print(f"RESUMABLE PARTIAL RUN: {model} seed {seed}", flush=True)
                    else:
                        del state
                        gc.collect()
                        counts["resumable"] += 1
                        print(f"RESUMABLE PARTIAL RUN: {model} seed {seed}", flush=True)
                    continue
                # Preserve any orphan logs/checkpoints before rerunning.
                if any(folder.iterdir()):
                    self.quarantine_run(folder, model, seed, "no valid resume or completion metadata")
                    counts["reset_for_rerun"] += 1
                else:
                    counts["not_started"] += 1
        print("RECONCILIATION COUNTS:", counts, flush=True)
        return counts


def check_drive_write(root: Path, megabytes: int = 32):
    """Check current Drive write/read integrity; does not check future persistence."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    filename = root / f"_io_preflight_{uuid.uuid4().hex}.bin"
    payload_block = b"AMD23_SCENARIO_B_STORAGE_TEST_11215" * 320
    intended = int(megabytes * 1024 * 1024)
    h_written = hashlib.sha256()
    try:
        with filename.open("wb") as file:
            remaining = intended
            while remaining > 0:
                block = payload_block[:min(len(payload_block), remaining)]
                file.write(block)
                h_written.update(block)
                remaining -= len(block)
            file.flush()
            os.fsync(file.fileno())
        if filename.stat().st_size != intended or sha256_file(filename) != h_written.hexdigest():
            raise IOError("Google Drive preflight write/read integrity verification failed")
    finally:
        filename.unlink(missing_ok=True)
    print(f"Drive preflight write/read passed for {megabytes} MiB.", flush=True)


def run_unattended(runner, cfg, *, mirror_best=True, compact_resume_after_complete=True):
    """Start every remaining run with ONE click while the runtime remains alive."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime before training.")
    # No inspection, loading, or inference on the held-out test images.
    _, manifest_sha = runner.verify_manifest(cfg, include_test_files=False)
    root, digest = runner.init_experiment(cfg, manifest_sha)
    check_drive_write(root, megabytes=32)
    store = SafeStore(runner, cfg, digest, mirror_best=mirror_best,
                      compact_resume_after_complete=compact_resume_after_complete)
    store.install()
    store.reconcile_existing_runs()
    # Operational patch audit kept separate from the original science lock.
    metadata = {
        "patch_version": PATCH_VERSION,
        "patch_source_sha256": sha256_file(Path(__file__)),
        "core_runner_source_sha256": sha256_file(Path(runner.__file__)),
        "core_experiment_digest": digest,
        "training_protocol_changed": False,
        "checkpoint_mirroring": bool(mirror_best),
        "compact_resume_after_complete": bool(compact_resume_after_complete),
        "unattended_scheduler": "all_remaining_sequentially_in_current_runtime",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    runner.atomic_json(root / "io_reliability_patch_audit.json", metadata)
    print("ALL-REMAINING-RUNS AUTO MODE: no two-run limit; one sequential training call.", flush=True)
    result = runner.run_training_plan(cfg, max_new_runs=len(cfg.model_names) * len(cfg.training_seeds))
    if not (result["status"] == "complete").all():
        raise RuntimeError("Some runs did not finish. Relaunch the same notebook after reconnecting.")
    print("ALL 15 RUNS VERIFIED COMPLETE. Final test remains sealed in this notebook.", flush=True)
    return result
