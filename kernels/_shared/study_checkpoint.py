"""
Reusable Optuna -> Kaggle Dataset checkpointer, so a long sweep's study can be
inspected MID-RUN by downloading the dataset (batch kernels don't expose logs or
working-dir output until they commit).

How it works: every `every_n_trials` completed trials, we copy the study's SQLite
.db plus a small best_params.json into a folder and push it as a NEW VERSION of a
Kaggle Dataset via the API. Because the study is resumable from that .db, you can
download the dataset anytime and read best-so-far params / the trials dataframe.

Design constraints:
- Requires the kernel to have internet enabled (enable_internet: true).
- Uploads are throttled (every_n_trials, default 10) to avoid spamming dataset
  versions / hitting rate limits.
- Upload failures NEVER crash a trial — wrapped in try/except; a blip just skips
  that checkpoint and the sweep continues. Visibility is best-effort, not critical.

Usage inside a kernel:
    from study_checkpoint import make_checkpoint_callback
    cb = make_checkpoint_callback(
        study_db_path=WORK / "lgbm_s6e5.db",
        dataset_slug="szymonkapiski/s6e5-lgbm-study",
        title="s6e5-lgbm-study",
        every_n_trials=10,
    )
    study.optimize(objective, ..., callbacks=[cb, _stop])
"""
import json, shutil, time
from pathlib import Path


def _ensure_dataset(api, folder: Path, slug: str, title: str):
    """Create the dataset if missing, else push a new version. Best-effort."""
    owner, name = slug.split("/")
    meta = {
        "title": title,
        "id": slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    # Try a version bump first; if the dataset doesn't exist yet, create it.
    try:
        api.dataset_create_version(
            str(folder), version_notes=f"checkpoint {int(time.time())}",
            dir_mode="zip", quiet=True,
        )
    except Exception:
        api.dataset_create_new(str(folder), dir_mode="zip", quiet=True, public=False)


def make_checkpoint_callback(study_db_path, dataset_slug: str, title: str,
                             every_n_trials: int = 10):
    study_db_path = Path(study_db_path)
    out = study_db_path.parent / "_ckpt"
    out.mkdir(exist_ok=True)

    # Authenticate once; if creds/internet are unavailable, disable silently.
    api = None
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
    except Exception as e:
        print(f"[ckpt] disabled (no Kaggle API): {e}")

    def _cb(study, trial):
        if api is None:
            return
        # Throttle: only every_n_trials completed trials.
        n_done = len([t for t in study.trials
                      if t.state.name == "COMPLETE"])
        if n_done == 0 or n_done % every_n_trials != 0:
            return
        try:
            shutil.copy2(study_db_path, out / study_db_path.name)
            (out / "best_params.json").write_text(json.dumps({
                "best_value": study.best_value,
                "best_params": study.best_params,
                "n_trials": len(study.trials),
                "n_complete": n_done,
            }, indent=2))
            _ensure_dataset(api, out, dataset_slug, title)
            print(f"[ckpt] uploaded study at {n_done} trials, "
                  f"best={study.best_value:.5f}")
        except Exception as e:
            print(f"[ckpt] upload skipped: {e}")

    return _cb
