"""Regenerate reconstruction metadata without modifying the production dataset.

Run from the repository root:
    python scripts/regenerate_reconstruction_metadata.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# When executed as `python scripts/...py`, Python adds scripts/ (not the repo root)
# to sys.path. Add the project root so the `src` package is importable.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reconstruction.pipeline import run_reconstruction_pipeline


def main() -> None:
    source_csv = ROOT / "mobilite_casa_settat_final.csv"
    target_metadata = ROOT / "data" / "reconstruction" / "reconstruction_metadata.csv"

    if not source_csv.exists():
        raise FileNotFoundError(f"Dataset source introuvable: {source_csv}")

    with tempfile.TemporaryDirectory(prefix="mobility-reconstruction-") as tmp:
        tmp_root = Path(tmp)
        result = run_reconstruction_pipeline(
            original_csv=source_csv,
            output_dir=tmp_root / "data",
            reports_dir=tmp_root / "reports",
            mode="generate-candidate",
            seed=42,
        )
        generated_metadata = Path(result["metadata_csv"])
        if not generated_metadata.is_file():
            raise FileNotFoundError(f"Métadonnées générées introuvables: {generated_metadata}")

        target_metadata.parent.mkdir(parents=True, exist_ok=True)
        temporary_target = target_metadata.with_suffix(".csv.tmp")
        shutil.copyfile(generated_metadata, temporary_target)
        temporary_target.replace(target_metadata)

    print(f"Métadonnées actualisées: {target_metadata}")
    print("CSV de production inchangé; les sorties candidat ont été supprimées avec le dossier temporaire.")


if __name__ == "__main__":
    main()
