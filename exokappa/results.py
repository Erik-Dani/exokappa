"""Carpeta de resultados de una corrida y exportación a CSV / JSON / NPZ."""
import json
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import flatten, save_json

try:
    from zoneinfo import ZoneInfo
    _TZ = ZoneInfo("America/Bogota")
except Exception:  # pragma: no cover
    _TZ = None


class Run:
    """Una corrida = una carpeta con fecha y hora; nunca sobrescribe corridas anteriores."""

    def __init__(self, base_dir, run_id=None):
        self.base = Path(base_dir)
        self.id = run_id or datetime.now(_TZ).strftime("%Y-%m-%d_%H%M")
        self.dir = self.base / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "modelos").mkdir(exist_ok=True)
        (self.dir / "figuras").mkdir(exist_ok=True)

    def path(self, name):
        return self.dir / name

    def save_config(self, cfg, name="config"):
        save_json(cfg, self.dir / f"{name}.json")
        pd.DataFrame(flatten(cfg)).to_csv(self.dir / f"{name}.csv", index=False)
        print(f"  ✔ {name}.json / {name}.csv")

    def save_csv(self, df, name, verbose=True):
        p = self.dir / f"{name}.csv"
        df.to_csv(p, index=False)
        if verbose:
            print(f"  ✔ {p.name}: {len(df)} filas × {df.shape[1]} columnas")
        return p

    def save_npz(self, name, **arrays):
        p = self.dir / "modelos" / f"{name}.npz"
        np.savez(p, **arrays)
        return p

    def list_csv(self):
        return sorted(p.name for p in self.dir.glob("*.csv"))

    def zip(self, name=None):
        name = name or f"resultados_{self.id}.zip"
        out = self.base / name
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in self.dir.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(self.base))
        print(f"  ✔ {out}")
        return out
