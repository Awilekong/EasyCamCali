from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_data(path: str | Path) -> Any:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(text)
    return json.loads(text)


def write_data(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        path.write_text(
            yaml.safe_dump(data, allow_unicode=False, sort_keys=False),
            encoding="utf-8",
        )
        return
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
