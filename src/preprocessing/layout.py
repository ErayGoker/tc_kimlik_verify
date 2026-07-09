from pathlib import Path

import yaml

DEFAULT_LAYOUT = "configs/layouts/tur.yaml"
DEFAULT_LAYOUTS_DIR = "configs/layouts"


def resolve_layout_path(
    image_path: str | Path,
    layouts_dir: str | Path = DEFAULT_LAYOUTS_DIR,
    explicit: str | Path | None = None,
    default: str | Path = DEFAULT_LAYOUT,
) -> str:
    """Resolve layout path: explicit > <parent-folder>.yaml > default."""
    if explicit is not None:
        return str(explicit)

    country = Path(image_path).parent.name
    candidate = Path(layouts_dir) / f"{country}.yaml"
    if candidate.is_file():
        return str(candidate)

    return str(default)


def load_layout(layout_path: str | Path) -> dict:
    with open(layout_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
