"""Read release YAML and historical JSON configuration mappings."""
import json
from pathlib import Path


def load_mapping(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        config = json.loads(text)
    else:
        import yaml
        config = yaml.safe_load(text)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    return config
