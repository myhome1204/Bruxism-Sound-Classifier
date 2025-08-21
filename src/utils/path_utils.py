from pathlib import Path
import os



def _find_project_root() -> Path:

    if "PYTHONPATH" in os.environ:
        return Path(os.environ["PYTHONPATH"]).resolve()

    return Path(__file__).resolve().parents[1]

PROJECT_ROOT = _find_project_root()

def path(*parts) -> Path:
    return PROJECT_ROOT.joinpath(*parts)
