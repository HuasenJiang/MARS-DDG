import os
import shutil
from pathlib import Path

import yaml
from easydict import EasyDict

from mars_ddg.training.utils import eval_skempi, eval_skempi_three_modes, set_seed


MARS_DDG_ROOT = Path(__file__).resolve().parent


def check_dir(path, overwrite=True):
    path = Path(path)
    if not path.exists():
        path.mkdir(parents=True)
    elif overwrite:
        shutil.rmtree(path)
        path.mkdir(parents=True)


def save_code(save_dir):
    save_code_dir = Path(save_dir) / "codes"
    check_dir(save_code_dir)

    for file_name in ("train_skempi_v2.py", "trainer.py", "dataset.py", "utils.py"):
        src = MARS_DDG_ROOT / file_name
        if src.exists():
            shutil.copyfile(src, save_code_dir / file_name)

    for src in (MARS_DDG_ROOT / "mars_ddg").rglob("*.py"):
        if "__pycache__" in src.parts:
            continue
        rel_path = src.relative_to(MARS_DDG_ROOT)
        dst = save_code_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    configs_dir = MARS_DDG_ROOT / "configs"
    if configs_dir.exists():
        shutil.copytree(configs_dir, save_code_dir / "configs", dirs_exist_ok=True)


class Loader(yaml.SafeLoader):
    def __init__(self, stream):
        try:
            self._root = os.path.split(stream.name)[0]
        except AttributeError:
            self._root = os.path.curdir
        super().__init__(stream)


def load_config(config_path):
    config_path = Path(config_path)
    if not config_path.exists():
        fallback = MARS_DDG_ROOT / "mars_ddg" / "data" / config_path.name
        if fallback.exists():
            config_path = fallback
    with open(config_path, "r", encoding="utf-8") as f:
        config = EasyDict(yaml.load(f, Loader))
    config_name = config_path.stem
    return config, config_name


__all__ = [
    "set_seed",
    "check_dir",
    "eval_skempi_three_modes",
    "eval_skempi",
    "save_code",
    "load_config",
]
