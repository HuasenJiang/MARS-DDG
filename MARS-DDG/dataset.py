import copy
import functools
import math
from pathlib import Path

import torch
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Polypeptide import index_to_one, one_to_index
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

from mars_ddg.common_utils.protein.parsers import parse_biopython_structure
from mars_ddg.common_utils.transforms import get_transform
from mars_ddg.data.skempi import SkempiDataset


MARS_DDG_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = MARS_DDG_ROOT / "mars_ddg" / "data"

DEFAULT_PAD_VALUES = {
    "aa": 21,
    "chain_nb": -1,
    "chain_id": " ",
}


class PaddingCollate:
    def __init__(self, length_ref_key="aa", pad_values=DEFAULT_PAD_VALUES):
        self.length_ref_key = length_ref_key
        self.pad_values = pad_values

    @staticmethod
    def _pad_last(x, n, value=0):
        if isinstance(x, torch.Tensor):
            assert x.size(0) <= n
            if x.size(0) == n:
                return x
            pad_size = [n - x.size(0)] + list(x.shape[1:])
            pad = torch.full(pad_size, fill_value=value).to(x)
            return torch.cat([x, pad], dim=0)
        if isinstance(x, list):
            return x + [value] * (n - len(x))
        return x

    @staticmethod
    def _get_common_keys(list_of_dict):
        keys = set(list_of_dict[0].keys())
        for item in list_of_dict[1:]:
            keys = keys.intersection(item.keys())
        return keys

    def _get_pad_value(self, key):
        return self.pad_values.get(key, 0)

    def __call__(self, data_list):
        max_length = max(data[self.length_ref_key].size(0) for data in data_list)
        max_length = math.ceil(max_length / 8) * 8
        keys = self._get_common_keys(data_list)
        data_list_padded = []
        for data in data_list:
            data_padded = {
                key: self._pad_last(value, max_length, value=self._get_pad_value(key))
                for key, value in data.items()
                if key in keys
            }
            data_list_padded.append(data_padded)
        return default_collate(data_list_padded)


def inf_iterator(iterable):
    iterator = iter(iterable)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(iterable)


def _data_dir_from_config(config):
    return Path(getattr(config, "data_dir", DEFAULT_DATA_DIR)).resolve()


def _dataset_paths(dataset_name, data_dir):
    data_dir = Path(data_dir)
    if dataset_name == "SKEMPI_v2":
        csv_name = "skempi_v2.csv"
    else:
        csv_name = f"{dataset_name}.csv"
    cache_dir = data_dir / f"{dataset_name}_cache"
    return {
        "csv_path": data_dir / csv_name,
        "pdb_dir": cache_dir / f"{dataset_name}_PDBs",
        "cache_dir": cache_dir,
    }


class SkempiDatasetManager:
    def __init__(self, config, num_cvfolds, num_workers=4):
        self.config = config
        self.num_cvfolds = num_cvfolds
        self.num_workers = num_workers
        self.data_dir = _data_dir_from_config(config)
        self.train_loaders = []
        self.val_loaders = []

        for fold in range(num_cvfolds):
            train_loader, val_loader, pretrain_loader = self.init_loaders(fold)
            self.train_loaders.append(train_loader)
            self.val_loaders.append(val_loader)
        self.pretrain_loader = pretrain_loader

    def init_loaders(self, fold):
        dataset_name = getattr(self.config, "dataset", "SKEMPI_v2")
        paths = _dataset_paths(dataset_name, self.data_dir)
        pretrain_paths = _dataset_paths("SKEMPI_v2", self.data_dir)
        rebuild_cache = getattr(self.config, "rebuild_cache", False)

        dataset = functools.partial(
            SkempiDataset,
            csv_path=paths["csv_path"],
            pdb_dir=paths["pdb_dir"],
            cache_dir=paths["cache_dir"],
            num_cvfolds=self.num_cvfolds,
            cvfold_index=fold,
            patch_size=self.config.patch_size,
            reset=rebuild_cache,
        )
        pretrain_dataset = SkempiDataset(
            csv_path=pretrain_paths["csv_path"],
            pdb_dir=pretrain_paths["pdb_dir"],
            cache_dir=pretrain_paths["cache_dir"],
            num_cvfolds=self.num_cvfolds,
            cvfold_index=fold,
            split="all",
            patch_size=self.config.patch_size,
            reset=rebuild_cache,
        )

        train_dataset = dataset(split="train")
        val_dataset = dataset(split="val")
        if len(train_dataset) == 0:
            raise ValueError(
                "Training dataset is empty. "
                f"dataset={dataset_name}, csv_path={paths['csv_path']}, "
                f"pdb_dir={paths['pdb_dir']}, cache_dir={paths['cache_dir']}. "
                "If entries.pkl or structures.pkl was created from a wrong path, delete those cache files and rerun."
            )
        train_complexes = {entry["complex"] for entry in train_dataset.entries}
        val_complexes = {entry["complex"] for entry in val_dataset.entries}
        leakage = train_complexes.intersection(val_complexes)
        assert len(leakage) == 0, f"data leakage {leakage}"

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=PaddingCollate(),
            num_workers=self.num_workers,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=PaddingCollate(),
            num_workers=self.num_workers,
        )
        pretrain_loader = DataLoader(
            pretrain_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=PaddingCollate(),
            num_workers=self.num_workers,
        )

        print(
            "Fold %d: Train %d, Val %d, All %d, Pretrain %d"
            % (fold, len(train_dataset), len(val_dataset), len(train_dataset) + len(val_dataset), len(pretrain_dataset))
        )
        return inf_iterator(train_loader), val_loader, inf_iterator(pretrain_loader)

    def get_train_loader(self, fold):
        return self.train_loaders[fold]

    def get_val_loader(self, fold):
        return self.val_loaders[fold]


class SARSDataset(Dataset):
    def __init__(self, mutations, data_dir=DEFAULT_DATA_DIR, patch_size=128):
        self.pdb_path = Path(data_dir) / "7FAE_RBD_Fv.pdb"
        self.data = None
        self.seq_map = None
        self._load_structure()
        self.mutations = self._parse_mutations(mutations)
        self.transform = get_transform([
            {"type": "select_atom", "resolution": "backbone+CB"},
            {"type": "selected_region_fixed_size_patch", "select_attr": "mut_flag", "patch_size": patch_size},
        ])

    def _load_structure(self):
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(None, str(self.pdb_path))
        self.data, self.seq_map = parse_biopython_structure(structure[0])

    def _parse_mutations(self, mutations):
        parsed = []
        for mutation in mutations:
            wt, chain, mt = mutation[0], mutation[1], mutation[-1]
            seq = int(mutation[2:-1])
            position = (chain, seq)
            if position not in self.seq_map:
                continue
            if mt == "*":
                for mt_idx in range(20):
                    mt_name = index_to_one(mt_idx)
                    if mt_name == wt:
                        continue
                    parsed.append({"position": position, "wt": wt, "mt": mt_name})
            else:
                parsed.append({"position": position, "wt": wt, "mt": mt})
        return parsed

    def __len__(self):
        return len(self.mutations)

    def __getitem__(self, index):
        data = copy.deepcopy(self.data)
        mutation = self.mutations[index]
        mut_pos_idx = self.seq_map[mutation["position"]]
        data["mut_flag"] = torch.zeros(size=data["aa"].shape, dtype=torch.bool)
        data["mut_flag"][mut_pos_idx] = True
        data["aa_mut"] = data["aa"].clone()
        data["aa_mut"][mut_pos_idx] = one_to_index(mutation["mt"])
        data = self.transform(data)
        data["ddG"] = 0
        data["mutstr"] = "{}{}{}{}".format(
            mutation["wt"],
            mutation["position"][0],
            mutation["position"][1],
            mutation["mt"],
        )
        return data


def get_pretrain_data(args, num_workers=4):
    data_dir = _data_dir_from_config(args)
    paths = _dataset_paths("SKEMPI_v2", data_dir)
    pretrain_dataset = SkempiDataset(
        csv_path=paths["csv_path"],
        pdb_dir=paths["pdb_dir"],
        cache_dir=paths["cache_dir"],
        num_cvfolds=1,
        cvfold_index=0,
        split="all",
        patch_size=args.patch_size,
    )
    loader = DataLoader(
        pretrain_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=PaddingCollate(),
        num_workers=num_workers,
    )
    print("Pretrain %d" % len(pretrain_dataset))
    return inf_iterator(loader)


def get_SARS_data(batch_size, config):
    data_dir = Path(getattr(config, "data_dir", DEFAULT_DATA_DIR)).resolve()
    patch_size = getattr(config, "patch_size", 128)
    dataset = SARSDataset(mutations=config.mutations, data_dir=data_dir, patch_size=patch_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=PaddingCollate())


__all__ = [
    "PaddingCollate",
    "SkempiDatasetManager",
    "get_SARS_data",
    "get_pretrain_data",
]
