import json
import os
import random
import shutil
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def check_dir(path, overwrite=True):
    path = Path(path)
    if not path.exists():
        path.mkdir(parents=True)
    elif overwrite:
        shutil.rmtree(path)
        path.mkdir(parents=True)


def load_json_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return Namespace(**json.load(f))


def save_source_snapshot(save_dir, project_root):
    save_dir = Path(save_dir)
    project_root = Path(project_root)
    snapshot_dir = save_dir / "codes"
    check_dir(snapshot_dir)
    shutil.copyfile(project_root / "train_skempi_v2.py", snapshot_dir / "train_skempi_v2.py")
    shutil.copytree(project_root / "mars_ddg", snapshot_dir / "mars_ddg")
    if (project_root / "configs").exists():
        shutil.copytree(project_root / "configs", snapshot_dir / "configs")


def overall_correlations(df):
    pearson = df[["ddG", "ddG_pred"]].corr("pearson").iloc[0, 1]
    spearman = df[["ddG", "ddG_pred"]].corr("spearman").iloc[0, 1]
    return {
        "overall_pearson": pearson,
        "overall_spearman": spearman,
    }


def percomplex_correlations(df, limit=10):
    rows = []
    for complex_name in df["complex"].unique():
        df_complex = df.query("complex == @complex_name")
        if len(df_complex) < limit:
            continue
        rows.append({
            "complex": complex_name,
            "pearson": df_complex[["ddG", "ddG_pred"]].corr("pearson").iloc[0, 1],
            "spearman": df_complex[["ddG", "ddG_pred"]].corr("spearman").iloc[0, 1],
        })
    corr_table = pd.DataFrame(rows)
    if corr_table.empty:
        return {
            "percomplex_pearson": np.nan,
            "percomplex_spearman": np.nan,
        }
    average = corr_table[["pearson", "spearman"]].mean()
    return {
        "percomplex_pearson": average["pearson"],
        "percomplex_spearman": average["spearman"],
    }


def overall_auroc(df):
    labels = (df["ddG"] > 0).to_numpy()
    if len(np.unique(labels)) < 2:
        score = np.nan
    else:
        score = roc_auc_score(labels, df["ddG_pred"].to_numpy())
    return {"auroc": score}


def overall_rmse_mae(df):
    true = df["ddG"].to_numpy()
    pred = df["ddG_pred"].to_numpy()[:, None]
    reg = LinearRegression().fit(pred, true)
    pred_corrected = reg.predict(pred)
    rmse = np.sqrt(((true - pred_corrected) ** 2).mean())
    mae = np.abs(true - pred_corrected).mean()
    return {
        "rmse": rmse,
        "mae": mae,
    }


def eval_skempi(df_items, mode, ddg_cutoff=None):
    assert mode in ("all", "single", "multiple")
    if mode == "single":
        df_items = df_items.query("num_muts == 1")
    elif mode == "multiple":
        df_items = df_items.query("num_muts > 1")
    if ddg_cutoff is not None:
        df_items = df_items.query("ddG >= @ddg_cutoff * -1 and ddG <= @ddg_cutoff")
    result = {"method": "MARS-DDG"}
    for func in (overall_correlations, overall_rmse_mae, overall_auroc, percomplex_correlations):
        result.update(func(df_items))
    result["mode"] = mode
    return pd.DataFrame([result])


def eval_skempi_three_modes(results, ddg_cutoff=None):
    metrics = [
        eval_skempi(results, mode="all", ddg_cutoff=ddg_cutoff),
        eval_skempi(results, mode="single", ddg_cutoff=ddg_cutoff),
        eval_skempi(results, mode="multiple", ddg_cutoff=ddg_cutoff),
    ]
    return pd.concat(metrics, axis=0).reset_index(drop=True)
