import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import get_cosine_schedule_with_warmup
from sklearn.metrics import (
    average_precision_score,
    auc,
    f1_score,
    hamming_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt

import config
from dataset import UnifiedPeptideDataset, custom_collate_fn, get_partition_frames
# 引入上面的新模型
from model import EsmAxPGDLAdapted, StructAMPE2E_Opt

# ================= 配置 =================
BATCH_SIZE = config.BATCH_SIZE
GRADIENT_ACCUMULATION_STEPS = config.GRADIENT_ACCUMULATION_STEPS
EPOCHS = config.EPOCHS
LEARNING_RATE = config.LEARNING_RATE
DEVICE = config.DEVICE


def compute_pos_weights(df, device):
    mask = df["Label"].eq(1)
    if "has_multilabel" in df.columns:
        mask &= df["has_multilabel"].eq(1)
    labels = df.loc[mask, config.LABEL_COLUMNS].values
    pos_counts = np.sum(labels, axis=0)
    neg_counts = len(labels) - pos_counts
    weights = torch.tensor(neg_counts / (pos_counts + 1e-6), dtype=torch.float)
    return torch.clamp(weights, max=config.POS_WEIGHT_MAX).to(device)


def train_one_epoch(model, loader, optimizer, scaler, scheduler, pos_weight):
    model.train()
    total_loss = 0.0
    processed_batches = 0
    criterion_bin = nn.CrossEntropyLoss()
    criterion_multi = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="Training E2E Final")):
        if batch is None: continue

        input_ids = batch['input_ids'].to(DEVICE)
        attn_mask = batch['attention_mask'].to(DEVICE)
        graph_data = batch['graph_data'].to(DEVICE)
        phys_feats = batch['explicit_features'].to(DEVICE)
        y_bin = batch['binary_label'].to(DEVICE)
        y_multi = batch['multilabel_vector'].to(DEVICE)
        has_multilabel = batch['has_multilabel'].to(DEVICE)

        with autocast():
            out = model(input_ids, attn_mask, graph_data, phys_feats)
            loss_b = criterion_bin(out["binary"], y_bin)
            amp_mask = (y_bin == 1) & has_multilabel
            if amp_mask.sum() > 0:
                loss_m = criterion_multi(out["multilabel"][amp_mask], y_multi[amp_mask].float())
            else:
                loss_m = torch.tensor(0.0, device=DEVICE)
            # 使用简单的固定权重，因为 AutoLoss 可能引入不稳定
            loss = 0.3 * loss_b + 0.7 * loss_m
            loss = loss / GRADIENT_ACCUMULATION_STEPS

        scaler.scale(loss).backward()

        if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
        processed_batches += 1

    return total_loss / max(processed_batches, 1)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_score = [], []
    y_multi_true, y_multi_prob = [], []
    for batch in loader:
        if batch is None: continue
        input_ids = batch['input_ids'].to(DEVICE)
        attn_mask = batch['attention_mask'].to(DEVICE)
        graph_data = batch['graph_data'].to(DEVICE)
        phys_feats = batch['explicit_features'].to(DEVICE)
        out = model(input_ids, attn_mask, graph_data, phys_feats)
        y_true.extend(batch['binary_label'].cpu().numpy())
        y_score.extend(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())
        amp_mask = (batch['binary_label'] == 1) & batch['has_multilabel']
        if amp_mask.sum() > 0:
            y_multi_true.append(batch['multilabel_vector'][amp_mask].cpu().numpy())
            y_multi_prob.append(
                torch.sigmoid(out["multilabel"][amp_mask.to(DEVICE)]).cpu().numpy()
            )
    try:
        binary_auc = roc_auc_score(y_true, y_score)
    except ValueError:
        binary_auc = 0.0
    macro_f1 = 0.0
    if y_multi_true:
        y_multi_true = np.concatenate(y_multi_true)
        y_multi_prob = np.concatenate(y_multi_prob)
        macro_f1 = f1_score(
            y_multi_true, y_multi_prob > 0.5, average="macro", zero_division=0
        )
    print(f"Validation Binary AUC: {binary_auc:.4f} | AMP-only Macro F1: {macro_f1:.4f}")
    return binary_auc, macro_f1


@torch.no_grad()
def evaluate_physchem_group_ablation(model, loader, fold):
    model.eval()
    groups = {
        "none": None,
        "DSSP": (0, 3),
        "AAC_global": (3, 27),
        "DPC": (27, 427),
        "PAAC": (427, 457),
    }
    collected = {
        name: {"binary": [], "multi": []}
        for name in groups
    }
    binary_true = []
    multi_true = []
    multi_masks = []

    for batch in tqdm(loader, desc=f"PhysChem group ablation fold {fold}"):
        if batch is None:
            continue
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        graph_data = batch["graph_data"].to(DEVICE)
        explicit = batch["explicit_features"].to(DEVICE)
        binary_true.append(batch["binary_label"].cpu().numpy())
        multi_true.append(batch["multilabel_vector"].cpu().numpy())
        multi_masks.append(
            ((batch["binary_label"] == 1) & batch["has_multilabel"]).cpu().numpy()
        )

        for group_name, bounds in groups.items():
            group_features = explicit
            if bounds is not None:
                group_features = explicit.clone()
                group_features[:, bounds[0]:bounds[1]] = 0
            output = model(input_ids, attention_mask, graph_data, group_features)
            collected[group_name]["binary"].append(
                torch.softmax(output["binary"], dim=1)[:, 1].cpu().numpy()
            )
            collected[group_name]["multi"].append(
                torch.sigmoid(output["multilabel"]).cpu().numpy()
            )

    y_binary = np.concatenate(binary_true).astype(int)
    y_multi = np.concatenate(multi_true).astype(int)
    labeled_amp = np.concatenate(multi_masks).astype(bool)
    rows = []
    for group_name in groups:
        p_binary = np.concatenate(collected[group_name]["binary"])
        p_multi = np.concatenate(collected[group_name]["multi"])
        rows.append({
            "fold": fold,
            "ablated_group": group_name,
            "AUC": roc_auc_score(y_binary, p_binary),
            "AUPR": average_precision_score(y_binary, p_binary),
            "MCC": matthews_corrcoef(y_binary, p_binary > 0.5),
            "Macro_F1": f1_score(
                y_multi[labeled_amp],
                p_multi[labeled_amp] > 0.5,
                average="macro",
                zero_division=0,
            ),
            "Hamming_Loss": hamming_loss(
                y_multi[labeled_amp], p_multi[labeled_amp] > 0.5
            ),
        })
    output_path = config.MODELS_DIR / f"physchem_group_ablation_homology_fold{fold}.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Saved physicochemical group ablation to {output_path}")


@torch.no_grad()
def save_results_and_plot(
    model, loader, save_path, evaluation_split, plot_dir, make_plots=True
):
    print(f"Generating results for {save_path}...")
    model.eval()

    y_bin, p_bin, y_multi_list, p_multi_list = [], [], [], []
    sample_ids, sequences, cohorts, folds, has_multilabel = [], [], [], [], []

    for batch in tqdm(loader, desc="Testing"):
        if batch is None: continue
        input_ids = batch['input_ids'].to(DEVICE)
        attn_mask = batch['attention_mask'].to(DEVICE)
        graph_data = batch['graph_data'].to(DEVICE)
        phys_feats = batch['explicit_features'].to(DEVICE)

        out = model(input_ids, attn_mask, graph_data, phys_feats)

        y_bin.extend(batch['binary_label'].cpu().numpy())
        p_bin.extend(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())
        y_multi_list.append(batch['multilabel_vector'].cpu().numpy())
        p_multi_list.append(torch.sigmoid(out["multilabel"]).cpu().numpy())
        sample_ids.extend(batch["sample_id"])
        sequences.extend(batch["sequence"])
        cohorts.extend(batch["cohort"])
        folds.extend(batch["fold_homology"])
        has_multilabel.extend(batch["has_multilabel"].cpu().numpy())

    y_multi = np.concatenate(y_multi_list)
    p_multi = np.concatenate(p_multi_list)

    df = pd.DataFrame()
    df["sample_id"] = sample_ids
    df["Sequence"] = sequences
    df["cohort"] = cohorts
    df["fold_homology"] = folds
    df["has_multilabel"] = has_multilabel
    df["evaluation_split"] = evaluation_split
    df["True_Binary"] = y_bin
    df["Prob_Binary"] = p_bin
    for i, lab in enumerate(config.LABEL_COLUMNS):
        df[f"True_{lab}"] = y_multi[:, i]
        df[f"Prob_{lab}"] = p_multi[:, i]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Saved predictions to {save_path}")

    if make_plots:
        plot_performance_internal(df, plot_dir)


def plot_performance_internal(df, save_dir):
    """自动绘制 ROC 和 PR 曲线"""
    os.makedirs(save_dir, exist_ok=True)
    tasks = [("Binary", "Binary")] + [(l, f"Anti-{l}") for l in config.LABEL_COLUMNS]

    plt.rcParams['font.family'] = 'sans-serif'

    fig_roc, axes_roc = plt.subplots(2, 3, figsize=(18, 10))
    fig_pr, axes_pr = plt.subplots(2, 3, figsize=(18, 10))
    axes_roc, axes_pr = axes_roc.ravel(), axes_pr.ravel()

    print("\n=== StructAMP-Final Performance ===")
    for i, (key, title) in enumerate(tasks):
        if key == "Binary":
            yt, ys = df["True_Binary"].values, df["Prob_Binary"].values
        else:
            # AMP-only Evaluation
            mask = (df["True_Binary"] == 1) & (df["has_multilabel"] == 1)
            if mask.sum() == 0: continue
            yt, ys = df[f"True_{key}"].values[mask], df[f"Prob_{key}"].values[mask]

        # ROC
        fpr, tpr, _ = roc_curve(yt, ys)
        auc_s = auc(fpr, tpr)
        axes_roc[i].plot(fpr, tpr, color='#9467BD', lw=2.5, label=f'AUC={auc_s:.3f}')
        axes_roc[i].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes_roc[i].set_title(title)
        axes_roc[i].legend(loc='lower right')

        # PR
        prec, rec, _ = precision_recall_curve(yt, ys)
        ap_s = average_precision_score(yt, ys)
        axes_pr[i].plot(rec, prec, color='#9467BD', lw=2.5, label=f'AP={ap_s:.3f}')
        axes_pr[i].plot([0, 1], [yt.mean(), yt.mean()], 'k--', alpha=0.5)
        axes_pr[i].set_title(title)
        axes_pr[i].legend(loc='lower left')

        print(f"{title.ljust(20)}: AUC={auc_s:.4f}, AP={ap_s:.4f}")

    fig_roc.savefig(f"{save_dir}/e2e_final_roc.png")
    fig_pr.savefig(f"{save_dir}/e2e_final_pr.png")
    print(f"Plots saved to {save_dir}")


def main():
    config.set_random_seed()
    protocol, fold = config.get_split_settings()
    run_tag = config.get_run_tag()
    model_variant = os.getenv("STRUCTAMP_MODEL_VARIANT", "structamp").strip().lower()
    if model_variant not in {"structamp", "esmaxpgdl"}:
        raise ValueError(
            "STRUCTAMP_MODEL_VARIANT must be 'structamp' or 'esmaxpgdl'."
        )
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available() and str(DEVICE).startswith("cuda"):
        torch.cuda.set_device(torch.device(DEVICE))

    print(f"=== Starting model variant: {model_variant} ===")

    # 1. Data
    df_train, df_val, df_test, df_external = get_partition_frames(protocol, fold)
    tokenizer = config.get_tokenizer(config.SEQ_MODEL_NAME)

    dataset_kwargs = {
        "processed_dir": config.PROCESSED_DATA_DIR,
        "tokenizer": tokenizer,
        "max_token_len": config.MAX_TOKEN_LEN,
        "require_graph": True,
        "include_explicit": True,
    }
    train_ds = UnifiedPeptideDataset(df_train, **dataset_kwargs)
    val_ds = UnifiedPeptideDataset(df_val, **dataset_kwargs)
    test_ds = UnifiedPeptideDataset(df_test, **dataset_kwargs)
    external_ds = UnifiedPeptideDataset(df_external, **dataset_kwargs)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS,
                              collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS,
                            collate_fn=custom_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS,
                             collate_fn=custom_collate_fn)
    external_loader = DataLoader(external_ds, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=config.NUM_WORKERS, collate_fn=custom_collate_fn)

    # 2. Model
    if model_variant == "structamp":
        model = StructAMPE2E_Opt(esm_model_name=config.SEQ_MODEL_NAME).to(DEVICE)
        sequence_checkpoint = config.MODELS_DIR / f"seq_only_{run_tag}.pth"
        if not sequence_checkpoint.exists():
            raise FileNotFoundError(
                f"Missing fold-matched sequence checkpoint: {sequence_checkpoint}"
            )
        sequence_state = torch.load(sequence_checkpoint, map_location=DEVICE)
        model_state = model.state_dict()
        compatible_state = {
            key: value
            for key, value in sequence_state.items()
            if key in model_state and model_state[key].shape == value.shape
        }
        model.load_state_dict(compatible_state, strict=False)
        model.freeze_sequence_baseline()
        print(
            f"Loaded {len(compatible_state)} sequence-baseline tensors "
            f"from {sequence_checkpoint}"
        )
    else:
        model = EsmAxPGDLAdapted(
            esm_model_name=config.SEQ_MODEL_NAME
        ).to(DEVICE)

    if os.getenv("STRUCTAMP_SMOKE_ONLY", "0") == "1":
        model.eval()
        batch = next(batch for batch in external_loader if batch is not None)
        with torch.no_grad(), autocast():
            output = model(
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
                batch["graph_data"].to(DEVICE),
                batch["explicit_features"].to(DEVICE),
            )
        print(
            f"Smoke test passed: binary={tuple(output['binary'].shape)} "
            f"multilabel={tuple(output['multilabel'].shape)}"
        )
        return

    if os.getenv("STRUCTAMP_EVAL_ONLY", "0") == "1":
        checkpoint_path = config.MODELS_DIR / f"{config.STRUCTAMP_MODEL_TAG}_{run_tag}.bin"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing evaluation checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
        perturbation = model.structure_perturbation.replace(".", "p")
        output_path = config.MODELS_DIR / (
            f"{config.STRUCTAMP_MODEL_TAG}_{run_tag}_perturb_{perturbation}_test_results.csv"
        )
        print(
            f"Evaluation-only mode: perturbation={model.structure_perturbation} "
            f"checkpoint={checkpoint_path}"
        )
        save_results_and_plot(
            model,
            test_loader,
            output_path,
            "test",
            config.VISUALIZATION_DIR / run_tag / f"perturb_{perturbation}",
            make_plots=False,
        )
        return

    if os.getenv("STRUCTAMP_PHYSCHEM_GROUP_ABLATION", "0") == "1":
        checkpoint_path = config.MODELS_DIR / f"{config.STRUCTAMP_MODEL_TAG}_{run_tag}.bin"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing evaluation checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
        evaluate_physchem_group_ablation(model, test_loader, fold)
        return

    # 3. Optimizer
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE,
                                  weight_decay=1e-3)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader),
                                                num_training_steps=len(train_loader) * EPOCHS)
    scaler = GradScaler()
    pos_weight = compute_pos_weights(df_train, DEVICE)

    # 4. Train
    checkpoint_path = config.MODELS_DIR / f"{config.STRUCTAMP_MODEL_TAG}_{run_tag}.bin"
    if model_variant == "structamp":
        baseline_auc, best_f1 = evaluate(model, val_loader)
        torch.save(model.state_dict(), checkpoint_path)
        print(
            f"Epoch 0/{EPOCHS} | Sequence-equivalent baseline "
            f"| Val Binary AUC: {baseline_auc:.4f} "
            f"| Val AMP-only Macro F1: {best_f1:.4f}"
        )
    else:
        best_f1 = float("-inf")
    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, scaler, scheduler, pos_weight)
        val_auc, val_f1 = evaluate(model, val_loader)
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | Loss: {loss:.4f} "
            f"| Val Binary AUC: {val_auc:.4f} | Val AMP-only Macro F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)

    # 5. Result
    print("Loading best model...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    save_results_and_plot(
        model, val_loader,
        config.MODELS_DIR / f"{config.STRUCTAMP_MODEL_TAG}_{run_tag}_val_results.csv",
        "val", config.VISUALIZATION_DIR / run_tag / "val"
    )
    save_results_and_plot(
        model, test_loader,
        config.MODELS_DIR / f"{config.STRUCTAMP_MODEL_TAG}_{run_tag}_test_results.csv",
        "test", config.VISUALIZATION_DIR / run_tag / "test"
    )
    if len(df_external):
        save_results_and_plot(
            model, external_loader,
            config.MODELS_DIR / f"{config.STRUCTAMP_MODEL_TAG}_{run_tag}_external_results.csv",
            "external", config.VISUALIZATION_DIR / run_tag / "external"
        )


if __name__ == "__main__":
    main()
