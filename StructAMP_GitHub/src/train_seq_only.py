import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    hamming_loss,
    classification_report
)
from transformers import EsmConfig, EsmModel, get_cosine_schedule_with_warmup

import config
from dataset import UnifiedPeptideDataset, custom_collate_fn, get_partition_frames


# ==================== 1. 核心模块: Label-Wise Attention ====================

class LabelWiseAttention(nn.Module):
    def __init__(self, feature_dim, num_labels):
        super(LabelWiseAttention, self).__init__()
        self.num_labels = num_labels
        self.feature_dim = feature_dim
        self.label_queries = nn.Parameter(torch.Tensor(num_labels, feature_dim))
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        nn.init.xavier_uniform_(self.label_queries)
        self.scale = feature_dim ** -0.5
        self.last_attention_weights = None

    def forward(self, x):
        x = x.permute(0, 2, 1)  # [B, L, C]
        B, L, C = x.shape
        Q = self.query_proj(self.label_queries).unsqueeze(0).expand(B, -1, -1)
        K = self.key_proj(x)
        V = self.value_proj(x)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        self.last_attention_weights = attn_probs.detach()
        label_specific_features = torch.matmul(attn_probs, V)
        out = self.out_proj(label_specific_features)
        return out


# ==================== 2. 模型定义: Seq-Fusion (ESM2 + CNN + Fusion) ====================

class MultiKernelCNN(nn.Module):
    def __init__(self, in_dim, out_dim, kernels=(3, 5, 7)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_dim, out_dim, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_dim),
                nn.ReLU()
            ) for k in kernels
        ])
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        outs = [conv(x) for conv in self.convs]
        out = torch.cat(outs, dim=1)
        return self.dropout(out)


class SeqFusionModel(nn.Module):
    # 核心修改1: 指定默认模型为esm2_t33_650M_UR50D
    def __init__(
        self,
        num_labels,
        esm_model_name=config.SEQ_MODEL_NAME,
        load_pretrained_esm=True,
    ):
        super().__init__()
        # 加载esm2_t33_650M_UR50D模型
        if load_pretrained_esm:
            self.esm2 = EsmModel.from_pretrained(
                esm_model_name, add_pooling_layer=False
            )
        else:
            esm_config = EsmConfig.from_pretrained(
                esm_model_name, local_files_only=True
            )
            self.esm2 = EsmModel(esm_config, add_pooling_layer=False)

        # 核心修改2: esm2_t33_650M_UR50D的嵌入维度是1280 (覆盖config中的值，避免配置文件不一致)
        esm_dim = 1280  # 原config.ESM2_EMBEDDING_DIM替换为固定值1280
        esm_dim = self.esm2.config.hidden_size
        base_cnn_dim = config.CNN_CHANNEL_DIM
        kernels = (3, 5, 7)

        # CNN
        self.local_cnn = MultiKernelCNN(esm_dim, base_cnn_dim, kernels=kernels)
        cnn_out_dim = base_cnn_dim * len(kernels)

        # Attention
        self.lwa = LabelWiseAttention(feature_dim=cnn_out_dim, num_labels=num_labels)

        # [关键修改] 融合层: Global (C) + Local (C) -> 2*C
        self.fusion_dim = cnn_out_dim * 2

        # Binary Head (Global only)
        self.binary_head = nn.Sequential(
            nn.Linear(cnn_out_dim, cnn_out_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(cnn_out_dim // 2, 2)
        )

        # Multi-label Head (Fusion)
        # 输入维度翻倍，因为它同时看到了全局和局部信息
        self.multilabel_fc = nn.Sequential(
            nn.Linear(self.fusion_dim, cnn_out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cnn_out_dim, 1)
        )

    def forward(self, input_ids, attention_mask):
        # 1. Feature Extraction
        esm_out = self.esm2(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = esm_out.last_hidden_state

        cnn_in = token_emb.permute(0, 2, 1)
        cnn_feat = self.local_cnn(cnn_in)  # [B, C, L]
        cnn_feat = torch.nan_to_num(cnn_feat, nan=0.0)

        # 2. Global Features (Max Pooling) - 擅长捕捉显著特征(如ABP)
        global_feat = torch.max(cnn_feat, dim=2).values  # [B, C]

        # 3. Local Specific Features (LWA) - 擅长特征解耦(如G-/G+)
        label_feat = self.lwa(cnn_feat)  # [B, Num_Labels, C]

        # 4. Binary Task
        binary_logits = self.binary_head(global_feat)

        # 5. Multi-label Task (Fusion)
        # 将 Global 特征扩展并拼接到每个 Label 特征上
        # global_feat: [B, C] -> [B, 1, C] -> [B, Num_Labels, C]
        global_feat_expanded = global_feat.unsqueeze(1).expand(-1, label_feat.size(1), -1)

        # Concat: [B, Num_Labels, 2*C]
        fusion_feat = torch.cat([label_feat, global_feat_expanded], dim=-1)

        multilabel_logits = self.multilabel_fc(fusion_feat).squeeze(-1)

        return {
            "binary": binary_logits,
            "multilabel": multilabel_logits
        }


# ==================== 3. 辅助评估函数 ====================

def calculate_binary_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    acc = accuracy_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred)  # Sensitivity
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
    pre = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    aupr = average_precision_score(y_true, y_prob)

    print(f"  [Binary Metrics] ACC: {acc:.4f} | Sn: {sn:.4f} | Sp: {sp:.4f} | Pre: {pre:.4f}")
    print(f"                   F1:  {f1:.4f} | MCC: {mcc:.4f} | AUC: {auc:.4f} | AUPR: {aupr:.4f}")
    return {"ACC": acc, "Sn": sn, "Sp": sp, "Pre": pre, "F1": f1, "MCC": mcc, "AUC": auc, "AUPR": aupr}


def calculate_multilabel_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)

    subset_acc = accuracy_score(y_true, y_pred)
    h_loss = hamming_loss(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    try:
        macro_auc = roc_auc_score(y_true, y_prob, average='macro')
        macro_aupr = average_precision_score(y_true, y_prob, average='macro')
    except ValueError:
        macro_auc = 0.0
        macro_aupr = 0.0

    print(f"  [Multi-label Metrics] Subset Acc: {subset_acc:.4f} | Hamming Loss: {h_loss:.4f}")
    print(
        f"                        Macro F1:   {macro_f1:.4f}   | Macro AUC:    {macro_auc:.4f} | Macro AUPR: {macro_aupr:.4f}")
    return {"Subset_Acc": subset_acc, "Hamming_Loss": h_loss, "Macro_F1": macro_f1, "Macro_AUC": macro_auc,
            "Macro_AUPR": macro_aupr}


# ==================== 4. 训练流程 ====================

def compute_pos_weights(df, device):
    mask = df["Label"].eq(1)
    if "has_multilabel" in df.columns:
        mask &= df["has_multilabel"].eq(1)
    labels = df.loc[mask, config.LABEL_COLUMNS].values
    pos_counts = np.sum(labels, axis=0)
    neg_counts = len(labels) - pos_counts
    weights = torch.tensor(neg_counts / (pos_counts + 1e-6), dtype=torch.float)
    weights = torch.clamp(weights, max=config.POS_WEIGHT_MAX)
    return weights.to(device)


def train_one_epoch(model, loader, optimizer, device, scaler, scheduler, pos_weight):
    model.train()
    criterion_bin = nn.CrossEntropyLoss()
    criterion_multi = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    total_loss = 0.0
    processed_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="Training (Seq-Fusion)")):
        if batch is None: continue

        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_multi = batch["multilabel_vector"].to(device)
        has_multilabel = batch["has_multilabel"].to(device)

        with autocast():
            out = model(input_ids, attn)
            loss_b = criterion_bin(out["binary"], y_bin)

            amp_mask = (y_bin == 1) & has_multilabel
            if amp_mask.sum() > 0:
                loss_m = criterion_multi(out["multilabel"][amp_mask], y_multi[amp_mask].float())
            else:
                loss_m = torch.tensor(0.0, device=device)

            loss = 0.2 * loss_b + 0.8 * loss_m
            loss = loss / config.GRADIENT_ACCUMULATION_STEPS

        scaler.scale(loss).backward()

        if (step + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * config.GRADIENT_ACCUMULATION_STEPS
        processed_batches += 1

    return total_loss / max(processed_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device, mode="Validation"):
    model.eval()
    y_bin_all, p_bin_all = [], []
    y_multi_all, p_multi_all = [], []
    m_preds_amp, m_true_amp, m_probs_amp = [], [], []

    for batch in loader:
        if batch is None: continue
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        out = model(input_ids, attn)

        y_bin = batch["binary_label"]
        y_multi = batch["multilabel_vector"]
        has_multilabel = batch["has_multilabel"]

        # 收集二分类结果
        y_bin_all.append(y_bin.cpu().numpy())
        p_bin_all.append(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())

        # 收集AMP样本的多标签结果
        amp_mask = (y_bin == 1) & has_multilabel
        if amp_mask.sum() > 0:
            probs_m = torch.sigmoid(out["multilabel"][amp_mask.to(device)])
            m_probs_amp.append(probs_m.cpu().numpy())
            m_true_amp.append(y_multi[amp_mask].cpu().numpy())
            m_preds_amp.append((probs_m > 0.5).int().cpu().numpy())

    # --- 打印详细指标 ---
    print(f"\n>>> Evaluating on {mode} Set <<<")

    # 1. 二分类指标
    y_bin_all = np.concatenate(y_bin_all)
    p_bin_all = np.concatenate(p_bin_all)
    calculate_binary_metrics(y_bin_all, p_bin_all)

    # 2. 多标签指标 (仅AMP样本)
    amp_macro_f1 = 0.0
    if m_true_amp:
        y_amp_true = np.concatenate(m_true_amp)
        y_amp_pred = np.concatenate(m_preds_amp)
        y_amp_prob = np.concatenate(m_probs_amp)

        print(f"\n  [{mode}] AMP-only Multi-label Report:")
        metrics = calculate_multilabel_metrics(y_amp_true, y_amp_prob)
        amp_macro_f1 = metrics["Macro_F1"]
        print(classification_report(y_amp_true, y_amp_pred, target_names=config.LABEL_COLUMNS, zero_division=0))
    else:
        print("  No AMP samples found for evaluation.")

    return amp_macro_f1  # 返回F1用于调度器或Early Stopping


@torch.no_grad()
def dump_results_csv(model, loader, device, csv_path, evaluation_split):
    model.eval()
    y_bin_all, p_bin_all = [], []
    y_multi_all, p_multi_all = [], []
    sample_ids_all, cohorts_all, folds_all, has_multilabel_all = [], [], [], []
    sequences_all = []  # 新增：收集序列数据

    print(f"\nDump Results: Generating {os.path.basename(csv_path)}...")

    for batch in tqdm(loader, desc="Inference"):
        if batch is None: continue
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        out = model(input_ids, attn)

        # 收集序列数据
        if "sequence" in batch:
            sequences_all.extend(batch["sequence"])
            sample_ids_all.extend(batch["sample_id"])
            cohorts_all.extend(batch["cohort"])
            folds_all.extend(batch["fold_homology"])
            has_multilabel_all.extend(batch["has_multilabel"].cpu().numpy())
        elif hasattr(loader.dataset, 'df') and "Sequence" in loader.dataset.df.columns:
            if "index" in batch:
                batch_indices = batch["index"].cpu().numpy()
                batch_sequences = loader.dataset.df.iloc[batch_indices]["Sequence"].tolist()
                sequences_all.extend(batch_sequences)

        y_bin_all.append(batch["binary_label"].cpu().numpy())
        y_multi_all.append(batch["multilabel_vector"].cpu().numpy())
        p_bin_all.append(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())
        p_multi_all.append(torch.sigmoid(out["multilabel"]).cpu().numpy())

    # 构建DataFrame
    df = pd.DataFrame()
    df["sample_id"] = sample_ids_all
    df["Sequence"] = sequences_all
    df["cohort"] = cohorts_all
    df["fold_homology"] = folds_all
    df["has_multilabel"] = has_multilabel_all
    df["evaluation_split"] = evaluation_split
    df["True_Binary"] = np.concatenate(y_bin_all)
    df["Prob_Binary"] = np.concatenate(p_bin_all)

    y_m = np.concatenate(y_multi_all)
    p_m = np.concatenate(p_multi_all)
    for i, lab in enumerate(config.LABEL_COLUMNS):
        df[f"True_{lab}"] = y_m[:, i]
        df[f"Prob_{lab}"] = p_m[:, i]

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"✅ Saved to {csv_path} (包含Sequence列)")

    # 额外：在保存时也计算一次最终测试集的完整指标
    print("\n[Final Test Set Metrics from Dump]")
    calculate_binary_metrics(df["True_Binary"].values, df["Prob_Binary"].values)

    amp_df = df[(df["True_Binary"] == 1) & (df["has_multilabel"] == 1)]
    if len(amp_df) > 0:
        y_amp_true = amp_df[[f"True_{lab}" for lab in config.LABEL_COLUMNS]].values
        y_amp_prob = amp_df[[f"Prob_{lab}" for lab in config.LABEL_COLUMNS]].values
        print("\n  [Final] AMP-only Multi-label Metrics:")
        calculate_multilabel_metrics(y_amp_true, y_amp_prob)


# ==================== Main ====================

def main():
    config.set_random_seed()
    protocol, fold = config.get_split_settings()
    run_tag = config.get_run_tag()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Running SOTA Seq-Fusion Model (LWA + Global Pooling) ===")
    print(f"=== Using ESM2 Model: {config.SEQ_MODEL_NAME} ===")
    print(f"=== Split protocol: {run_tag} ===")

    df_train, df_val, df_test, df_external = get_partition_frames(protocol, fold)
    smoke_limit = int(os.getenv("STRUCTAMP_SMOKE_LIMIT", "0"))
    if smoke_limit > 0:
        df_train = df_train.head(smoke_limit).copy()
        df_val = df_val.head(smoke_limit).copy()
        df_test = df_test.head(smoke_limit).copy()
        df_external = df_external.head(smoke_limit).copy()
    tokenizer = config.get_tokenizer(config.SEQ_MODEL_NAME)

    dataset_kwargs = {
        "processed_dir": config.PROCESSED_DATA_DIR,
        "tokenizer": tokenizer,
        "max_token_len": config.MAX_TOKEN_LEN,
        "require_graph": False,
        "include_explicit": False,
    }
    train_ds = UnifiedPeptideDataset(df_train, **dataset_kwargs)
    val_ds = UnifiedPeptideDataset(df_val, **dataset_kwargs)
    test_ds = UnifiedPeptideDataset(df_test, **dataset_kwargs)
    external_ds = UnifiedPeptideDataset(df_external, **dataset_kwargs)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS,
                              collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS,
                            collate_fn=custom_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS,
                             collate_fn=custom_collate_fn)
    external_loader = DataLoader(external_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                                 num_workers=config.NUM_WORKERS, collate_fn=custom_collate_fn)

    # 显式指定使用 esm2_t33_650M_UR50D
    model = SeqFusionModel(
        esm_model_name=config.SEQ_MODEL_NAME,
        num_labels=config.NUM_LABELS
    ).to(config.DEVICE)

    if os.getenv("STRUCTAMP_SMOKE_ONLY", "0") == "1":
        batch = next(iter(train_loader))
        with torch.no_grad():
            output = model(
                batch["input_ids"].to(config.DEVICE),
                batch["attention_mask"].to(config.DEVICE),
            )
        print(
            f"Smoke test passed: binary={tuple(output['binary'].shape)} "
            f"multilabel={tuple(output['multilabel'].shape)}"
        )
        return

    FREEZE_LAYERS = 6
    for name, p in model.esm2.named_parameters():
        if "encoder.layer." in name:
            layer_id = int(name.split("encoder.layer.")[1].split(".")[0])
            if layer_id < FREEZE_LAYERS: p.requires_grad = False
        elif "embeddings" in name:
            p.requires_grad = False

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=1e-3,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader),
                                                num_training_steps=len(train_loader) * config.EPOCHS)
    scaler = GradScaler()
    pos_weight = compute_pos_weights(df_train, config.DEVICE)

    if os.getenv("STRUCTAMP_SMOKE_TRAIN_STEP", "0") == "1":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(config.DEVICE)
        import time

        started = time.perf_counter()
        loss = train_one_epoch(
            model, train_loader, optimizer, config.DEVICE, scaler, scheduler, pos_weight
        )
        elapsed = time.perf_counter() - started
        peak_gb = (
            torch.cuda.max_memory_allocated(config.DEVICE) / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        print(
            f"Training smoke test passed: loss={loss:.4f} "
            f"elapsed={elapsed:.2f}s peak_gpu_memory={peak_gb:.2f}GB"
        )
        return

    checkpoint_path = config.MODELS_DIR / f"seq_only_{run_tag}.pth"
    best_f1 = float("-inf")
    for epoch in range(config.EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, config.DEVICE, scaler, scheduler, pos_weight)
        # 调用重构后的评估函数
        val_f1 = evaluate(model, val_loader, config.DEVICE, mode="Validation")

        print(f"Epoch {epoch + 1}: Loss {loss:.4f} | Val AMP-only Macro F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)

    # 训练结束后保存验证集和测试集结果，并打印最终指标
    model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE))
    dump_results_csv(
        model, val_loader, config.DEVICE,
        config.MODELS_DIR / f"seq_only_{run_tag}_val_results.csv", "val"
    )
    dump_results_csv(
        model, test_loader, config.DEVICE,
        config.MODELS_DIR / f"seq_only_{run_tag}_test_results.csv", "test"
    )
    if len(df_external):
        dump_results_csv(
            model, external_loader, config.DEVICE,
            config.MODELS_DIR / f"seq_only_{run_tag}_external_results.csv", "external"
        )


@torch.no_grad()
def predict_sequence_batch(model, tokenizer, sequences, device, batch_size):
    binary_probabilities = []
    multilabel_probabilities = []
    for start in range(0, len(sequences), batch_size):
        batch_sequences = sequences[start:start + batch_size]
        encoding = tokenizer(
            batch_sequences,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=config.MAX_TOKEN_LEN,
            return_tensors="pt",
        )
        output = model(
            encoding["input_ids"].to(device),
            encoding["attention_mask"].to(device),
        )
        binary_probabilities.append(torch.softmax(output["binary"], dim=1)[:, 1].cpu().numpy())
        multilabel_probabilities.append(torch.sigmoid(output["multilabel"]).cpu().numpy())
    return np.concatenate(binary_probabilities), np.concatenate(multilabel_probabilities)


def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 1.0
    for rank_index in range(len(order) - 1, -1, -1):
        original_index = order[rank_index]
        rank = rank_index + 1
        running = min(running, p_values[original_index] * len(p_values) / rank)
        adjusted[original_index] = running
    return np.clip(adjusted, 0.0, 1.0)


def summarize_mutational_sensitivity(frame):
    from scipy.stats import fisher_exact, wilcoxon

    print("\n=== Mutation sensitivity summary ===")
    label_summary = frame.groupby("target_label").agg(
        unique_samples=("sample_id", "nunique"),
        mutations=("delta_target_probability", "size"),
        mean_delta=("delta_target_probability", "mean"),
        median_delta=("delta_target_probability", "median"),
        positive_delta_rate=("delta_target_probability", lambda values: (values > 0).mean()),
    )
    print(label_summary.to_string(float_format=lambda value: f"{value:.4f}"))

    sample_level = frame.groupby(
        ["target_label", "fold", "sample_id"], as_index=False
    )["delta_target_probability"].mean()
    random_generator = np.random.default_rng(config.REVISION_RANDOM_SEED)
    sample_rows = []
    for label, label_frame in sample_level.groupby("target_label"):
        values = label_frame["delta_target_probability"].to_numpy()
        bootstrap_means = np.array([
            random_generator.choice(values, size=len(values), replace=True).mean()
            for _ in range(10000)
        ])
        try:
            p_value = wilcoxon(values, alternative="greater").pvalue
        except ValueError:
            p_value = 1.0
        fold_means = label_frame.groupby("fold")["delta_target_probability"].mean()
        sample_rows.append({
            "target_label": label,
            "samples": len(values),
            "mean_delta": values.mean(),
            "median_delta": np.median(values),
            "ci_lower": np.quantile(bootstrap_means, 0.025),
            "ci_upper": np.quantile(bootstrap_means, 0.975),
            "positive_sample_rate": (values > 0).mean(),
            "positive_folds": int((fold_means > 0).sum()),
            "wilcoxon_p": p_value,
        })
    sample_summary = pd.DataFrame(sample_rows)
    sample_summary["wilcoxon_q"] = benjamini_hochberg(
        sample_summary["wilcoxon_p"].to_numpy()
    )
    print("\nSample-level mean sensitivity with 95% bootstrap confidence intervals")
    print(sample_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    enrichment_rows = []
    for label, label_frame in frame.groupby("target_label"):
        threshold = label_frame["delta_target_probability"].quantile(0.8)
        sensitive = label_frame[label_frame["delta_target_probability"] >= threshold]
        for residue in sorted(label_frame["original_residue"].unique()):
            sensitive_residue = int((sensitive["original_residue"] == residue).sum())
            sensitive_other = len(sensitive) - sensitive_residue
            background_residue = int((label_frame["original_residue"] == residue).sum()) - sensitive_residue
            background_other = len(label_frame) - len(sensitive) - background_residue
            odds_ratio, p_value = fisher_exact([
                [sensitive_residue, sensitive_other],
                [background_residue, background_other],
            ])
            enrichment_rows.append({
                "target_label": label,
                "residue": residue,
                "sensitive_count": sensitive_residue,
                "background_count": background_residue,
                "odds_ratio": odds_ratio,
                "p_value": p_value,
                "mean_delta": label_frame.loc[
                    label_frame["original_residue"] == residue,
                    "delta_target_probability",
                ].mean(),
            })
    enrichment = pd.DataFrame(enrichment_rows)
    enrichment["q_value"] = enrichment.groupby("target_label")["p_value"].transform(
        lambda values: benjamini_hochberg(values.to_numpy())
    )
    enrichment["q_value_global"] = benjamini_hochberg(enrichment["p_value"].to_numpy())
    print("\nExploratory position-level residue enrichments among the most sensitive 20%")
    top_enrichment = enrichment.sort_values(
        ["target_label", "q_value", "odds_ratio"], ascending=[True, True, False]
    ).groupby("target_label").head(5)
    print(top_enrichment.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "Significant residue enrichments: "
        f"within-label FDR={int((enrichment['q_value'] < 0.05).sum())}, "
        f"global FDR={int((enrichment['q_value_global'] < 0.05).sum())}"
    )

    minimum_motif_samples = int(os.getenv("STRUCTAMP_MUTATION_MIN_MOTIF_SAMPLES", "5"))
    full_motifs = frame[frame["motif_3mer"].str.len() == 3]
    motif_per_sample = full_motifs.groupby(
        ["target_label", "motif_3mer", "sample_id"], as_index=False
    )["delta_target_probability"].mean()
    motif_summary = motif_per_sample.groupby(["target_label", "motif_3mer"]).agg(
        sample_count=("sample_id", "size"),
        mean_delta=("delta_target_probability", "mean"),
        median_delta=("delta_target_probability", "median"),
        max_delta=("delta_target_probability", "max"),
    ).reset_index()
    motif_summary = motif_summary[
        (motif_summary["sample_count"] >= minimum_motif_samples)
        & (motif_summary["median_delta"] > 0)
    ]
    motif_summary = motif_summary.sort_values(
        ["target_label", "mean_delta", "sample_count"], ascending=[True, False, False]
    ).groupby("target_label").head(5)
    print(
        "\nExploratory full 3-mers with positive median sensitivity supported by "
        f"at least {minimum_motif_samples} independent samples"
    )
    print(motif_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def run_mutational_sensitivity():
    config.set_random_seed()
    device = torch.device(config.DEVICE)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    tokenizer = config.get_tokenizer(config.SEQ_MODEL_NAME)
    samples_per_label_per_fold = int(os.getenv("STRUCTAMP_MUTATION_SAMPLES_PER_LABEL", "4"))
    inference_batch_size = int(os.getenv("STRUCTAMP_MUTATION_BATCH_SIZE", "64"))
    output_path = config.MODELS_DIR / os.getenv(
        "STRUCTAMP_MUTATION_OUTPUT",
        "sequence_mutational_sensitivity_correctness.csv",
    )
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if os.getenv("STRUCTAMP_MUTATION_SUMMARY_ONLY", "0") == "1":
        if not output_path.exists():
            raise FileNotFoundError(f"Mutation scan output not found: {output_path}")
        summarize_mutational_sensitivity(pd.read_csv(output_path, keep_default_na=False))
        return
    rows = []

    for fold in range(5):
        _, _, df_test, _ = get_partition_frames("homology", fold)
        prediction_path = config.MODELS_DIR / f"seq_only_homology_fold{fold}_test_results.csv"
        checkpoint_path = config.MODELS_DIR / f"seq_only_homology_fold{fold}.pth"
        predictions = pd.read_csv(prediction_path)
        selected_pairs = []
        for label_index, label in enumerate(config.LABEL_COLUMNS):
            has_multilabel = predictions["has_multilabel"].astype(str).str.lower().isin(
                ["1", "true"]
            )
            positive_candidates = predictions[
                (predictions["True_Binary"] == 1)
                & has_multilabel
                & (predictions[f"True_{label}"] == 1)
            ]
            correct = positive_candidates[
                (positive_candidates["Prob_Binary"] > 0.5)
                & (positive_candidates[f"Prob_{label}"] > 0.5)
            ]
            incorrect = positive_candidates[
                (positive_candidates["Prob_Binary"] <= 0.5)
                | (positive_candidates[f"Prob_{label}"] <= 0.5)
            ]
            pair_count = min(
                samples_per_label_per_fold,
                len(correct),
                len(incorrect),
            )
            if pair_count == 0:
                continue
            selected_correct = correct.sample(
                n=pair_count,
                random_state=config.REVISION_RANDOM_SEED + fold * 101 + label_index,
            )
            selected_incorrect = incorrect.sample(
                n=pair_count,
                random_state=(
                    config.REVISION_RANDOM_SEED + 5000 + fold * 101 + label_index
                ),
            )
            selected_pairs.extend(
                (sample_id, label, "correct")
                for sample_id in selected_correct["sample_id"]
            )
            selected_pairs.extend(
                (sample_id, label, "incorrect")
                for sample_id in selected_incorrect["sample_id"]
            )

        selected_by_sample = {}
        for sample_id, label, prediction_group in selected_pairs:
            selected_by_sample.setdefault(sample_id, set()).add(
                (label, prediction_group)
            )
        test_lookup = df_test.set_index("sample_id")

        model = SeqFusionModel(
            esm_model_name=config.SEQ_MODEL_NAME,
            num_labels=config.NUM_LABELS,
        ).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()

        for sample_id in tqdm(sorted(selected_by_sample), desc=f"Mutation scan fold {fold}"):
            sample = test_lookup.loc[sample_id]
            sequence = str(sample["Sequence"]).upper()
            mutants = []
            mutations = []
            for position, original_residue in enumerate(sequence):
                mutated_residue = "G" if original_residue == "A" else "A"
                mutant = sequence[:position] + mutated_residue + sequence[position + 1:]
                mutants.append(mutant)
                mutations.append((position, original_residue, mutated_residue))

            binary_prob, multilabel_prob = predict_sequence_batch(
                model, tokenizer, [sequence, *mutants], device, inference_batch_size
            )
            baseline_binary = float(binary_prob[0])
            baseline_multilabel = multilabel_prob[0]
            for target_label, prediction_group in sorted(
                selected_by_sample[sample_id]
            ):
                label_index = config.LABEL_COLUMNS.index(target_label)
                baseline_target = float(baseline_multilabel[label_index])
                for mutant_index, (position, original_residue, mutated_residue) in enumerate(mutations, start=1):
                    motif_start = max(0, position - 1)
                    motif_end = min(len(sequence), position + 2)
                    rows.append({
                        "fold": fold,
                        "sample_id": sample_id,
                        "target_label": target_label,
                        "prediction_group": prediction_group,
                        "sequence_length": len(sequence),
                        "position_1based": position + 1,
                        "original_residue": original_residue,
                        "mutated_residue": mutated_residue,
                        "motif_3mer": sequence[motif_start:motif_end],
                        "pLDDT": float(sample["pLDDT"]),
                        "baseline_binary_probability": baseline_binary,
                        "mutant_binary_probability": float(binary_prob[mutant_index]),
                        "delta_binary_probability": baseline_binary - float(binary_prob[mutant_index]),
                        "baseline_target_probability": baseline_target,
                        "mutant_target_probability": float(multilabel_prob[mutant_index, label_index]),
                        "delta_target_probability": baseline_target - float(multilabel_prob[mutant_index, label_index]),
                    })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    print(f"Saved {len(result)} mutation rows to {output_path}")
    print(f"Unique samples: {result['sample_id'].nunique()} | label-sample pairs: {result[['sample_id', 'target_label']].drop_duplicates().shape[0]}")
    summarize_mutational_sensitivity(result)


if __name__ == "__main__":
    if os.getenv("STRUCTAMP_MUTATION_SCAN", "0") == "1":
        run_mutational_sensitivity()
    else:
        main()
