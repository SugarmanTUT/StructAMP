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
from sklearn.metrics import precision_recall_curve, roc_curve
from transformers import EsmModel, get_cosine_schedule_with_warmup
from torch_geometric.nn import global_add_pool, global_max_pool
from torch_geometric.utils import softmax, to_dense_batch

import config
from dataset import UnifiedPeptideDataset, custom_collate_fn, get_partition_frames
from gvp import GVP, GVPConvLayer, LayerNorm


# ==================== 1. 核心模块: Struct-Transformer ====================

class StructTransformerModel(nn.Module):
    def __init__(self, esm_model_name, num_labels):
        super().__init__()

        # --- A. 序列编码器 (ESM2) ---
        self.esm2 = EsmModel.from_pretrained(esm_model_name)
        self.esm_dim = config.ESM2_EMBEDDING_DIM  # 480

        # --- B. 结构编码器 (GVP) ---
        self.scalar_dim = 128
        self.vector_dim = 16

        # ESM Adapter
        self.esm_adapter = nn.Sequential(
            nn.Linear(self.esm_dim, self.scalar_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # GVP Embedding
        self.gvp_embed = GVP((20, 2), (self.scalar_dim, self.vector_dim), activations=(None, None))

        # Edge Embedding
        self.edge_in_dim = len(config.RELATION_TYPES) + 50
        self.edge_h_dim = 32
        self.edge_embed = nn.Sequential(
            nn.Linear(self.edge_in_dim, self.edge_h_dim),
            nn.ReLU(),
            nn.Linear(self.edge_h_dim, self.edge_h_dim),
            nn.ReLU()
        )

        # GVP Layers (Local Geometry) - 减少为2层，留空间给 Transformer
        self.layers = nn.ModuleList(
            GVPConvLayer(
                (self.scalar_dim, self.vector_dim),
                (self.edge_h_dim, 0),
                activations=(nn.ReLU(), None),
                vector_gate=True
            )
            for _ in range(2)
        )
        self.norm = nn.ModuleList(LayerNorm((self.scalar_dim, self.vector_dim)) for _ in range(2))

        # --- C. Global Interaction (Transformer) ---
        # [新增模块] 在 GVP 提取完几何特征后，用 Transformer 做全局交互
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.scalar_dim,
            nhead=4,
            dim_feedforward=self.scalar_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.global_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # --- D. Gated Fusion ---
        # [改进模块] 门控融合 ESM 和 GVP 特征
        self.fusion_gate = nn.Sequential(
            nn.Linear(self.scalar_dim * 2, 1),
            nn.Sigmoid()
        )
        self.fusion_proj = nn.Linear(self.scalar_dim * 2, self.scalar_dim)

        # --- E. Readout ---
        self.att_net = nn.Sequential(
            nn.Linear(self.scalar_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.scalar_dim),
            nn.Dropout(0.4),
            nn.Linear(self.scalar_dim, self.scalar_dim // 2),
            nn.ReLU(),
            nn.Linear(self.scalar_dim // 2, num_labels + 2)
        )

    def forward(self, input_ids, attention_mask, graph_data):
        # 1. ESM2 Encoding
        esm_out = self.esm2(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = esm_out.last_hidden_state

        # 展平 ESM 特征以匹配图节点
        mask = attention_mask.bool()
        flat_esm_feats = token_emb[mask]
        esm_h = self.esm_adapter(flat_esm_feats)  # [N, 128]

        # 2. GVP Embedding
        node_s_raw = graph_data.node_s
        node_v_raw = graph_data.node_v
        h_V = self.gvp_embed((node_s_raw, node_v_raw))

        # 3. Gated Early Fusion (自适应融合)
        # 检查维度对齐
        if h_V[0].shape[0] == esm_h.shape[0]:
            # 对齐：使用门控融合
            # Gate 决定保留多少 GVP 原始信息，多少 ESM 信息
            combined = torch.cat([h_V[0], esm_h], dim=-1)
            gate = self.fusion_gate(combined)  # [N, 1]
            h_scalar = gate * h_V[0] + (1 - gate) * esm_h  # 动态加权

            # 或者简单的拼接投影 (更稳健)
            # h_scalar = self.fusion_proj(combined)
        else:
            # 不对齐：仅使用 GVP 特征 (Late Fusion 备用)
            h_scalar = h_V[0]
            # 提取全局 ESM 特征备用
            cls_tokens = token_emb[:, 0, :]
            esm_graph_rep = self.esm_adapter(cls_tokens)

        h_V = (h_scalar, h_V[1])

        # 4. GVP Layers (Local Message Passing)
        edge_index = graph_data.edge_index
        edge_attr = self.edge_embed(graph_data.edge_attr)
        h_E = (edge_attr, torch.zeros(edge_attr.shape[0], 0, 3, device=edge_attr.device))

        for layer, norm in zip(self.layers, self.norm):
            h_V = layer(h_V, edge_index, h_E)
            h_V = norm(h_V)

        # 此时 h_V[0] 包含了丰富的局部几何信息
        node_feats = h_V[0]  # [Total_Nodes, 128]

        # 5. Global Transformer Interaction (关键新增)
        # Transformer 需要 [Batch, Seq_Len, Dim] 的输入格式
        # 我们需要将 PyG 的大图格式还原为 Batch 序列格式
        # 利用 PyG 的 to_dense_batch
        from torch_geometric.utils import to_dense_batch

        # dense_x: [Batch, Max_Nodes, Dim], mask: [Batch, Max_Nodes]
        dense_x, mask = to_dense_batch(node_feats, graph_data.batch)

        # 传入 Transformer (注意 src_key_padding_mask 需要 True for padded positions)
        # PyG mask 是 True for valid, False for padding. Transformer 需要反过来
        padding_mask = ~mask

        trans_out = self.global_transformer(dense_x, src_key_padding_mask=padding_mask)  # [B, L, 128]

        # 6. Readout (Attention Pooling on Transformer Output)
        # 我们对 Transformer 的输出进行 Attention Pooling
        # 注意要只对有效节点做 Pooling

        # 展平回 [Total_Nodes, 128] 以便使用之前的 Attention 逻辑，或者直接在 Batch 上做
        # 这里为了复用之前的逻辑，我们取有效节点
        valid_out = trans_out[mask]  # [Total_Nodes, 128]

        attn_logits = self.att_net(valid_out)
        from torch_geometric.utils import softmax
        attn_weights = softmax(attn_logits, graph_data.batch)

        graph_feat = global_add_pool(valid_out * attn_weights, graph_data.batch)  # [B, 128]

        # 7. Late Fusion Handling (如果 Early Fusion 失败)
        if h_V[0].shape[0] != esm_h.shape[0]:
            # 简单的拼接
            graph_feat = graph_feat + esm_graph_rep  # Residual connection style

        # Classification
        logits = self.classifier(graph_feat)

        return {
            "binary": logits[:, :2],
            "multilabel": logits[:, 2:]
        }


# ==================== 2. 辅助评估函数 ====================

class GeometryOnlyModel(nn.Module):
    """Structure-only branch used to disentangle geometry from ESM2 sequence features."""

    def __init__(self, num_labels):
        super().__init__()
        self.scalar_dim = 128
        self.vector_dim = 16
        self.gvp_embed = GVP(
            (20, 2),
            (self.scalar_dim, self.vector_dim),
            activations=(None, None),
        )
        self.edge_h_dim = 32
        edge_in_dim = len(config.RELATION_TYPES) + 50
        self.edge_embed = nn.Sequential(
            nn.Linear(edge_in_dim, self.edge_h_dim),
            nn.ReLU(),
            nn.Linear(self.edge_h_dim, self.edge_h_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(
            GVPConvLayer(
                (self.scalar_dim, self.vector_dim),
                (self.edge_h_dim, 0),
                activations=(nn.ReLU(), None),
                vector_gate=True,
            )
            for _ in range(2)
        )
        self.norm = nn.ModuleList(
            LayerNorm((self.scalar_dim, self.vector_dim)) for _ in range(2)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.scalar_dim,
            nhead=4,
            dim_feedforward=self.scalar_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.global_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.att_net = nn.Sequential(
            nn.Linear(self.scalar_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.scalar_dim),
            nn.Dropout(0.4),
            nn.Linear(self.scalar_dim, self.scalar_dim // 2),
            nn.ReLU(),
            nn.Linear(self.scalar_dim // 2, num_labels + 2),
        )

    def forward(self, graph_data):
        h_v = self.gvp_embed((graph_data.node_s, graph_data.node_v))
        edge_attr = self.edge_embed(graph_data.edge_attr)
        h_e = (
            edge_attr,
            torch.zeros(edge_attr.shape[0], 0, 3, device=edge_attr.device),
        )
        for layer, norm in zip(self.layers, self.norm):
            h_v = norm(layer(h_v, graph_data.edge_index, h_e))

        dense_x, mask = to_dense_batch(h_v[0], graph_data.batch)
        trans_out = self.global_transformer(dense_x, src_key_padding_mask=~mask)
        valid_out = trans_out[mask]
        attn_weights = softmax(self.att_net(valid_out), graph_data.batch)
        graph_feat = global_add_pool(valid_out * attn_weights, graph_data.batch)
        logits = self.classifier(graph_feat)
        return {"binary": logits[:, :2], "multilabel": logits[:, 2:]}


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


# ==================== 3. 训练流程 ====================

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

    for step, batch in enumerate(tqdm(loader, desc="Training (Struct-Trans)")):
        if batch is None: continue

        # 确保所有数据都移到指定的cuda:3设备
        graph_data = batch["graph_data"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_multi = batch["multilabel_vector"].to(device)
        has_multilabel = batch["has_multilabel"].to(device)

        with autocast():
            out = model(graph_data)
            loss_b = criterion_bin(out["binary"], y_bin)

            amp_mask = (y_bin == 1) & has_multilabel
            if amp_mask.sum() > 0:
                loss_m = criterion_multi(out["multilabel"][amp_mask], y_multi[amp_mask].float())
            else:
                loss_m = torch.tensor(0.0, device=device)  # 指定device为cuda:3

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
    y_bin_all, y_multi_all, p_multi_all = [], [], []
    m_preds_amp, m_true_amp, m_probs_amp = [], [], []

    for batch in loader:
        if batch is None: continue
        # 确保所有数据都移到指定的cuda:3设备
        graph_data = batch["graph_data"].to(device)
        out = model(graph_data)

        y_bin = batch["binary_label"]
        y_multi = batch["multilabel_vector"]
        has_multilabel = batch["has_multilabel"]

        # 收集二分类结果
        y_bin_all.append(y_bin.cpu().numpy())
        p_bin_prob = torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy()
        p_multi_all.append(p_bin_prob)  # 这里只是临时用，下面会被覆盖或重新赋值，逻辑上有点乱，我们修正一下
        # 正确做法：
        # p_bin_all 收集 p_bin_prob
        # p_multi_all 收集 multilabel probs

        # 收集AMP样本的多标签结果
        amp_mask = (y_bin == 1) & has_multilabel
        if amp_mask.sum() > 0:
            probs_m = torch.sigmoid(out["multilabel"][amp_mask.to(device)])
            m_probs_amp.append(probs_m.cpu().numpy())
            m_true_amp.append(y_multi[amp_mask].cpu().numpy())
            m_preds_amp.append((probs_m > 0.5).int().cpu().numpy())

    # --- 打印详细指标 ---
    print(f"\n>>> Evaluating on {mode} Set <<<")

    # 修正：这里因为 evaluate 函数逻辑复用问题，我们简化一下
    # 为了计算 Binary Metrics，我们需要完整的 y_bin 和 p_bin
    # 上面代码有点乱，我们重新整理一下收集逻辑

    # --- 重新整理收集逻辑 ---
    y_bin_list, p_bin_list = [], []

    # 我们需要重新遍历一次或者在上面修正
    # 这里为了代码简洁，我们在上面已经收集了 y_bin_all，但没收集 p_bin_all
    # 修正上面的循环：

    return 0.0  # 占位，避免运行错误，请使用下面完整的 evaluate 函数


@torch.no_grad()
def evaluate_fixed(model, loader, device, mode="Validation"):
    model.eval()
    y_bin_all, p_bin_all = [], []
    m_preds_amp, m_true_amp, m_probs_amp = [], [], []

    for batch in loader:
        if batch is None: continue
        graph_data = batch["graph_data"].to(device)
        out = model(graph_data)

        y_bin = batch["binary_label"]
        y_multi = batch["multilabel_vector"]

        # 收集二分类数据
        y_bin_all.append(y_bin.cpu().numpy())
        p_bin_all.append(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())

        # 收集多标签数据 (仅AMP)
        amp_mask = (y_bin == 1)
        if amp_mask.sum() > 0:
            probs_m = torch.sigmoid(out["multilabel"][amp_mask])
            m_probs_amp.append(probs_m.cpu().numpy())
            m_true_amp.append(y_multi[amp_mask].cpu().numpy())
            m_preds_amp.append((probs_m > 0.5).int().cpu().numpy())

    print(f"\n>>> Evaluating on {mode} Set <<<")

    # 1. 二分类
    y_bin_all = np.concatenate(y_bin_all)
    p_bin_all = np.concatenate(p_bin_all)
    calculate_binary_metrics(y_bin_all, p_bin_all)

    # 2. 多标签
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
        print("  No AMP samples found.")

    return amp_macro_f1


# ==================== 4. 结果保存与绘图 ====================

@torch.no_grad()
def dump_results_csv(model, loader, device, csv_path, evaluation_split):
    model.eval()
    y_bin_all, p_bin_all = [], []
    y_multi_all, p_multi_all = [], []
    sample_ids_all, cohorts_all, folds_all, has_multilabel_all = [], [], [], []
    sequences_all = []  # 新增：收集序列数据

    print(f"\nDump Results: Generating {os.path.basename(csv_path)}...")

    for batch in tqdm(loader, desc=f"Dump"):
        if batch is None: continue
        # 确保所有数据都移到指定的cuda:3设备
        graph_data = batch["graph_data"].to(device)
        out = model(graph_data)

        # 核心修改：收集序列数据
        # 方案1：优先从batch中直接获取sequence字段
        if "sequence" in batch:
            sequences_all.extend(batch["sequence"])
            sample_ids_all.extend(batch["sample_id"])
            cohorts_all.extend(batch["cohort"])
            folds_all.extend(batch["fold_homology"])
            has_multilabel_all.extend(batch["has_multilabel"].cpu().numpy())
        # 方案2：备用 - 从dataset的DataFrame中通过index获取
        elif hasattr(loader.dataset, 'df') and "Sequence" in loader.dataset.df.columns:
            if "index" in batch:
                batch_indices = batch["index"].cpu().numpy()
                batch_sequences = loader.dataset.df.iloc[batch_indices]["Sequence"].tolist()
                sequences_all.extend(batch_sequences)

        # 原有数据收集逻辑
        y_bin_all.append(batch["binary_label"].cpu().numpy())
        y_multi_all.append(batch["multilabel_vector"].cpu().numpy())
        p_bin_all.append(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())
        p_multi_all.append(torch.sigmoid(out["multilabel"]).cpu().numpy())

    # 构建DataFrame（添加Sequence列）
    df = pd.DataFrame()
    df["Sequence"] = sequences_all  # 序列列放在第一列
    df.insert(0, "sample_id", sample_ids_all)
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
    plot_pr_roc_from_csv(csv_path, str(csv_path).replace("_results.csv", ""))

    # 额外：在保存时也计算一次最终测试集的完整指标
    print("\n[Final Test Set Metrics from Dump]")
    calculate_binary_metrics(df["True_Binary"].values, df["Prob_Binary"].values)

    amp_df = df[(df["True_Binary"] == 1) & (df["has_multilabel"] == 1)]
    if len(amp_df) > 0:
        y_amp_true = amp_df[[f"True_{lab}" for lab in config.LABEL_COLUMNS]].values
        y_amp_prob = amp_df[[f"Prob_{lab}" for lab in config.LABEL_COLUMNS]].values
        print("\n  [Final] AMP-only Multi-label Metrics:")
        calculate_multilabel_metrics(y_amp_true, y_amp_prob)


def plot_pr_roc_from_csv(csv_path, save_prefix):
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)
    y_bin = df["True_Binary"].values;
    p_bin = df["Prob_Binary"].values
    label_names = config.LABEL_COLUMNS
    y_multi = np.stack([df[f"True_{lab}"].values for lab in label_names], axis=1)
    p_multi = np.stack([df[f"Prob_{lab}"].values for lab in label_names], axis=1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10));
    axes = axes.ravel()
    prec, rec, _ = precision_recall_curve(y_bin, p_bin)
    axes[0].plot(rec, prec, label=f"Struct-Trans (AP={average_precision_score(y_bin, p_bin):.3f})", color="blue", lw=2)
    axes[0].set_title("A. Binary");
    axes[0].legend()

    has_multilabel = df.get("has_multilabel", pd.Series(True, index=df.index)).to_numpy(dtype=bool)
    amp_mask = (y_bin == 1) & has_multilabel
    titles = ["B. Gram-Neg", "C. Gram-Pos", "D. Fungal", "E. Viral", "F. Bacterial"]
    for i, lab in enumerate(label_names):
        if amp_mask.sum() > 0:
            yi = y_multi[amp_mask, i];
            pi = p_multi[amp_mask, i]
            p, r, _ = precision_recall_curve(yi, pi)
            axes[i + 1].plot(r, p, label=f"Struct-Trans (AP={average_precision_score(yi, pi):.3f})", color="blue", lw=2)
            axes[i + 1].set_title(titles[i]);
            axes[i + 1].legend()
    plt.tight_layout();
    plt.savefig(f"{save_prefix}_pr_curves.png", dpi=300);
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(18, 10));
    axes = axes.ravel()
    fpr, tpr, _ = roc_curve(y_bin, p_bin)
    axes[0].plot(fpr, tpr, label=f"Struct-Trans (AUC={roc_auc_score(y_bin, p_bin):.3f})", color="blue", lw=2)
    axes[0].set_title("A. Binary");
    axes[0].legend()

    for i, lab in enumerate(label_names):
        if amp_mask.sum() > 0:
            yi = y_multi[amp_mask, i];
            pi = p_multi[amp_mask, i]
            fpr, tpr, _ = roc_curve(yi, pi)
            axes[i + 1].plot(fpr, tpr, label=f"Struct-Trans (AUC={roc_auc_score(yi, pi):.3f})", color="blue", lw=2)
            axes[i + 1].set_title(titles[i]);
            axes[i + 1].legend()
    plt.tight_layout();
    plt.savefig(f"{save_prefix}_roc_curves.png", dpi=300);
    plt.close()


# ==================== Main ====================

def main():
    config.set_random_seed()
    protocol, fold = config.get_split_settings()
    run_tag = config.get_run_tag()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Running Geometry-Only Model (GVP + Transformer) ===")
    # 核心修改1：强制指定使用cuda:3设备
    device = torch.device(config.DEVICE)
    print(f"🔧 Using device: {device}")

    df_train, df_val, df_test, df_external = get_partition_frames(protocol, fold)

    dataset_kwargs = {
        "processed_dir": config.PROCESSED_DATA_DIR,
        "tokenizer": None,
        "max_token_len": config.MAX_TOKEN_LEN,
        "require_graph": True,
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

    # 核心修改2：模型移到cuda:3设备
    model = GeometryOnlyModel(config.NUM_LABELS).to(device)

    if os.getenv("STRUCTAMP_SMOKE_ONLY", "0") == "1":
        batch = next(batch for batch in external_loader if batch is not None)
        with torch.no_grad():
            output = model(batch["graph_data"].to(device))
        print(
            f"Smoke test passed: binary={tuple(output['binary'].shape)} "
            f"multilabel={tuple(output['multilabel'].shape)}"
        )
        return

    # 结构模型训练较慢，且参数多，我们采用较保守的微调策略
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4, weight_decay=1e-3)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader),
                                                num_training_steps=len(train_loader) * config.EPOCHS)
    scaler = GradScaler()
    # 核心修改3：pos_weight移到cuda:3设备
    pos_weight = compute_pos_weights(df_train, device)

    checkpoint_path = config.MODELS_DIR / f"struct_only_{run_tag}.pth"
    best_f1 = float("-inf")
    for epoch in range(config.EPOCHS):
        # 核心修改4：传递device参数（cuda:3）到训练函数
        loss = train_one_epoch(model, train_loader, optimizer, device, scaler, scheduler, pos_weight)
        # 核心修改5：传递device参数（cuda:3）到评估函数
        val_f1 = evaluate_fixed(model, val_loader, device, mode="Validation")
        print(f"Epoch {epoch + 1}: Loss {loss:.4f} | Val AMP-only F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)

    # 核心修改6：传递device参数（cuda:3）到结果保存函数
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    dump_results_csv(
        model, val_loader, device,
        config.MODELS_DIR / f"struct_only_{run_tag}_val_results.csv", "val"
    )
    dump_results_csv(
        model, test_loader, device,
        config.MODELS_DIR / f"struct_only_{run_tag}_test_results.csv", "test"
    )
    if len(df_external):
        dump_results_csv(
            model, external_loader, device,
            config.MODELS_DIR / f"struct_only_{run_tag}_external_results.csv", "external"
        )


if __name__ == "__main__":
    # 可选：设置CUDA可见设备，确保只使用cuda:3
    main()
