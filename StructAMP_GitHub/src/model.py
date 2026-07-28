import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool
from transformers import EsmModel

import config
from gvp import GVP, GVPConvLayer, LayerNorm


class EsmAxPGDLAdapted(nn.Module):
    """Controlled ESM2 + ESMFold graph-attention comparison baseline."""

    def __init__(self, esm_model_name, num_labels=config.NUM_LABELS):
        super().__init__()
        self.num_labels = num_labels
        self.esm2 = EsmModel.from_pretrained(
            esm_model_name, add_pooling_layer=False
        )
        esm_dim = self.esm2.config.hidden_size
        hidden_dim = 256
        self.node_projection = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.gat_layers = nn.ModuleList([
            GATv2Conv(
                hidden_dim,
                hidden_dim // 4,
                heads=4,
                concat=True,
                dropout=0.1,
                add_self_loops=True,
            )
            for _ in range(3)
        ])
        self.gat_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(3)
        ])
        readout_dim = hidden_dim * 2
        self.binary_head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Dropout(0.3),
            nn.Linear(readout_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
        )
        self.multilabel_head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Dropout(0.3),
            nn.Linear(readout_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_labels),
        )
        for parameter in self.esm2.parameters():
            parameter.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.esm2.eval()
        return self

    def forward(self, input_ids, attention_mask, graph_data, phys_feats=None):
        with torch.no_grad():
            token_embeddings = self.esm2(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state

        node_counts = torch.bincount(
            graph_data.batch, minlength=input_ids.shape[0]
        ).tolist()
        node_embeddings = []
        for sample_index, node_count in enumerate(node_counts):
            node_embeddings.append(
                token_embeddings[sample_index, 1:1 + int(node_count)]
            )
        x = self.node_projection(torch.cat(node_embeddings, dim=0))
        for layer, norm in zip(self.gat_layers, self.gat_norms):
            update = F.elu(layer(x, graph_data.edge_index))
            x = norm(x + update)
        graph_embedding = torch.cat([
            global_mean_pool(x, graph_data.batch),
            global_max_pool(x, graph_data.batch),
        ], dim=-1)
        return {
            "binary": self.binary_head(graph_embedding),
            "multilabel": self.multilabel_head(graph_embedding),
        }


class PhysChemMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.shortcut = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
        )

    def forward(self, x):
        return self.net(x), self.shortcut(x)


class CrossModalAttention(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.last_attention_weights = None

    def forward(self, seq, struct, phys):
        x = torch.stack([seq, struct, phys], dim=1)
        attn_out, attn_weights = self.attn(
            x, x, x, need_weights=True, average_attn_weights=False
        )
        self.last_attention_weights = attn_weights.detach()
        x = self.norm(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x.reshape(x.size(0), -1)


class ConcatModalFusion(nn.Module):
    """Dimension-matched ablation that removes learned cross-modal interaction."""

    def __init__(self):
        super().__init__()
        self.last_attention_weights = None

    def forward(self, seq, struct, phys):
        return torch.cat([seq, struct, phys], dim=-1)


class LabelWiseAttention(nn.Module):
    def __init__(self, feature_dim, num_labels):
        super().__init__()
        self.label_queries = nn.Parameter(torch.empty(num_labels, feature_dim))
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        nn.init.xavier_uniform_(self.label_queries)
        self.scale = feature_dim ** -0.5

    def forward(self, x):
        x = x.permute(0, 2, 1)
        batch_size = x.size(0)
        queries = self.query_proj(self.label_queries).unsqueeze(0).expand(batch_size, -1, -1)
        keys = self.key_proj(x)
        values = self.value_proj(x)
        attention = F.softmax(torch.matmul(queries, keys.transpose(-2, -1)) * self.scale, dim=-1)
        return self.out_proj(torch.matmul(attention, values))


class MultiKernelCNN(nn.Module):
    def __init__(self, in_dim, out_dim, kernels=(3, 5, 7)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_dim, out_dim, kernel_size=kernel, padding=kernel // 2),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
            )
            for kernel in kernels
        ])
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        return self.dropout(torch.cat([conv(x) for conv in self.convs], dim=1))


class StructAMPE2E_Opt(nn.Module):
    """Residual cross-modal fusion over a fold-matched sequence baseline."""

    def __init__(self, esm_model_name=config.SEQ_MODEL_NAME, num_labels=config.NUM_LABELS):
        super().__init__()
        self.num_labels = num_labels

        print(f"Loading ESM2: {esm_model_name}...")
        self.esm2 = EsmModel.from_pretrained(esm_model_name, add_pooling_layer=False)
        esm_dim = self.esm2.config.hidden_size
        base_cnn_dim = config.CNN_CHANNEL_DIM
        cnn_out_dim = base_cnn_dim * 3

        # Names and shapes match SeqFusionModel checkpoints exactly.
        self.local_cnn = MultiKernelCNN(esm_dim, base_cnn_dim)
        self.lwa = LabelWiseAttention(cnn_out_dim, num_labels)
        self.binary_head = nn.Sequential(
            nn.Linear(cnn_out_dim, cnn_out_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(cnn_out_dim // 2, 2),
        )
        self.multilabel_fc = nn.Sequential(
            nn.Linear(cnn_out_dim * 2, cnn_out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cnn_out_dim, 1),
        )

        self.seq_global_proj = nn.Sequential(nn.Linear(cnn_out_dim, 256), nn.ReLU())
        self.seq_label_proj = nn.Sequential(nn.Linear(cnn_out_dim, 256), nn.ReLU())

        self.gvp_embed = GVP(
            (config.GRAPH_NODE_SCALAR_DIM, config.GRAPH_NODE_VECTOR_DIM),
            (128, 16),
            activations=(None, None),
        )
        self.edge_embed = nn.Sequential(
            nn.Linear(config.NUM_RELATIONS + 50, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.gvp_layers = nn.ModuleList([
            GVPConvLayer(
                (128, 16), (32, 0), activations=(nn.ReLU(), None), vector_gate=True
            )
            for _ in range(config.GVP_NUM_LAYERS)
        ])
        self.gvp_norm = nn.ModuleList([
            LayerNorm((128, 16)) for _ in range(config.GVP_NUM_LAYERS)
        ])
        self.struct_proj = nn.Sequential(nn.Linear(128, 256), nn.ReLU())

        self.phys_encoder = PhysChemMLP(config.EXPLICIT_FEATURE_DIM, 256)
        disable_cross_attention = os.getenv(
            "STRUCTAMP_DISABLE_CROSS_MODAL_ATTENTION", "0"
        ) == "1"
        fusion_factory = ConcatModalFusion if disable_cross_attention else CrossModalAttention
        self.binary_fusion = fusion_factory() if disable_cross_attention else fusion_factory(256)
        self.multilabel_fusion = fusion_factory() if disable_cross_attention else fusion_factory(256)
        self.cross_modal_attention_enabled = not disable_cross_attention
        self.structure_perturbation = os.getenv(
            "STRUCTAMP_STRUCTURE_PERTURBATION", "none"
        ).strip().lower()

        final_dim = 768 + 128
        self.binary_delta_head = nn.Sequential(
            nn.Linear(final_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 2),
        )
        self.multilabel_delta_head = nn.Sequential(
            nn.Linear(final_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

        # The model starts as the sequence baseline and learns only corrections.
        nn.init.zeros_(self.binary_delta_head[-1].weight)
        nn.init.zeros_(self.binary_delta_head[-1].bias)
        nn.init.zeros_(self.multilabel_delta_head[-1].weight)
        nn.init.zeros_(self.multilabel_delta_head[-1].bias)

    def freeze_sequence_baseline(self):
        modules = [self.esm2, self.local_cnn, self.lwa, self.binary_head, self.multilabel_fc]
        for module in modules:
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in [self.esm2, self.local_cnn, self.lwa, self.binary_head, self.multilabel_fc]:
                module.eval()
        return self

    def forward(self, input_ids, attention_mask, graph_data, phys_feats):
        with torch.no_grad():
            token_emb = self.esm2(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            cnn_feat = self.local_cnn(token_emb.permute(0, 2, 1))
            cnn_feat = torch.nan_to_num(cnn_feat, nan=0.0)
            global_seq = torch.max(cnn_feat, dim=2).values
            label_seq = self.lwa(cnn_feat)
            sequence_binary = self.binary_head(global_seq)
            expanded_global = global_seq.unsqueeze(1).expand(-1, self.num_labels, -1)
            sequence_multilabel = self.multilabel_fc(
                torch.cat([label_seq, expanded_global], dim=-1)
            ).squeeze(-1)

        seq_feat = self.seq_global_proj(global_seq)
        seq_label_feat = self.seq_label_proj(label_seq)

        node_v = graph_data.node_v
        edge_index = graph_data.edge_index
        edge_attr = graph_data.edge_attr
        if self.structure_perturbation.startswith("vector_noise_"):
            noise_std = float(self.structure_perturbation.rsplit("_", 1)[-1])
            node_v = node_v + torch.randn_like(node_v) * noise_std
        elif self.structure_perturbation.startswith("edge_drop_"):
            drop_fraction = float(self.structure_perturbation.rsplit("_", 1)[-1])
            keep_mask = torch.rand(edge_index.shape[1], device=edge_index.device) >= drop_fraction
            if not keep_mask.any():
                keep_mask[0] = True
            edge_index = edge_index[:, keep_mask]
            edge_attr = edge_attr[keep_mask]

        h_v = self.gvp_embed((graph_data.node_s, node_v))
        edge_scalar = self.edge_embed(edge_attr)
        h_e = (
            edge_scalar,
            torch.zeros(
                edge_scalar.shape[0], 0, 3, device=input_ids.device
            ),
        )
        for layer, norm in zip(self.gvp_layers, self.gvp_norm):
            h_v = norm(layer(h_v, edge_index, h_e))
        struct_feat = self.struct_proj(global_max_pool(h_v[0], graph_data.batch))
        if self.structure_perturbation == "missing":
            struct_feat = torch.zeros_like(struct_feat)

        phys_deep, phys_wide = self.phys_encoder(phys_feats)
        if self.training:
            if torch.rand(1).item() < 0.1:
                struct_feat = torch.zeros_like(struct_feat)
            if torch.rand(1).item() < 0.1:
                phys_deep = torch.zeros_like(phys_deep)

        binary_fused = self.binary_fusion(seq_feat, struct_feat, phys_deep)
        binary_delta = self.binary_delta_head(torch.cat([binary_fused, phys_wide], dim=1))

        batch_size = input_ids.size(0)
        struct_by_label = struct_feat.unsqueeze(1).expand(-1, self.num_labels, -1)
        phys_by_label = phys_deep.unsqueeze(1).expand(-1, self.num_labels, -1)
        multilabel_fused = self.multilabel_fusion(
            seq_label_feat.reshape(batch_size * self.num_labels, -1),
            struct_by_label.reshape(batch_size * self.num_labels, -1),
            phys_by_label.reshape(batch_size * self.num_labels, -1),
        )
        wide_by_label = phys_wide.unsqueeze(1).expand(-1, self.num_labels, -1)
        multilabel_delta = self.multilabel_delta_head(
            torch.cat([
                multilabel_fused,
                wide_by_label.reshape(batch_size * self.num_labels, -1),
            ], dim=1)
        ).reshape(batch_size, self.num_labels)

        return {
            "binary": sequence_binary + binary_delta,
            "multilabel": sequence_multilabel + multilabel_delta,
        }
