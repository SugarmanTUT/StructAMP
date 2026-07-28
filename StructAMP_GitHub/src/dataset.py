import os
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from tqdm import tqdm

from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Polypeptide import standard_aa_names
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import config

# --- 全局常量 ---
STANDARD_AA_3_LETTERS = set(standard_aa_names)
AA_TO_INDEX = {aa: i for i, aa in enumerate(sorted(list(STANDARD_AA_3_LETTERS)))}
NUM_AMINO_ACIDS = len(AA_TO_INDEX)
SS_COLUMNS = ['ss_helix_frac', 'ss_beta_frac', 'ss_coil_frac']
AA_LIST = "ACDEFGHIKLMNPQRSTVWY"

POSITIVE_RESIDUES = {"ARG", "LYS", "HIS"}
NEGATIVE_RESIDUES = {"ASP", "GLU"}
HYDROPHOBIC_RESIDUES = {
    "ALA", "VAL", "LEU", "ILE",
    "MET", "PHE", "TRP", "PRO"
}

# Maximum residue solvent-accessible areas (Angstrom^2), used to convert
# Shrake-Rupley residue SASA into a clipped relative exposure value.
MAX_RESIDUE_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0,
    "CYS": 167.0, "GLN": 225.0, "GLU": 223.0, "GLY": 104.0,
    "HIS": 224.0, "ILE": 197.0, "LEU": 201.0, "LYS": 236.0,
    "MET": 224.0, "PHE": 240.0, "PRO": 159.0, "SER": 155.0,
    "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
KYTE_DOOLITTLE = {
    "ALA": 1.8, "ARG": -4.5, "ASN": -3.5, "ASP": -3.5,
    "CYS": 2.5, "GLN": -3.5, "GLU": -3.5, "GLY": -0.4,
    "HIS": -3.2, "ILE": 4.5, "LEU": 3.8, "LYS": -3.9,
    "MET": 1.9, "PHE": 2.8, "PRO": -1.6, "SER": -0.8,
    "THR": -0.7, "TRP": -0.9, "TYR": -1.3, "VAL": 4.2,
}

# --- 显式特征：DPC + PAAC ---
AA_TO_IDX_20 = {aa: i for i, aa in enumerate(AA_LIST)}

def dpc_400(seq: str):
    seq = seq.upper()
    if len(seq) < 2:
        return np.zeros(400, dtype=np.float32)
    counts = np.zeros((20, 20), dtype=np.float32)
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        if a in AA_TO_IDX_20 and b in AA_TO_IDX_20:
            counts[AA_TO_IDX_20[a], AA_TO_IDX_20[b]] += 1
    counts /= (len(seq) - 1)
    return counts.flatten()

def paac_30(seq: str, lam: int = 10):
    seq = seq.upper()
    L = len(seq)
    if L == 0:
        return np.zeros(30, dtype=np.float32)
    aac = np.zeros(20, dtype=np.float32)
    aa_vals = []
    for aa in seq:
        idx = AA_TO_IDX_20.get(aa, None)
        if idx is not None:
            aac[idx] += 1
            aa_vals.append(idx + 1)
    M = len(aa_vals)
    if M == 0:
        return np.zeros(30, dtype=np.float32)
    aac /= max(L, 1)
    aa_vals = np.array(aa_vals, dtype=np.float32)
    lam = min(lam, max(M - 1, 0))
    theta = []
    for n in range(1, lam + 1):
        if M - n <= 0:
            theta.append(0.0)
            continue
        diff = aa_vals[:-n] - aa_vals[n:]
        theta.append(np.mean((diff ** 2) / 400.0) if diff.size > 0 else 0.0)
    if len(theta) < 10:
        theta += [0.0] * (10 - len(theta))
    return np.concatenate([aac, np.array(theta[:10], dtype=np.float32)])

class GaussianDistance(torch.nn.Module):
    def __init__(self, start=0.0, stop=15.0, num_gaussians=50):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer('offset', offset)

    def forward(self, dist):
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))

def get_sidechain_centroid(residue):
    sidechain_atoms = [
        atom for atom in residue.get_atoms()
        if atom.get_id() not in ['N', 'CA', 'C', 'O', 'H']
    ]
    if not sidechain_atoms:
        if 'CA' in residue:
            return residue['CA'].get_coord()
        else:
            return None
    coords = [atom.get_coord() for atom in sidechain_atoms]
    return np.mean(coords, axis=0)


def unit_vector(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return vector / norm


def dihedral_angle(point_a, point_b, point_c, point_d):
    p0 = np.asarray(point_a, dtype=np.float64)
    p1 = np.asarray(point_b, dtype=np.float64)
    p2 = np.asarray(point_c, dtype=np.float64)
    p3 = np.asarray(point_d, dtype=np.float64)
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    norm = np.linalg.norm(b1)
    if norm < 1e-8:
        return None
    b1 = b1 / norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) < 1e-8 or np.linalg.norm(w) < 1e-8:
        return None
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.arctan2(y, x))


def angle_pair(angle):
    if angle is None:
        return [0.0, 0.0]
    return [float(np.sin(angle)), float(np.cos(angle))]

def parse_pdb_to_chemical_graph(
    pdb_path,
    max_nodes=None,
    is_train=False,
    feature_set=None,
):
    feature_set = (feature_set or config.GRAPH_FEATURE_SET).strip().lower()
    if feature_set not in {"standard", "enhanced"}:
        raise ValueError(f"Unsupported graph feature set: {feature_set}")
    gbf = GaussianDistance(num_gaussians=50)
    parser = PDBParser(QUIET=True)

    try:
        structure = parser.get_structure("peptide", pdb_path)
    except Exception:
        return None

    try:
        model = structure[0]
        chain = next(model.get_chains())
        residues = [
            res for res in chain.get_residues()
            if res.get_resname() in STANDARD_AA_3_LETTERS
               and 'CA' in res and 'N' in res and 'C' in res
        ]
    except Exception:
        return None

    if not residues:
        return None

    if max_nodes and len(residues) > max_nodes:
        residues = residues[:max_nodes]

    num_residues = len(residues)

    if feature_set == "enhanced":
        try:
            ShrakeRupley().compute(model, level="R")
        except Exception:
            for residue in residues:
                residue.sasa = 0.0

    pos_coords = []
    scalar_features = []
    vector_features = []

    for residue_index, res in enumerate(residues):
        ca_coord = res['CA'].get_coord()
        n_coord = res['N'].get_coord()
        c_coord = res['C'].get_coord()

        pos_coords.append(ca_coord)

        aa_type = res.get_resname()
        aa_index = AA_TO_INDEX.get(aa_type, -1)
        if aa_index == -1:
            return None

        one_hot = F.one_hot(
            torch.tensor(aa_index), num_classes=NUM_AMINO_ACIDS
        ).float()
        raw_v_n = n_coord - ca_coord
        raw_v_c = c_coord - ca_coord

        if feature_set == "standard":
            scalar_features.append(one_hot)
            vector_features.append(np.stack([raw_v_n, raw_v_c], axis=0))
            continue

        v_n = unit_vector(raw_v_n)
        v_c = unit_vector(raw_v_c)

        previous_residue = residues[residue_index - 1] if residue_index > 0 else None
        next_residue = (
            residues[residue_index + 1]
            if residue_index + 1 < num_residues
            else None
        )
        phi = None
        psi = None
        omega = None
        if previous_residue is not None:
            phi = dihedral_angle(
                previous_residue['C'].get_coord(), n_coord, ca_coord, c_coord
            )
            omega = dihedral_angle(
                previous_residue['CA'].get_coord(),
                previous_residue['C'].get_coord(),
                n_coord,
                ca_coord,
            )
        if next_residue is not None:
            psi = dihedral_angle(
                n_coord, ca_coord, c_coord, next_residue['N'].get_coord()
            )

        residue_name = res.get_resname()
        relative_sasa = float(
            np.clip(
                float(getattr(res, "sasa", 0.0))
                / MAX_RESIDUE_ASA.get(residue_name, 200.0),
                0.0,
                1.0,
            )
        )
        hydropathy = KYTE_DOOLITTLE.get(residue_name, 0.0) / 4.5
        formal_charge = (
            1.0 if residue_name in POSITIVE_RESIDUES
            else -1.0 if residue_name in NEGATIVE_RESIDUES
            else 0.0
        )
        plddt = float(np.clip(res['CA'].get_bfactor() / 100.0, 0.0, 1.0))
        sequence_position = (
            residue_index / (num_residues - 1) if num_residues > 1 else 0.0
        )
        sidechain_atoms = [
            atom for atom in res.get_atoms()
            if atom.get_id() not in ['N', 'CA', 'C', 'O', 'H']
        ]
        sidechain_centroid = get_sidechain_centroid(res)
        has_sidechain = float(bool(sidechain_atoms))
        sidechain_direction = (
            unit_vector(sidechain_centroid - ca_coord)
            if sidechain_centroid is not None
            else np.zeros(3, dtype=np.float32)
        )
        forward_direction = (
            unit_vector(next_residue['CA'].get_coord() - ca_coord)
            if next_residue is not None
            else np.zeros(3, dtype=np.float32)
        )
        backward_direction = (
            unit_vector(previous_residue['CA'].get_coord() - ca_coord)
            if previous_residue is not None
            else np.zeros(3, dtype=np.float32)
        )
        enhanced_scalar = torch.tensor(
            [
                *angle_pair(phi),
                *angle_pair(psi),
                *angle_pair(omega),
                plddt,
                relative_sasa,
                relative_sasa * hydropathy,
                relative_sasa * formal_charge,
                sequence_position,
                has_sidechain,
            ],
            dtype=torch.float,
        )
        scalar_features.append(torch.cat([one_hot, enhanced_scalar], dim=0))
        vector_features.append(np.stack([
            v_n,
            v_c,
            sidechain_direction,
            forward_direction,
            backward_direction,
        ], axis=0))

    pos = torch.tensor(np.array(pos_coords), dtype=torch.float)
    node_s = torch.stack(scalar_features, dim=0).float()
    node_v = torch.tensor(np.array(vector_features), dtype=torch.float)

    edges_with_attrs = set()

    for i in range(num_residues):
        for j in range(i, num_residues):
            dist = np.linalg.norm(pos_coords[i] - pos_coords[j])

            if i != j and dist < config.INTERACTION_THRESHOLDS['proximity']:
                edges_with_attrs.add((i, j, config.RELATION_TYPES['proximity'], dist))

            if j == i + 1:
                edges_with_attrs.add((i, j, config.RELATION_TYPES['peptide_bond'], dist))

            if i == j: continue

            res_i = residues[i]
            res_j = residues[j]

            if res_i.get_resname() == 'CYS' and res_j.get_resname() == 'CYS':
                if 'SG' in res_i and 'SG' in res_j:
                    sg_dist = np.linalg.norm(res_i['SG'].get_coord() - res_j['SG'].get_coord())
                    if sg_dist < config.INTERACTION_THRESHOLDS['disulfide_bond']:
                        edges_with_attrs.add((i, j, config.RELATION_TYPES['disulfide_bond'], sg_dist))

            sc_centroid_i = get_sidechain_centroid(res_i)
            sc_centroid_j = get_sidechain_centroid(res_j)

            if sc_centroid_i is not None and sc_centroid_j is not None:
                sc_dist = np.linalg.norm(sc_centroid_i - sc_centroid_j)

                if (res_i.get_resname() in HYDROPHOBIC_RESIDUES and
                        res_j.get_resname() in HYDROPHOBIC_RESIDUES and
                        sc_dist < config.INTERACTION_THRESHOLDS['hydrophobic']):
                    edges_with_attrs.add((i, j, config.RELATION_TYPES['hydrophobic'], sc_dist))

                if ((res_i.get_resname() in POSITIVE_RESIDUES and res_j.get_resname() in NEGATIVE_RESIDUES) or
                        (res_i.get_resname() in NEGATIVE_RESIDUES and res_j.get_resname() in POSITIVE_RESIDUES)):
                    if sc_dist < config.INTERACTION_THRESHOLDS['salt_bridge']:
                        edges_with_attrs.add((i, j, config.RELATION_TYPES['salt_bridge'], sc_dist))

                hydrogen_like = (
                        (res_i.get_resname() in POSITIVE_RESIDUES.union(NEGATIVE_RESIDUES)) or
                        (res_j.get_resname() in POSITIVE_RESIDUES.union(NEGATIVE_RESIDUES))
                )
                if hydrogen_like and sc_dist < config.INTERACTION_THRESHOLDS['hydrogen_bond']:
                    edges_with_attrs.add((i, j, config.RELATION_TYPES['hydrogen_bond'], sc_dist))

    if not edges_with_attrs and num_residues > 0:
        edges_with_attrs.add((0, 0, config.RELATION_TYPES['proximity'], 0.0))

    edge_list = list(edges_with_attrs)
    if not edge_list: return None

    edge_src = [e[0] for e in edge_list] + [e[1] for e in edge_list if e[0] != e[1]]
    edge_dst = [e[1] for e in edge_list] + [e[0] for e in edge_list if e[0] != e[1]]
    edge_type = [e[2] for e in edge_list] + [e[2] for e in edge_list if e[0] != e[1]]
    edge_dist = [e[3] for e in edge_list] + [e[3] for e in edge_list if e[0] != e[1]]

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_type_one_hot = F.one_hot(torch.tensor(edge_type, dtype=torch.long),
                                  num_classes=len(config.RELATION_TYPES)).float()
    expanded_dist = GaussianDistance(num_gaussians=50)(torch.tensor(edge_dist, dtype=torch.float))
    edge_attr = torch.cat([edge_type_one_hot, expanded_dist], dim=-1)

    graph = Data(
        pos=pos,
        node_s=node_s,
        node_v=node_v,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )
    graph.graph_feature_set = feature_set
    graph.node_scalar_dim = int(node_s.shape[-1])
    graph.node_vector_dim = int(node_v.shape[-2])
    return graph

def extract_handcrafted_features(sequence):
    seq = str(sequence).upper()
    if len(seq) == 0:
        return np.zeros(len(AA_LIST) + 4, dtype=np.float32)
    aac = [seq.count(aa) / len(seq) for aa in AA_LIST]
    try:
        clean_seq = seq.replace('X', 'A').replace('B', 'N').replace('Z', 'Q').replace('U', 'C').replace('O', 'K')
        analyser = ProteinAnalysis(clean_seq)
        phys = [
            analyser.charge_at_ph(7.4),
            analyser.gravy(),
            analyser.molecular_weight() / 10000.0,
            analyser.isoelectric_point() / 14.0
        ]
    except Exception:
        phys = [0, 0, 0, 0]
    return np.array(aac + phys, dtype=np.float32)

class UnifiedPeptideDataset(Dataset):
    def __init__(
        self,
        dataframe,
        processed_dir,
        tokenizer=None,
        max_token_len=config.MAX_TOKEN_LEN,
        require_graph=True,
        include_explicit=True,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.processed_dir = processed_dir
        self.tokenizer = tokenizer
        self.max_len = max_token_len
        self.require_graph = require_graph
        self.include_explicit = include_explicit

        if self.include_explicit:
            missing_ss = [column for column in SS_COLUMNS if column not in self.df.columns]
            if missing_ss:
                raise ValueError(
                    "DSSP columns are required for the multimodal dataset: "
                    + ", ".join(missing_ss)
                )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sequence = str(row['Sequence']).upper()
        # 过滤超短或无效序列
        if len(sequence) < 5:
            return None

        item = {
            'binary_label': torch.tensor(row['Label'], dtype=torch.long),
            'multilabel_vector': torch.tensor(row[config.LABEL_COLUMNS].values.astype(float), dtype=torch.float),
            'has_multilabel': torch.tensor(bool(row.get('has_multilabel', row['Label'])), dtype=torch.bool),
            'sample_id': str(row['sample_id']),
            'sequence': sequence,
            'cohort': str(row.get('cohort', 'internal')),
            'fold_homology': (
                -1 if pd.isna(row.get('fold_homology', -1)) else int(row.get('fold_homology', -1))
            ),
        }

        if self.require_graph:
            graph_key = row['sample_id'] if 'sample_id' in row else row.get('original_index', row.name)
            graph_path = os.path.join(self.processed_dir, f"graph_{graph_key}.pt")
            if not os.path.exists(graph_path):
                return None
            try:
                graph_data = torch.load(graph_path)
            except Exception:
                return None
            if not all(hasattr(graph_data, key) for key in ['node_s', 'node_v', 'pos']):
                return None
            scalar_dim = int(graph_data.node_s.shape[-1])
            vector_dim = int(graph_data.node_v.shape[-2])
            expected_dims = (
                config.GRAPH_NODE_SCALAR_DIM,
                config.GRAPH_NODE_VECTOR_DIM,
            )
            if (scalar_dim, vector_dim) != expected_dims:
                raise ValueError(
                    f"Graph feature dimensions for {graph_path} are "
                    f"{(scalar_dim, vector_dim)}, expected {expected_dims} for "
                    f"feature set {config.GRAPH_FEATURE_SET!r}."
                )
            item['graph_data'] = graph_data

        if self.tokenizer is not None:
            encoding = self.tokenizer.encode_plus(
                sequence,
                add_special_tokens=True,
                max_length=self.max_len,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
                return_token_type_ids=False
            )
            item['input_ids'] = encoding['input_ids'].flatten()
            item['attention_mask'] = encoding['attention_mask'].flatten()

        if self.include_explicit:
            dssp_features = torch.tensor(row[SS_COLUMNS].values.astype(float), dtype=torch.float)
            handcrafted = torch.tensor(extract_handcrafted_features(sequence), dtype=torch.float)
            dpc_feat = torch.tensor(dpc_400(sequence), dtype=torch.float)
            paac_feat = torch.tensor(paac_30(sequence), dtype=torch.float)
            explicit_features = torch.cat([dssp_features, handcrafted, dpc_feat, paac_feat], dim=0)
            item['explicit_features'] = torch.nan_to_num(
                explicit_features, nan=0.0, posinf=0.0, neginf=0.0
            )

        return item

def custom_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    collated = {
        'binary_label': torch.stack([item['binary_label'] for item in batch]),
        'multilabel_vector': torch.stack([item['multilabel_vector'] for item in batch]),
        'has_multilabel': torch.stack([item['has_multilabel'] for item in batch]),
        'sample_id': [item['sample_id'] for item in batch],
        'sequence': [item['sequence'] for item in batch],
        'cohort': [item['cohort'] for item in batch],
        'fold_homology': [item['fold_homology'] for item in batch],
    }
    if 'input_ids' in batch[0]:
        collated['input_ids'] = torch.stack([item['input_ids'] for item in batch])
        collated['attention_mask'] = torch.stack([item['attention_mask'] for item in batch])
    if 'graph_data' in batch[0]:
        collated['graph_data'] = Batch.from_data_list([item['graph_data'] for item in batch])
    if 'explicit_features' in batch[0]:
        collated['explicit_features'] = torch.stack([item['explicit_features'] for item in batch])
    return collated


def get_partition_frames(protocol=None, fold=None):
    df = pd.read_csv(config.DATA_CSV_PATH)
    internal = df[df["cohort"] == "internal"].copy() if "cohort" in df.columns else df.copy()
    external = df[df["cohort"] == "external"].copy() if "cohort" in df.columns else df.iloc[0:0].copy()
    env_protocol, env_fold = config.get_split_settings()
    protocol = (protocol or env_protocol).strip().lower()

    if protocol == "random":
        if "split_random" not in internal.columns:
            raise ValueError("Dataset does not contain split_random assignments")
        train = internal[internal["split_random"] == "train"].copy()
        val = internal[internal["split_random"] == "val"].copy()
        test = internal[internal["split_random"] == "test"].copy()
    elif protocol == "homology":
        if "fold_homology" not in internal.columns:
            raise ValueError("Dataset does not contain homology folds")
        fold = env_fold if fold is None else int(fold)
        if fold not in range(5):
            raise ValueError("Homology fold must be between 0 and 4")
        val_fold = (fold + 1) % 5
        test = internal[internal["fold_homology"].astype(int) == fold].copy()
        val = internal[internal["fold_homology"].astype(int) == val_fold].copy()
        train = internal[
            ~internal["fold_homology"].astype(int).isin([fold, val_fold])
        ].copy()
    else:
        raise ValueError(f"Unknown split protocol: {protocol}")

    for frame in (train, val, test, external):
        if "original_index" not in frame.columns:
            frame["original_index"] = frame.index

    id_sets = [set(frame["sample_id"]) for frame in (train, val, test)]
    if id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2]:
        raise ValueError("Train, validation, and test sample_id assignments overlap")
    if protocol == "homology":
        cluster_sets = [set(frame["cluster_id"]) for frame in (train, val, test)]
        if (
            cluster_sets[0] & cluster_sets[1]
            or cluster_sets[0] & cluster_sets[2]
            or cluster_sets[1] & cluster_sets[2]
        ):
            raise ValueError("Homology clusters overlap across train, validation, and test")
    return train, val, test, external

def get_partitioned_data():
    df_train, df_val, df_test, df_external = get_partition_frames()
    df_train_val = pd.concat([df_train, df_val], ignore_index=False)

    print("--- 数据集总划分 ---")
    print(f"Total samples: {len(df_train_val) + len(df_test) + len(df_external)}")
    print(f"Train+Val samples: {len(df_train_val)}")
    print(f"Independent Test samples: {len(df_test)}")

    test_dataset = UnifiedPeptideDataset(
        df_test,
        config.PROCESSED_DATA_DIR,
        config.get_tokenizer(),
        config.MAX_TOKEN_LEN
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=custom_collate_fn,
        pin_memory=True
    )

    return df_train_val, test_loader, df_test
