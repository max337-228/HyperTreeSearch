import csv
import os
from pathlib import Path
import sys
import warnings
import xml.etree.ElementTree as ET

# Добавляем папку HyperTreeSearch в путь поиска модулей Python
sys.path.insert(0, str(Path(__file__).resolve().parent / "HyperTreeSearch"))

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"
warnings.filterwarnings("ignore")

import geoopt
from hypertree_sdk import HyperbolicRAG
import numpy as np
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
import torch
import torch.nn as nn


# --- АВТОНОМНЫЕ МОДЕЛИ ДЛЯ ЧЕСТНОГО КОНТРОЛЯ ---
class _EucMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        h = max(64, out_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, out_dim)
        )

    def forward(self, x):
        return self.net(x)

    def dist(self, u, v):
        return torch.norm(u - v, p=2, dim=-1)


class _PoincareMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, c: float = 1.0, max_norm: float = 4.0):
        super().__init__()
        self.manifold = geoopt.PoincareBall(c=c, learnable=True)
        self.max_norm = max_norm
        h = max(64, out_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, out_dim)
        )

    def forward(self, x):
        t = self.net(x)
        norms = torch.norm(t, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        t = t * torch.clamp(self.max_norm / norms, max=1.0)
        return self.manifold.expmap0(t)

    def dist(self, u, v):
        return self.manifold.dist(u, v)


def evaluate_split(raw_embs, train_edges, test_edges, dim=8, mode="poincare", seed=42, epochs=220):
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim, num_nodes = raw_embs.shape[1], len(raw_embs)

    test_adj = {}
    for u, v in test_edges:
        test_adj.setdefault(u, set()).add(v)
        test_adj.setdefault(v, set()).add(u)

    train_adj = {i: {i} for i in range(num_nodes)}
    for u, v in train_edges:
        train_adj[u].add(v)
        train_adj[v].add(u)

    if mode == "pca":
        z_np = PCA(n_components=dim, random_state=seed).fit_transform(raw_embs.numpy())
        dist_mat = np.linalg.norm(z_np[:, None, :] - z_np[None, :, :], axis=-1)
    else:
        model = _PoincareMLP(in_dim, dim) if mode == "poincare" else _EucMLP(in_dim, dim)
        opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        edges_t = torch.tensor(train_edges, dtype=torch.long)
        all_e = torch.cat([edges_t, torch.stack([edges_t[:, 1], edges_t[:, 0]], dim=1)], dim=0)
        k_neg = min(12, num_nodes - 1)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            z = model(raw_embs)
            u, v = all_e[:, 0], all_e[:, 1]
            neg_v = torch.randint(0, num_nodes, (len(all_e), k_neg))
            pos_d = model.dist(z[u], z[v]).unsqueeze(1)
            neg_d = model.dist(z[u].unsqueeze(1), z[neg_v])
            logits = -torch.cat([pos_d, neg_d], dim=1)
            loss = nn.CrossEntropyLoss()(logits, torch.zeros(len(all_e), dtype=torch.long))
            loss.backward()
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            z = model(raw_embs)
            dist_mat = model.dist(z.unsqueeze(1), z.unsqueeze(0)).numpy()

    recalls = []
    for node_id, true_neighbors in test_adj.items():
        d_row = dist_mat[node_id].copy()
        for known in train_adj[node_id]:
            d_row[known] = np.inf
        top_pred = set(np.argsort(d_row)[:3])
        recalls.append(len(true_neighbors & top_pred) / min(3, len(true_neighbors)))

    return float(np.mean(recalls))


def parse_local_cwe(xml_path: str = "cwec_v5.1.xml", csv_out: str = "cwe_dataset.csv"):
    """Парсит локальный XML-классификатор MITRE CWE и сохраняет в стандартный CSV."""
    xml_file = Path(__file__).resolve().parent / xml_path
    csv_file = Path(__file__).resolve().parent / csv_out

    if not xml_file.exists():
        raise FileNotFoundError(f"Файл не найден: {xml_file}")

    print(f"Парсим локальную базу уязвимостей '{xml_file.name}'...")
    root = ET.parse(xml_file).getroot()
    ns = {"cwe": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
    prefix = "cwe:" if ns else ""

    rows = []
    valid_ids = set()

    for tag in ["Weakness", "Category"]:
        for elem in root.findall(f".//{prefix}{tag}", ns):
            if elem.attrib.get("Status") == "Deprecated":
                continue
            cwe_id = f"CWE-{elem.attrib['ID']}"
            name = elem.attrib.get("Name", cwe_id)
            desc_el = elem.find(f"{prefix}Description", ns)
            desc = "".join(desc_el.itertext()).strip() if desc_el is not None else name

            parent_id = ""
            for rel in elem.findall(f".//{prefix}Related_Weakness", ns):
                if rel.attrib.get("Nature") == "ChildOf" and rel.attrib.get("View_ID") == "1000":
                    parent_id = f"CWE-{rel.attrib['CWE_ID']}"
                    break

            rows.append({"id": cwe_id, "parent_id": parent_id, "title": name, "text": desc})
            valid_ids.add(cwe_id)

    for r in rows:
        if r["parent_id"] not in valid_ids:
            r["parent_id"] = ""

    with open(csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "parent_id", "title", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"База сохранена в '{csv_file.name}': {len(rows)} реальных типов уязвимостей.")
    return str(csv_file)


if __name__ == "__main__":
    csv_path = parse_local_cwe("cwec_v5.1.xml", "cwe_dataset.csv")

    # 1. Демонстрация работы универсального SDK на стандартном CSV
    rag = HyperbolicRAG(dim=8, model_name="all-MiniLM-L6-v2")
    stats = rag.ingest_table(csv_path, epochs=300)
    print("\n=== ИНДЕКСАЦИЯ MITRE CWE ЧЕРЕЗ УНИВЕРСАЛЬНЫЙ CSV-ИНТЕРФЕЙС ===")
    print(stats)

    # 2. Проверка живого поиска для специалиста ИБ
    security_queries = [
        "untrusted user input placed directly into SQL database query",
        "writing data past the end of allocated memory buffer overflow",
        "malicious script injected into web page cross site scripting",
    ]
    print("\n=== ПРИМЕРЫ ПОИСКА УЯЗВИМОСТЕЙ В 8-МЕРНОМ ШАРЕ ПУАНКАРЕ ===")
    for q in security_queries:
        hits = rag.retrieve(q, top_k=3)
        found = [f"{h['title']} (dist={h['distance']})" for h in hits]
        print(f"\nЗапрос: '{q}'")
        print("Топ-3 CWE:", " | ".join(found))

    # 3. Строгий научный бенчмарк (10 seeds, Zero-Leakage, Wilcoxon p-value)
    print("\n=== НАУЧНЫЙ БЕНЧМАРК НА РЕАЛЬНОМ ДЕРЕВЕ MITRE CWE (10 seeds, D=8) ===")
    nodes_texts = [n["text"] for n in rag.engine.nodes]
    edges = rag.engine.edges
    raw_embs = rag.engine.encoder.encode(nodes_texts, convert_to_tensor=True).clone().detach()

    seeds = [42, 100, 2026, 7, 99, 11, 22, 33, 44, 55]
    pca_res, euc_res, hyp_res = [], [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(len(edges))
        split = int(0.8 * len(edges))
        tr_e = [edges[i] for i in perm[:split]]
        te_e = [edges[i] for i in perm[split:]]

        pca_res.append(evaluate_split(raw_embs, tr_e, te_e, dim=8, mode="pca", seed=s))
        euc_res.append(evaluate_split(raw_embs, tr_e, te_e, dim=8, mode="euc_mlp", seed=s))
        hyp_res.append(evaluate_split(raw_embs, tr_e, te_e, dim=8, mode="poincare", seed=s))

    _, p_val = wilcoxon(hyp_res, euc_res)
    print(f"Узлов CWE: {len(nodes_texts)} | Связей: {len(edges)}")
    print(f"PCA (8D):                {np.mean(pca_res):.3f} ± {np.std(pca_res):.3f}")
    print(f"Supervised Euc MLP (8D): {np.mean(euc_res):.3f} ± {np.std(euc_res):.3f}")
    print(f"Poincaré Ball (8D):      {np.mean(hyp_res):.3f} ± {np.std(hyp_res):.3f}")
    print(f"Wilcoxon p-value:        p = {p_val:.4f}")
