import ast
import io
import os
from pathlib import Path
import tempfile
import time
import tracemalloc
import urllib.request
import warnings
import zipfile

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"
warnings.filterwarnings("ignore")

import geoopt
import networkx as nx
import numpy as np
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import torch
import torch.nn as nn

GEOOPT_ZIP_URL = "https://github.com"

def ensure_public_geoopt(work_dir: Path) -> Path:
    """Автоматически скачивает публичный репозиторий geoopt для 100% воспроизводимости."""
    local_override = Path("D:/geoopt/geoopt")
    if local_override.exists():
        return local_override

    cached_dir = work_dir / "geoopt-master" / "geoopt"
    if cached_dir.exists():
        return cached_dir

    print("Скачиваем публичный репозиторий geoopt для воспроизведения бенчмарка...")
    req = urllib.request.urlopen(GEOOPT_ZIP_URL, timeout=30)
    with zipfile.ZipFile(io.BytesIO(req.read())) as zf:
        zf.extractall(work_dir)
    return cached_dir

class EuclideanMLPProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        h = max(64, out_dim * 4)
        self.net = nn.Sequential(nn.Linear(in_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, out_dim))

    def forward(self, x):
        return self.net(x)

    def dist(self, u, v):
        return torch.norm(u - v, p=2, dim=-1)

class PoincareMLPProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, c: float = 1.0, max_norm: float = 4.0):
        super().__init__()
        self.manifold = geoopt.PoincareBall(c=c, learnable=True)
        self.max_norm = max_norm
        h = max(64, out_dim * 4)
        self.net = nn.Sequential(nn.Linear(in_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, out_dim))

    def forward(self, x):
        t = self.net(x)
        norms = torch.norm(t, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        t = t * torch.clamp(self.max_norm / norms, max=1.0)
        return self.manifold.expmap0(t)

    def dist(self, u, v):
        return self.manifold.dist(u, v)

def load_code_graph(target: Path):
    """Извлекает дерево файлов И кросс-папочные рёбра импортов AST."""
    nodes, tree_edges, p2i = [], [], {}
    stem_to_id, pending_imports = {}, []

    p2i[target.resolve()] = 0
    nodes.append(f"Package {target.name}")

    for r, dirs, files in os.walk(target.resolve()):
        dirs[:] = [d for d in dirs if d not in {".git", ".venv", "__pycache__", "tests"}]
        rp = Path(r)
        pid = p2i[rp]
        for d in dirs:
            dp = rp / d
            p2i[dp] = len(nodes)
            nodes.append(f"Subpackage {d}")
            tree_edges.append((pid, p2i[dp]))
        for f in files:
            if f.endswith(".py"):
                fp = rp / f
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                fid = len(nodes)
                nodes.append(f"Module {f}: {txt[:300]}")
                tree_edges.append((pid, fid))
                stem_to_id[fp.stem] = fid
                try:
                    t = ast.parse(txt)
                    imps = []
                    for n in ast.walk(t):
                        if isinstance(n, ast.Import):
                            imps.extend(a.name.split(".")[-1] for a in n.names)
                        elif isinstance(n, ast.ImportFrom):
                            if n.module:
                                imps.append(n.module.split(".")[-1])
                            imps.extend(a.name.split(".")[-1] for a in n.names)

                    pending_imports.append((fid, list(set(imps))))
                except SyntaxError:
                    pass

    cross_edges = []
    for src, imps in pending_imports:
        for m in imps:
            if m in stem_to_id and stem_to_id[m] != src:
                cross_edges.append((src, stem_to_id[m]))

    return nodes, tree_edges, cross_edges

def evaluate_split(raw_embs, train_edges, test_edges, dim=8, mode="poincare", seed=42, epochs=220, top_k=3):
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
        model = PoincareMLPProjector(in_dim, dim) if mode == "poincare" else EuclideanMLPProjector(in_dim, dim)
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
        top_pred = set(np.argsort(d_row)[:top_k])
        recalls.append(len(true_neighbors & top_pred) / min(top_k, len(true_neighbors)))

    return float(np.mean(recalls))

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        geoopt_path = ensure_public_geoopt(Path(tmp))
        code_nodes, tree_edges, cross_edges = load_code_graph(geoopt_path)

        encoder = SentenceTransformer("all-MiniLM-L6-v2")
        seeds = [42, 100, 2026, 7, 99, 11, 22, 33, 44, 55]

        # 1. Тест на кросс-папочные зависимости (Recall@50 для реранкинга!)
        print(f"\n=== НОВЫЙ ТЕСТ v0.2.0: КРОСС-ПАПОЧНЫЕ ИМПОРТЫ AST ({len(cross_edges)} связей) ===")
        all_graph_edges = tree_edges + cross_edges
        raw_code = encoder.encode(code_nodes, convert_to_tensor=True).clone().detach()
        r50_scores = []
        for s in seeds[:5]:
            rng = np.random.default_rng(s)
            perm = rng.permutation(len(all_graph_edges))
            split = int(0.8 * len(all_graph_edges))
            tr_e = [all_graph_edges[i] for i in perm[:split]]
            te_e = [all_graph_edges[i] for i in perm[split:]]
            r50_scores.append(evaluate_split(raw_code, tr_e, te_e, dim=8, mode="poincare", seed=s, top_k=50))
        print(f"Попадание скрытых связей в Топ-50 кандидатов (8D Poincaré Recall@50): {np.mean(r50_scores)*100:.1f}% ± {np.std(r50_scores)*100:.1f}%")

        # 2. Основная таблица по 5 датасетам (Recall@3)
        datasets = {
            "1_Real_Code_AST": (code_nodes, tree_edges),
            "2_Shallow_Wide_Tree(r=5,h=3)": ([f"Node {i}" for i in range(156)], list(nx.balanced_tree(5, 3).edges())),
            "3_Balanced_Tree(r=3,h=5)": ([f"Node {i}" for i in range(364)], list(nx.balanced_tree(3, 5).edges())),
            "4_Deep_Binary_Tree(r=2,h=8)": ([f"Node {i}" for i in range(511)], list(nx.balanced_tree(2, 8).edges())),
            "5_Complex_Hierarchy(r=4,h=4)": ([f"Node {i}" for i in range(341)], list(nx.balanced_tree(4, 4).edges())),
        }

        print("\n=== ВНЕШНЯЯ ВАЛИДАЦИЯ НА 5 ДАТАСЕТАХ (10 seeds, Zero-Leakage Test Recall@3, D=8) ===")
        for ds_name, (nodes, edges) in datasets.items():
            raw_embs = encoder.encode(nodes, convert_to_tensor=True).clone().detach()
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
            print(f"{ds_name:<30} | PCA: {np.mean(pca_res):.3f} | Euc MLP: {np.mean(euc_res):.3f} | Poincaré: {np.mean(hyp_res):.3f}±{np.std(hyp_res):.3f} | p={p_val:.4f}")
