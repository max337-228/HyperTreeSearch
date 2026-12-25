import ast
import os
from pathlib import Path
import time
import tracemalloc
import warnings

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

# 1. МОДЕЛИ С ЧЕСТНЫМ КОНТРОЛЕМ И NORM CLIPPING
class EuclideanMLPProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        hidden_dim = max(64, out_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def dist(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.norm(u - v, p=2, dim=-1)


class PoincareMLPProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, c: float = 1.0, max_norm: float = 4.0):
        super().__init__()
        self.manifold = geoopt.PoincareBall(c=c, learnable=True)
        self.max_norm = max_norm
        hidden_dim = max(64, out_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tangent = self.net(x)
        # Изотропное ограничение нормы вектора (Norm Clipping) вместо покомпонентного clamp
        norms = torch.norm(tangent, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.max_norm / norms, max=1.0)
        tangent = tangent * scale
        return self.manifold.expmap0(tangent)

    def dist(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.manifold.dist(u, v)


# 2. ГЕНЕРАТОР 5 РАЗНОРОДНЫХ ИЕРАРХИЧЕСКИХ ДАТАСЕТОВ
def get_datasets():
    datasets = {}

    # Датасет 1: Реальный AST-граф кодовой базы geoopt (или текущей папки)
    target = Path("D:/geoopt/geoopt") if Path("D:/geoopt/geoopt").exists() else Path(".")
    nodes, edges, p2i = [], [], {}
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
            edges.append((pid, p2i[dp]))
        for f in files:
            if f.endswith(".py"):
                fp = rp / f
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                fid = len(nodes)
                nodes.append(f"Module {f}: {txt[:300]}")
                edges.append((pid, fid))
    datasets["1_Real_Code_AST"] = (nodes, edges)

    # Датасеты 2-5: Деревья разной топологии (ветвление r и глубина h) с синтетическими тех. описаниями
    configs = [
        ("2_Shallow_Wide_Tree(r=5,h=3)", 5, 3),
        ("3_Balanced_Tree(r=3,h=5)", 3, 5),
        ("4_Deep_Binary_Tree(r=2,h=8)", 2, 8),
        ("5_Complex_Hierarchy(r=4,h=4)", 4, 4),
    ]
    for name, r, h in configs:
        G = nx.balanced_tree(r=r, h=h)
        t_nodes = [f"Doc node {i} at depth {nx.shortest_path_length(G, 0, i)} branch {i % (r+1)}" for i in G.nodes()]
        t_edges = list(G.edges())
        datasets[name] = (t_nodes, t_edges)

    return datasets


# 3. ОЦЕНКА С ИСКЛЮЧЕНИЕМ LEAKAGE И СТАТИСТИЧЕСКИМ ТЕСТОМ
def evaluate_split(raw_embs, train_edges, test_edges, dim=8, mode="poincare", seed=42, epochs=220):
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = raw_embs.shape[1]
    num_nodes = len(raw_embs)

    # Ground Truth: только скрытые тестовые рёбра (без утечки обучающих!)
    test_adj = {}
    for u, v in test_edges:
        test_adj.setdefault(u, set()).add(v)
        test_adj.setdefault(v, set()).add(u)

    # Candidate Set при поиске: исключаем сам узел и его уже известные обучающие рёбра,
    # чтобы проверить честное предсказание НОВЫХ связей (Zero-leakage evaluation)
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
        # Маскируем обучающие рёбра, чтобы оценивать строго предсказание скрытых тестовых связей
        d_row = dist_mat[node_id].copy()
        for known in train_adj[node_id]:
            d_row[known] = np.inf
        top_pred = set(np.argsort(d_row)[:3])
        recalls.append(len(true_neighbors & top_pred) / min(3, len(true_neighbors)))

    return float(np.mean(recalls))


# 4. ЗАМЕР РЕАЛЬНОЙ ПАМЯТИ И LATENCY НА 10K И 100K ДОКУМЕНТОВ
def benchmark_scale_and_memory():
    print("\n=== ЭКСПЕРИМЕНТ 3: РЕАЛЬНАЯ ПАМЯТЬ И LATENCY (10,000 и 100,000 узлов) ===")
    manifold = geoopt.PoincareBall(c=1.0)
    for n_docs in [10_000, 100_000]:
        tracemalloc.start()
        raw_vecs = torch.randn(n_docs, 384)
        q_raw = torch.randn(1, 384)
        raw_mem_mb = raw_vecs.element_size() * raw_vecs.nelement() / (1024 ** 2)

        hyp_vecs = manifold.expmap0(torch.randn(n_docs, 8) * 0.2)
        q_hyp = manifold.expmap0(torch.randn(1, 8) * 0.2)
        hyp_mem_mb = hyp_vecs.element_size() * hyp_vecs.nelement() / (1024 ** 2)
        _, peak_py_mb = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Замер времени поиска (усреднение по 50 запросам)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = torch.topk(torch.norm(raw_vecs - q_raw, dim=1), k=5, largest=False)
        lat_384 = (time.perf_counter() - t0) / 50 * 1000

        t0 = time.perf_counter()
        for _ in range(50):
            _ = torch.topk(manifold.dist(q_hyp, hyp_vecs), k=5, largest=False)
        lat_8 = (time.perf_counter() - t0) / 50 * 1000

        print(
            f"N = {n_docs:<7} | RAM: {raw_mem_mb:>6.1f} МБ -> {hyp_mem_mb:>4.1f} МБ | "
            f"Latency 384D: {lat_384:>6.2f} мс | Latency Poincaré 8D: {lat_8:>6.2f} мс"
        )


if __name__ == "__main__":
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    datasets = get_datasets()
    seeds = [42, 100, 2026, 7, 99, 11, 22, 33, 44, 55]  # 10 независимых запусков

    print("=== ВНЕШНЯЯ ВАЛИДАЦИЯ НА 5 ДАТАСЕТАХ (10 seeds, Zero-Leakage Test Recall@3, D=8) ===")
    print(f"{'Датасет':<30} | {'Узлов':<6} | {'PCA (8D)':<15} | {'Euc MLP (8D)':<15} | {'Poincaré (8D)':<15} | {'p-value (Wilcoxon)'}")
    print("-" * 112)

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

        # Парный непараметрический критерий Уилкоксона (Poincaré vs Supervised Euclidean MLP)
        _, p_val = wilcoxon(hyp_res, euc_res)
        print(
            f"{ds_name:<30} | {len(nodes):<6} | "
            f"{np.mean(pca_res):.3f}±{np.std(pca_res):.3f}   | "
            f"{np.mean(euc_res):.3f}±{np.std(euc_res):.3f}   | "
            f"{np.mean(hyp_res):.3f}±{np.std(hyp_res):.3f}   | "
            f"p = {p_val:.4f}"
        )

    benchmark_scale_and_memory()
