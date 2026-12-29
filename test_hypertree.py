from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hypertree import HyperTreeSearch
from hypertree_sdk import HyperbolicRAG


def test_poincare_ball_constraints():
    """Проверяет, что проектор переводит векторы строго внутрь шара Пуанкаре без NaN."""
    engine = HyperTreeSearch(target_dim=8)
    stats = engine.index_builtin_demo(epochs=30)

    assert stats["nodes"] > 10
    assert stats["edges"] == stats["nodes"] - 1
    assert engine.index_vectors is not None
    assert engine.index_vectors.shape == (stats["nodes"], 8)
    assert not torch.isnan(engine.index_vectors).any()

    c = engine.projector.manifold.c.item()
    sq_norms = torch.sum(engine.index_vectors ** 2, dim=-1)
    assert torch.all(c * sq_norms < 1.0), "Обнаружены точки за границей шара Пуанкаре!"


def test_semantic_retrieval_and_rerank():
    """Проверяет семантический поиск и двухэтапный Coarse-to-Fine реранкинг."""
    engine = HyperTreeSearch(target_dim=8)
    engine.index_builtin_demo(epochs=80)

    results = engine.search("асинхронный веб-фреймворк для REST API", top_k=3, rerank=True)
    assert len(results) == 3
    assert all("title" in r and "distance" in r for r in results)
    titles = [r["title"].lower() for r in results]
    assert any(k in titles for k in ["fastapi", "webbackend", "python"])


def test_cross_folder_ast_imports_and_sdk(tmp_path):
    """Проверяет кросс-папочные связи AST (v0.2.0), сохранение .htree и работу SDK."""
    pkg_a = tmp_path / "pkg_config"
    pkg_b = tmp_path / "pkg_service"
    pkg_a.mkdir()
    pkg_b.mkdir()

    (pkg_a / "settings.py").write_text(
        "DB_URL = 'postgresql://localhost/db'\n",
        encoding="utf-8",
    )
    (pkg_b / "worker.py").write_text(
        "from pkg_config import settings\n\ndef run_job():\n    '''Executes background job.'''\n    return settings.DB_URL\n",
        encoding="utf-8",
    )

    rag = HyperbolicRAG(dim=4)
    stats = rag.ingest_folder(str(tmp_path), epochs=30)
    assert stats["nodes"] >= 4
    assert stats["cross_folder_edges"] >= 1

    index_file = tmp_path / "test_v2.htree"
    rag.save(str(index_file))
    assert index_file.exists()

    loaded_rag = HyperbolicRAG.load(str(index_file))
    context = loaded_rag.get_context("Executes background job", top_k=2)
    assert "run_job" in context or "worker.py" in context
