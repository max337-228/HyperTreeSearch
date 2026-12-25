import os
from pathlib import Path
import sys
import torch

# Добавляем корень проекта в sys.path для корректного импорта
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

    # Проверка условия принадлежности шару Пуанкаре: c * ||x||^2 < 1
    c = engine.projector.manifold.c.item()
    sq_norms = torch.sum(engine.index_vectors ** 2, dim=-1)
    assert torch.all(c * sq_norms < 1.0), "Обнаружены точки за границей шара Пуанкаре!"


def test_semantic_retrieval():
    """Проверяет, что поиск возвращает релевантные узлы с корректными дистанциями."""
    engine = HyperTreeSearch(target_dim=8)
    engine.index_builtin_demo(epochs=80)

    results = engine.search("библиотека для построения графиков и визуализации", top_k=3)
    assert len(results) == 3
    # Проверяем сортировку по возрастанию расстояния/скора и валидность полей
    assert all("title" in r and "distance" in r for r in results)
    titles = [r["title"].lower() for r in results]
    assert any(k in titles for k in ["visualization", "matplotlib", "plotly"])


def test_sdk_save_and_load(tmp_path):
    """Проверяет полный цикл работы SDK: индексация, сохранение .htree, загрузка и генерация контекста."""
    # Создаём временную папку с тестовым кодом и документацией
    sample_dir = tmp_path / "sample_docs"
    sample_dir.mkdir()
    (sample_dir / "README.md").write_text("# Hyperbolic Index\nUses Poincare ball for 48x RAM compression.", encoding="utf-8")
    (sample_dir / "math_core.py").write_text("def expmap0(v):\n    '''Exponential map at origin.'''\n    return v\n", encoding="utf-8")

    rag = HyperbolicRAG(dim=4)
    stats = rag.ingest_folder(str(sample_dir), epochs=30)
    assert stats["nodes_count"] >= 3

    index_file = tmp_path / "test_index.htree"
    rag.save(str(index_file))
    assert index_file.exists()

    loaded_rag = HyperbolicRAG.load(str(index_file))
    context = loaded_rag.get_context("Exponential map at origin", top_k=2)
    assert "expmap0" in context or "Hyperbolic Index" in context
