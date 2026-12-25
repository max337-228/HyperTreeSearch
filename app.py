import time
import gradio as gr
from hypertree import HyperTreeSearch
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["axes.unicode_minus"] = False
engine: HyperTreeSearch = None

I18N = {
    "RU": {
        "title": "# 🧩 HyperTree Compressor — плагин сжатия памяти для RAG и LLM\n**Дополнение к существующим векторным пайплайнам:** подключается поверх любой модели эмбеддингов и сжимает индекс в **24–96 раз** за счёт геометрии Пуанкаре.",
        "tab_play": "⚡ Песочница: До и После плагина",
        "tab_calc": "📉 Профайлер памяти (RAM & Скорость)",
        "tab_code": "🔌 Подключение в код (Adapters)",
        "cfg_head": "### 1. Параметры сжатия плагина",
        "dim_lbl": "Целевая размерность плагина (вместо 384D)",
        "dim_info": "8D = сжатие в 48 раз без потери смысла",
        "init_btn": "Инициализировать плагин на тестовом графе знаний",
        "init_wait": "*Нажмите кнопку выше, чтобы загрузить тестовый граф и сжать его.*",
        "diff_head": "### 2. Проверка качества: Стандартный RAG (384D) vs Наш плагин (Пуанкаре)",
        "q_lbl": "Тестовый запрос от пользователя к вашей LLM",
        "q_ph": "Например: быстрый асинхронный сервер и REST API",
        "run_q": "Сравнить выдачу",
        "left_col": "#### 📦 Без плагина: Обычный Евклид (384D)\n*Занимает 100% RAM*",
        "right_col": "#### 🚀 С плагином: Шар Пуанкаре\n*Сжато в 48x раз*",
        "calc_head": "### Симулятор нагрузки: сколько RAM сэкономит плагин в вашем проекте?",
        "docs_slider": "Размер вашей базы знаний (количество чанков / документов)",
        "calc_btn": "Рассчитать экономию ресурсов",
        "code_head": "### Встраивание плагина в популярные ИИ-стеки",
    },
    "EN": {
        "title": "# 🧩 HyperTree Compressor — Memory Compression Plugin for RAG & LLM\n**Drop-in add-on for existing vector pipelines:** wraps around any embedding model and compresses hierarchical indexes by **24x–96x** using Poincaré geometry.",
        "tab_play": "⚡ Playground: Before vs After Plugin",
        "tab_calc": "📉 Resource Profiler (RAM & Latency)",
        "tab_code": "🔌 Integration Adapters",
        "cfg_head": "### 1. Plugin Compression Settings",
        "dim_lbl": "Target Poincaré Dimension (instead of 384D)",
        "dim_info": "8D = 48x memory compression",
        "init_btn": "Initialize Plugin on Sample Knowledge Graph",
        "init_wait": "*Click above to load and compress the sample knowledge graph.*",
        "diff_head": "### 2. Retrieval Parity Check: Standard RAG (384D) vs Plugin (Poincaré)",
        "q_lbl": "Test user query to your LLM pipeline",
        "q_ph": "e.g., fast asynchronous web server and REST API",
        "run_q": "Compare Retrieval",
        "left_col": "#### 📦 Baseline: Standard Euclidean (384D)\n*100% RAM footprint*",
        "right_col": "#### 🚀 With Plugin: Poincaré Ball\n*48x compressed*",
        "calc_head": "### Scale Simulator: How much RAM does the plugin save in production?",
        "docs_slider": "Knowledge base size (number of text chunks / documents)",
        "calc_btn": "Calculate Resource Savings",
        "code_head": "### Drop-in Integration with Popular AI Stacks",
    },
}

def init_plugin(dim: int, lang: str):
    global engine
    t0 = time.perf_counter()
    engine = HyperTreeSearch(target_dim=int(dim))
    stats = engine.index_builtin_demo(epochs=300)
    dt = time.perf_counter() - t0
    metrics = engine.evaluate_vs_pca()

    if lang == "EN":
        status = (
            f"✅ **Plugin Active** (`{dt:.1f}s` calibration) | "
            f"**Compression:** `384D -> {dim}D` (**{stats['ratio']}x smaller**) | "
            f"**Tree Recall@3:** `{metrics['poincare_recall']*100:.1f}%` (vs `{metrics['pca_recall']*100:.1f}%` for Euclidean PCA)"
        )
        right_hdr = f"#### 🚀 With Plugin: Poincaré Ball ({dim}D)\n*{stats['ratio']}x RAM saved*"
    else:
        status = (
            f"✅ **Плагин активен** (калибровка `{dt:.1f} сек`) | "
            f"**Сжатие:** `384D -> {dim}D` (**в {stats['ratio']}x раз меньше**) | "
            f"**Точность дерева Recall@3:** `{metrics['poincare_recall']*100:.1f}%` (против `{metrics['pca_recall']*100:.1f}%` у обычного PCA)"
        )
        right_hdr = f"#### 🚀 С плагином: Шар Пуанкаре ({dim}D)\n*Сжато в {stats['ratio']}x раз*"

    return status, right_hdr

def compare_retrieval(query: str, lang: str):
    if engine is None or engine.index_vectors is None:
        msg = "⚠️ Initialize the plugin in Step 1 first." if lang == "EN" else "⚠️ Сначала инициализируйте плагин в Шаге 1."
        return msg, msg
    if not query.strip():
        return "", ""

    # 1. Поиск в тяжёлом исходном пространстве (384D Евклид / Косинусное сходство)
    q_emb = engine.encoder.encode([query], convert_to_tensor=True).clone().detach()
    raw_norm = engine.raw_embs / engine.raw_embs.norm(dim=1, keepdim=True)
    q_norm = q_emb / q_emb.norm(dim=1, keepdim=True)
    cos_sim = torch.mm(q_norm, raw_norm.T).squeeze(0).cpu().numpy()
    euc_top = np.argsort(-cos_sim)[:3]

    # 2. Поиск через наш сжатый плагин (Пуанкаре)
    hyp_hits = engine.search(query, top_k=3)

    euc_lines = []
    for rank, idx in enumerate(euc_top, 1):
        node = engine.nodes[idx]
        euc_lines.append(f"**{rank}. `{node['title']}`** *(sim: {cos_sim[idx]:.2f})*\n> {node['text'][:110]}...\n")

    hyp_lines = []
    for rank, h in enumerate(hyp_hits, 1):
        hyp_lines.append(f"**{rank}. `{h['title']}`** *(dist: {h['distance']:.2f})*\n> {h['snippet'][:110]}...\n")

    return "\n".join(euc_lines), "\n".join(hyp_lines)

def simulate_scale(num_docs: int, dim: int, lang: str):
    # float32 = 4 байта на координату
    raw_mb = (num_docs * 384 * 4) / (1024 * 1024)
    hyp_mb = (num_docs * dim * 4) / (1024 * 1024)
    ratio = 384 / dim

    fig, ax = plt.subplots(figsize=(6.0, 3.5), dpi=110)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    labels = ["Standard RAG (384D)", f"HyperTree Plugin ({dim}D)"] if lang == "EN" else ["Обычный RAG (384D)", f"Плагин Пуанкаре ({dim}D)"]
    values = [raw_mb, hyp_mb]
    bars = ax.bar(labels, values, color=["#cbd5e1", "#6366f1"], width=0.4)

    ylabel = "RAM Usage (MB)" if lang == "EN" else "Потребление RAM (МБ)"
    title = f"Memory Footprint for {num_docs:,} chunks" if lang == "EN" else f"Затраты оперативной памяти на {num_docs:,} документов"
    ax.set_ylabel(ylabel, color="#475569", fontsize=9.5)
    ax.set_title(title, color="#334155", fontsize=10.5, pad=10)
    ax.set_ylim(0, max(values) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(values) * 0.03, f"{v:.1f} MB",
                ha="center", fontweight="bold", color="#334155", fontsize=10)
    plt.tight_layout()

    if lang == "EN":
        report = (
            f"### 💾 Resource Savings Report ({num_docs:,} chunks)\n"
            f"- **Without plugin (384D):** `{raw_mb:.1f} MB` of RAM\n"
            f"- **With HyperTree plugin ({dim}D):** **`{hyp_mb:.1f} MB`** of RAM\n"
            f"- **Net RAM Saved:** **`{raw_mb - hyp_mb:.1f} MB`** (**{ratio:.0f}x reduction**)\n\n"
            f"*Allows running large knowledge bases on edge devices, laptops, or alongside local LLMs without out-of-memory errors.*"
        )
    else:
        report = (
            f"### 💾 Отчёт об экономии ресурсов ({num_docs:,} документов)\n"
            f"- **Без плагина (384D):** `{raw_mb:.1f} МБ` оперативной памяти\n"
            f"- **С плагином HyperTree ({dim}D):** **`{hyp_mb:.1f} МБ`** оперативной памяти\n"
            f"- **Сэкономлено RAM:** **`{raw_mb - hyp_mb:.1f} МБ`** (**сжатие в {ratio:.0f}x раз**)\n\n"
            f"*Позволяет держать крупные базы знаний прямо в памяти ноутбука или смартфона рядом с локальной нейросетью.*"
        )
    return report, fig

import torch

soft_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate",
    radius_size="lg",
)

with gr.Blocks(theme=soft_theme, title="HyperTree Compressor Plugin") as demo:
    with gr.Row():
        with gr.Column(scale=5):
            title_md = gr.Markdown(I18N["RU"]["title"])
        with gr.Column(scale=1):
            lang_switch = gr.Radio(["RU", "EN"], value="RU", label="Language / Язык")

    with gr.Tabs() as tabs:
        # ВКЛАДКА 1: СРАВНЕНИЕ ВЫДАЧИ ДО И ПОСЛЕ ПЛАГИНА
        with gr.Tab(I18N["RU"]["tab_play"]) as t1:
            cfg_md = gr.Markdown(I18N["RU"]["cfg_head"])
            with gr.Row():
                dim_sl = gr.Slider(4, 32, value=8, step=4, label=I18N["RU"]["dim_lbl"], info=I18N["RU"]["dim_info"], scale=3)
                init_btn = gr.Button(I18N["RU"]["init_btn"], variant="primary", scale=2)
            status_bar = gr.Markdown(I18N["RU"]["init_wait"])

            gr.Markdown("---")
            diff_md = gr.Markdown(I18N["RU"]["diff_head"])
            with gr.Row():
                q_input = gr.Textbox(label=I18N["RU"]["q_lbl"], placeholder=I18N["RU"]["q_ph"], scale=4)
                run_btn = gr.Button(I18N["RU"]["run_q"], variant="primary", scale=1)

            gr.Examples(
                examples=[
                    ["библиотека для красивых графиков и диаграмм"],
                    ["fast asynchronous web server and REST API"],
                    ["инструменты для тестирования качества кода"],
                ],
                inputs=q_input,
                label="Примеры запросов / Test queries:",
            )

            with gr.Row():
                with gr.Column():
                    left_hdr = gr.Markdown(I18N["RU"]["left_col"])
                    left_out = gr.Markdown()
                with gr.Column():
                    right_hdr = gr.Markdown(I18N["RU"]["right_col"])
                    right_out = gr.Markdown()

        # ВКЛАДКА 2: КАЛЬКУЛЯТОР RAM ДЛЯ ПРОДАКШЕНА
        with gr.Tab(I18N["RU"]["tab_calc"]) as t2:
            calc_md = gr.Markdown(I18N["RU"]["calc_head"])
            with gr.Row():
                docs_sl = gr.Slider(1000, 500000, value=100000, step=1000, label=I18N["RU"]["docs_slider"], scale=3)
                calc_btn = gr.Button(I18N["RU"]["calc_btn"], variant="primary", scale=1)
            with gr.Row():
                calc_report = gr.Markdown()
                calc_plot = gr.Plot(show_label=False)

        # ВКЛАДКА 3: АДАПТЕРЫ ДЛЯ РАЗРАБОТЧИКОВ
        with gr.Tab(I18N["RU"]["tab_code"]) as t3:
            code_md = gr.Markdown(I18N["RU"]["code_head"])
            with gr.Tabs():
                with gr.Tab("1. Python SDK (3 lines)"):
                    gr.Markdown(
                        "```python\n"
                        "from hypertree_sdk import HyperbolicRAG\n\n"
                        "# Подключаем поверх вашей папки с документами\n"
                        "rag = HyperbolicRAG(dim=8)  # 48x сжатие\n"
                        "rag.ingest_folder('./docs')\n"
                        "context = rag.get_context('How does Poincare ball work?')\n"
                        "```"
                    )
                with gr.Tab("2. LangChain / LlamaIndex Retriever"):
                    gr.Markdown(
                        "```python\n"
                        "# Использование как лёгкого ретривера в пайплайне LLM\n"
                        "class HyperbolicRetriever:\n"
                        "    def __init__(self, index_path: str):\n"
                        "        self.rag = HyperbolicRAG.load(index_path)\n\n"
                        "    def invoke(self, query: str) -> str:\n"
                        "        return self.rag.get_context(query, top_k=3)\n"
                        "```"
                    )
                with gr.Tab("3. LLM Function Calling (Tool)"):
                    gr.Markdown(
                        "```python\n"
                        "# Передаём сжатый индекс как инструмент для ИИ-агента (OpenAI / GigaChat / Ollama)\n"
                        "tools = [rag.as_llm_tool_schema()]\n"
                        "```"
                    )

    def on_lang_change(lang):
        t = I18N[lang]
        return (
            t["title"],
            gr.update(label=t["tab_play"]),
            gr.update(label=t["tab_calc"]),
            gr.update(label=t["tab_code"]),
            t["cfg_head"],
            gr.update(label=t["dim_lbl"], info=t["dim_info"]),
            gr.update(value=t["init_btn"]),
            t["init_wait"],
            t["diff_head"],
            gr.update(label=t["q_lbl"], placeholder=t["q_ph"]),
            gr.update(value=t["run_q"]),
            t["left_col"],
            t["right_col"],
            t["calc_head"],
            gr.update(label=t["docs_slider"]),
            gr.update(value=t["calc_btn"]),
            t["code_head"],
        )

    lang_switch.change(
        on_lang_change,
        inputs=[lang_switch],
        outputs=[
            title_md, t1, t2, t3, cfg_md, dim_sl, init_btn, status_bar,
            diff_md, q_input, run_btn, left_hdr, right_hdr,
            calc_md, docs_sl, calc_btn, code_md,
        ],
    )

    init_btn.click(init_plugin, inputs=[dim_sl, lang_switch], outputs=[status_bar, right_hdr])
    run_btn.click(compare_retrieval, inputs=[q_input, lang_switch], outputs=[left_out, right_out])
    q_input.submit(compare_retrieval, inputs=[q_input, lang_switch], outputs=[left_out, right_out])
    calc_btn.click(simulate_scale, inputs=[docs_sl, dim_sl, lang_switch], outputs=[calc_report, calc_plot])

if __name__ == "__main__":
    demo.launch()
