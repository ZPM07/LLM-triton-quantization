"""Тесты финального этапа: агрегация и рендер графиков, шаги прогона."""

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

from int4_llm.evaluation.plots import (_weight_memory_pairs,
                                       plot_ppl_comparison,
                                       plot_weight_memory)
from int4_llm.paths import RESULTS_DIR

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _load_script(module_name, filename):
    spec = importlib.util.spec_from_file_location(module_name,
                                                  SCRIPTS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _bench_row(layer, method="int4_fused", weight_bytes="128",
               quant_bytes="33"):
    return {"method": method, "layer_name": f"model.layers.0.{layer}",
            "weight_bytes": weight_bytes,
            "total_quantized_bytes": quant_bytes}


def test_weight_memory_pairs_dedups_layers():
    rows = [_bench_row("q_proj"), _bench_row("q_proj"),
            _bench_row("k_proj", quant_bytes="64")]
    assert _weight_memory_pairs(rows) == [("q_proj", 128, 33),
                                          ("k_proj", 128, 64)]


def test_weight_memory_pairs_skips_other_methods_and_incomplete():
    rows = [_bench_row("q_proj", method="bf16_gemm"),
            _bench_row("k_proj", quant_bytes=""),
            _bench_row("v_proj", quant_bytes=None)]
    assert _weight_memory_pairs(rows) == []


def test_build_steps_full_order_and_count():
    steps = _load_script("run_experiments",
                         "run_experiments.py").build_steps(smoke=False)
    assert [Path(step[1]).name for step in steps] == [
        "inspect_model.py", "benchmark_gemm.py", "benchmark_int4_gemm.py",
        "quantize_llama.py", "evaluate_ppl.py", "evaluate_ppl.py",
        "make_plots.py",
    ]
    assert steps[4][2:4] == ["--model", "baseline"]
    assert steps[5][2:4] == ["--model", "int4"]
    assert all(step[0] == sys.executable for step in steps)


def test_build_steps_smoke_short_modes_without_writers():
    steps = _load_script("run_experiments_smoke",
                         "run_experiments.py").build_steps(smoke=True)
    joined = [" ".join(step) for step in steps]
    assert sum("--smoke" in command for command in joined) == 3
    assert sum("--max-batches 2" in command for command in joined) == 2
    assert not any("inspect_model" in command for command in joined)
    assert not any("make_plots" in command for command in joined)


def test_plot_weight_memory_writes_png(tmp_path):
    rows = [_bench_row("q_proj", weight_bytes=str(2**23),
                       quant_bytes=str(2**21)),
            _bench_row("down_proj", weight_bytes=str(2**25),
                       quant_bytes=str(2**23))]
    out = tmp_path / "weight_memory.png"
    plot_weight_memory(rows, out)
    assert out.read_bytes()[:8] == PNG_MAGIC


def test_plot_ppl_comparison_writes_png_with_delta(tmp_path):
    out = tmp_path / "ppl.png"
    plot_ppl_comparison([("baseline BF16", 12.5), ("INT4 (G128)", 16.25)],
                        out)
    assert out.read_bytes()[:8] == PNG_MAGIC


def test_plot_ppl_comparison_single_bar_without_delta(tmp_path):
    out = tmp_path / "ppl_single.png"
    plot_ppl_comparison([("baseline BF16", 12.5)], out)
    assert out.read_bytes()[:8] == PNG_MAGIC


def test_single_row_rejects_multiple_rows(tmp_path):
    make_plots = _load_script("make_plots", "make_plots.py")
    path = tmp_path / "two_rows.csv"
    path.write_text("timestamp,perplexity\n1,12.5\n2,16.2\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="two_rows.csv"):
        make_plots._single_row(path)


@pytest.mark.parametrize("name", ["gemm/int4_gemm_bench.csv",
                                  "perplexity/baseline_ppl.csv",
                                  "perplexity/int4_ppl.csv"])
def test_plot_sources_exist_with_header(name):
    path = RESULTS_DIR / name
    assert path.exists(), f"нет артефакта {name} для графиков"
    with path.open(encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header[0] == "timestamp"
