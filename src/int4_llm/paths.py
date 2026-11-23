from pathlib import Path


def find_project_root(current_path: Path) -> Path:
    for parent in [current_path, *current_path.parents]:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Project root not found")


PROJECT_ROOT = find_project_root(Path(__file__).resolve())

# Результаты экспериментов: CSV, PPL, снимки окружения (коммитятся)
RESULTS_DIR = PROJECT_ROOT / 'results'
BENCHMARK_RESULTS_DIR = RESULTS_DIR / 'benchmarks'
GEMM_RESULTS_DIR = RESULTS_DIR / 'gemm'
PERPLEXITY_RESULTS_DIR = RESULTS_DIR / 'perplexity'
ENVIRONMENT_RESULTS_DIR = RESULTS_DIR / 'environment'
QUANTIZATION_RESULTS_DIR = RESULTS_DIR / 'quantization'
QUANTIZE_KERNEL_RESULTS_DIR = RESULTS_DIR / 'quantize_kernel'

# Отчёты по этапам
REPORTS_DIR = PROJECT_ROOT / 'reports' / 'task_reports'

# Конфигурации экспериментов
CONFIGS_DIR = PROJECT_ROOT / 'configs'

# Веса моделей и HF-кэш (gitignored)
MODELS_DIR = PROJECT_ROOT / 'models'
HF_HOME_DIR = MODELS_DIR / 'hf'
QUANTIZED_MODELS_DIR = MODELS_DIR / 'checkpoints'
QUANTIZED_CHECKPOINT_NAME = 'llama_3_2_1b_int4_g128.pt'

for directory in (RESULTS_DIR, BENCHMARK_RESULTS_DIR, GEMM_RESULTS_DIR,
                  PERPLEXITY_RESULTS_DIR,
                  ENVIRONMENT_RESULTS_DIR, QUANTIZATION_RESULTS_DIR,
                  QUANTIZE_KERNEL_RESULTS_DIR,
                  REPORTS_DIR, CONFIGS_DIR,
                  MODELS_DIR, HF_HOME_DIR, QUANTIZED_MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
