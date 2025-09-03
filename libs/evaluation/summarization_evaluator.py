import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import textstat
import torch
import transformers
import yaml
from bert_score import score as bert_score
from tqdm import tqdm
from transformers import BertForSequenceClassification, BertTokenizer

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
transformers.logging.set_verbosity_error()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "libs" / "evaluation"
CONFIGS_DIR = EVAL_DIR / "configs"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


class SummarizationEvaluator:
    """
    Reference-free summarization evaluation:

      - FactCC (factual_consistency)
      - BERTScore vs source (semantic_similarity)
      - Redundancy (unique n-gram ratio, configurable n)
      - Readability (Flesch-Kincaid)
      - Length & Compression ratio

    Input file can be JSONL (one object per line) OR JSON (array or single object).
    Field names are configurable via YAML under input.fields (supports dotted paths).
    """

    def __init__(self, config_path: str):
        # --- Load config ---
        full_path = CONFIGS_DIR / config_path

        with open(full_path, "r") as cf:
            config = yaml.safe_load(cf)
        self.config = config or {}

        # --- Setup logging ---
        log_cfg = self.config.get("logging", {}) or {}
        self.logger = self._setup_logger(
            level_str=log_cfg.get("level", "INFO"),
            log_file=log_cfg.get("file"),
        )
        self.progress_every = int(log_cfg.get("progress_every", 100))
        self.logger.info(f"Loaded config from {config_path}")

        # --- Runtime device (default cpu) ---
        rt = self.config.get("runtime", {}) or {}
        self.device_str = str(rt.get("device", "cpu"))
        if self.device_str.startswith("cuda") and not torch.cuda.is_available():
            self.logger.warning("CUDA not available; falling back to CPU.")
            self.device_str = "cpu"
        self.device = torch.device(self.device_str)
        self.bs_batch_size = rt.get("bertscore_batch_size", None)

        # --- IO paths ---
        in_cfg = self.config.get("input", {}) or {}
        raw_input_path = self.config.get("input_path") or in_cfg.get("file")
        if raw_input_path:
            raw_input_path = Path(raw_input_path)
            if not raw_input_path.is_absolute():
                raw_input_path = PROJECT_ROOT / raw_input_path
        self.input_path = raw_input_path
        out_cfg = self.config.get("output", {}) or {}
        self.output_model_path = out_cfg.get("summary_table") or out_cfg.get(
            "summary_table_file"
        )
        if self.output_model_path:
            self.output_model_path = (PROJECT_ROOT / self.output_model_path).resolve()
        self.output_example_path = out_cfg.get("example_details") or out_cfg.get(
            "per_example_file"
        )
        if self.output_example_path:
            self.output_example_path = (
                PROJECT_ROOT / self.output_example_path
            ).resolve()
        self.output_example_enabled = out_cfg.get("per_example", True)

        # --- Field mapping (supports dotted paths) ---
        fields = in_cfg.get("fields", {}) or {}
        self.f_id = fields.get("id", "article_id")
        self.f_article = fields.get("article", "raw_article")
        self.f_summary = fields.get("summary", "generated_summary")
        self.f_model = fields.get("model_name", "model_name")

        # --- Metric config/toggles ---
        m = self.config.get("metrics", {}) or {}

        fact_cfg = m.get("factual_consistency", False)
        if isinstance(fact_cfg, dict):
            self.use_factcc = True
            self.fact_method = str(fact_cfg.get("method", "FactCC")).strip()
        else:
            self.use_factcc = bool(fact_cfg)
            self.fact_method = "FactCC"

        sem_cfg = m.get("semantic_similarity", False)
        if isinstance(sem_cfg, dict):
            self.use_bertscore = True
            self.bs_lang = str(sem_cfg.get("language", "en"))
            self.bs_model_type = sem_cfg.get("model_type")
        else:
            self.use_bertscore = bool(sem_cfg)
            self.bs_lang = "en"
            self.bs_model_type = None

        red_cfg = m.get("redundancy", False)
        if isinstance(red_cfg, dict):
            self.use_redundancy = True
            self.redundancy_n = max(int(red_cfg.get("ngram", 2)), 1)
        else:
            self.use_redundancy = bool(red_cfg)
            self.redundancy_n = 2

        self.use_readability = bool(m.get("readability", False))
        self.use_length = bool(m.get("length", False))
        self.use_compression = bool(m.get("compression_ratio", False))

        if "qa_coverage" in m and m.get("qa_coverage"):
            self.logger.warning(
                "`qa_coverage` (QuestEval) is not supported in this build; ignoring it."
            )

        enabled = [
            name
            for name, flag in [
                ("FactCC", self.use_factcc),
                ("BERTScore", self.use_bertscore),
                (f"Redundancy(n={self.redundancy_n})", self.use_redundancy),
                ("Readability", self.use_readability),
                ("Length", self.use_length),
                ("Compression", self.use_compression),
            ]
            if flag
        ]
        self.logger.info(
            f"Enabled metrics: {', '.join(enabled) if enabled else 'None'}"
        )

        # --- Initialize tools/models ---
        self.factcc_tokenizer = None
        self.factcc_model = None
        self.correct_label_idx: Optional[int] = None
        if self.use_factcc:
            if self.fact_method.lower() != "factcc":
                self.logger.warning(
                    f"Only FactCC is implemented; got '{self.fact_method}'. Falling back to FactCC."
                )
            model_name = "manueldeprada/FactCC"
            self.logger.info(f"Loading FactCC model: {model_name}")
            try:
                self.factcc_tokenizer = BertTokenizer.from_pretrained(model_name)
                self.factcc_model = BertForSequenceClassification.from_pretrained(
                    model_name
                )
                self.factcc_model.to(self.device)
                self.logger.info(f"FactCC loaded on device: {self.device}")
                id2label = getattr(self.factcc_model.config, "id2label", {})
                self.correct_label_idx = None
                for idx, label in id2label.items():
                    if str(label).upper() == "CORRECT":
                        self.correct_label_idx = int(idx)
                        break
                if self.correct_label_idx is None:
                    self.correct_label_idx = 1
                    self.logger.warning(
                        "Could not detect 'CORRECT' label; defaulting to index=1."
                    )
            except Exception as e:
                self.logger.exception(f"Failed to load FactCC: {e}")
                self.use_factcc = False

        if self.use_bertscore:
            if self.bs_model_type:
                self.logger.info(
                    f"BERTScore enabled with model_type={self.bs_model_type} device={self.device_str}"
                )
            else:
                self.logger.info(
                    f"BERTScore enabled with lang={self.bs_lang} device={self.device_str}"
                )

    # ----------------- helpers -----------------
    def _setup_logger(
        self, level_str: str = "INFO", log_file: Optional[str] = None
    ) -> logging.Logger:
        logger = logging.getLogger(self.__class__.__name__)
        logger.setLevel(getattr(logging, level_str.upper(), logging.INFO))
        if not logger.handlers:
            fmt = logging.Formatter(
                "[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
                datefmt="%H:%M:%S",
            )
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            logger.addHandler(sh)
            if log_file:
                fh = logging.FileHandler(log_file)
                fh.setFormatter(fmt)
                logger.addHandler(fh)
        return logger

    @staticmethod
    def _get_nested_from_row(row: pd.Series, dotted_path: str) -> Any:
        """Fetch nested value from a pandas row using dotted path (e.g., 'summary.summary_text')."""
        parts = dotted_path.split(".")
        cur: Any = row
        for p in parts:
            if isinstance(cur, pd.Series):
                if p not in cur:
                    return None
                cur = cur[p]
            elif isinstance(cur, dict):
                cur = cur.get(p)
            else:
                return None
        return cur

    def _load_input_df(self, path: str) -> pd.DataFrame:
        """Load JSONL or JSON (array or single object) robustly."""
        try:
            df = pd.read_json(path, lines=True)
            if len(df) > 0:
                self.logger.info("Loaded as JSONL with %d rows.", len(df))
                return df
        except Exception:
            pass
        # Fallback to JSON
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k in ("documents", "items", "results"):
                if isinstance(data.get(k), list):
                    data = data[k]
                    break
            if isinstance(data, dict):
                data = [data]
        if not isinstance(data, list):
            raise ValueError("Input JSON must be an array/object or JSONL.")
        df = pd.DataFrame(data)
        self.logger.info("Loaded as JSON array/object with %d rows.", len(df))
        return df

    # ----------------- main -----------------
    def evaluate(self):
        self.logger.info(f"Reading input: {self.input_path}")
        data = self._load_input_df(self.input_path)
        n_rows = len(data)
        self.logger.info(f"Dataset size: {n_rows} rows")

        example_results: List[Dict[str, Any]] = []

        for idx, row in tqdm(
            data.iterrows(), total=n_rows, desc="Evaluating", unit="example"
        ):
            # Extract mapped fields (supports nested/dotted paths)
            doc_id = self._get_nested_from_row(row, self.f_id)
            article = self._get_nested_from_row(row, self.f_article) or ""
            summary = self._get_nested_from_row(row, self.f_summary) or ""
            model_name = self._get_nested_from_row(row, self.f_model) or "unknown"

            if not article or not summary:
                self.logger.warning(
                    f"Skipping id={doc_id} due to missing article/summary."
                )
                continue

            result: Dict[str, Any] = {"article_id": doc_id, "model_name": model_name}

            # FactCC
            if self.use_factcc:
                try:
                    inputs = self.factcc_tokenizer(
                        article,
                        summary,
                        max_length=512,
                        padding="max_length",
                        truncation="only_first",
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        logits = self.factcc_model(**inputs).logits
                    probs = torch.softmax(logits, dim=1)
                    result["factcc_score"] = float(
                        probs[0, self.correct_label_idx].item()
                    )
                except Exception as e:
                    self.logger.exception(f"FactCC failed (id={doc_id}): {e}")

            # BERTScore vs source
            if self.use_bertscore:
                try:
                    bs_kwargs = {"verbose": False, "device": self.device_str}
                    if self.bs_model_type:
                        _, _, F = bert_score(
                            [summary],
                            [article],
                            model_type=self.bs_model_type,
                            batch_size=self.bs_batch_size,
                            **bs_kwargs,
                        )
                    else:
                        _, _, F = bert_score(
                            [summary],
                            [article],
                            lang=self.bs_lang,
                            batch_size=self.bs_batch_size,
                            **bs_kwargs,
                        )
                    result["bertscore_F1"] = float(F[0])
                except Exception as e:
                    self.logger.exception(f"BERTScore failed (id={doc_id}): {e}")

            # Redundancy (unique n-gram ratio)
            if self.use_redundancy:
                try:
                    n = self.redundancy_n
                    tokens = summary.split()
                    total = max(len(tokens) - n + 1, 0)
                    uniq_ratio = (
                        1.0
                        if total == 0
                        else len({tuple(tokens[i : i + n]) for i in range(total)})
                        / total
                    )
                    result[f"unique_{n}gram_ratio"] = float(uniq_ratio)
                except Exception as e:
                    self.logger.exception(f"Redundancy calc failed (id={doc_id}): {e}")

            # Readability
            if self.use_readability:
                try:
                    result["fk_grade"] = float(textstat.flesch_kincaid_grade(summary))
                except Exception as e:
                    self.logger.exception(f"Readability failed (id={doc_id}): {e}")

            # Length & compression
            if self.use_length or self.use_compression:
                try:
                    s_len = len(summary.split())
                    a_len = max(len(article.split()), 1)
                    if self.use_length:
                        result["summary_length"] = int(s_len)
                    if self.use_compression:
                        result["compression_ratio"] = float(s_len / a_len)
                except Exception as e:
                    self.logger.exception(
                        f"Length/compression failed (id={doc_id}): {e}"
                    )

            example_results.append(result)

        # Build DataFrames
        results_df = pd.DataFrame(example_results)
        if results_df.empty:
            self.logger.error("No results to aggregate (results_df is empty).")
            return

        model_grouped = results_df.groupby("model_name", as_index=False).mean(
            numeric_only=True
        )

        # Save outputs
        if self.output_model_path:
            Path(self.output_model_path).parent.mkdir(parents=True, exist_ok=True)
            model_grouped.to_csv(self.output_model_path, index=False)
            self.logger.info(f"Saved per-model summary to {self.output_model_path}")
        else:
            self.logger.warning(
                "No output path configured for per-model summary_table."
            )

        if self.output_example_enabled and self.output_example_path:
            Path(self.output_example_path).parent.mkdir(parents=True, exist_ok=True)
            results_df.to_csv(self.output_example_path, index=False)
            self.logger.info(f"Saved per-example details to {self.output_example_path}")
        else:
            self.logger.info("Per-example details not requested or no path set.")

        try:
            self.logger.info(
                f"Finished. Models evaluated: {model_grouped['model_name'].nunique()}"
            )
        except Exception:
            self.logger.info("Finished.")
