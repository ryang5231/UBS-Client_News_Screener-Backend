from pathlib import Path
import os
import sys
from dotenv import load_dotenv
import deepeval

from deepeval import evaluate
from deepeval.confident.types import ConfidentApiError
from deepeval.dataset import EvaluationDataset
from deepeval.test_case import LLMTestCase
from tests.evaluation_utils import (
    update_goldens_with_expected_outputs,
    EvaluationConfig,
)

# Load environment variables FIRST
load_dotenv()

# Project root = parent of apps/
PROJECT_ROOT = Path.cwd().resolve().parents[0]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.common.paths import ensure_apps_in_path  # noqa: E402

ensure_apps_in_path()

from apps.common.enums import EvaluationMetric  # noqa: E402

dataset_alias = os.environ.get("DEEPEVAL_DATASET_ADVISORY")
deepeval.login(os.environ.get("CONFIDENT_API_KEY_ADVISORY"))
try:
    advisory_dataset = EvaluationDataset()
    advisory_dataset.pull(alias=dataset_alias)
except ConfidentApiError:
    advisory_dataset = None

print("Generating expected outputs using DeepSeek Terminus...")
updated_goldens = update_goldens_with_expected_outputs(
    referer=PROJECT_ROOT.name, dataset=advisory_dataset
)
# Create new dataset with the new updated goldens only
if updated_goldens:
    updated_dataset = EvaluationDataset(goldens=updated_goldens)
    print("Pushing updated dataset to Confident AI...")
    updated_dataset.push(alias=dataset_alias)
    print("Dataset updated successfully!")

# Load the dataset with all expected outputs filled up
updated_dataset = EvaluationDataset()
updated_dataset.pull(alias=dataset_alias)
updated_goldens = updated_dataset.goldens

for golden in updated_goldens:
    if golden.expected_output:
        updated_dataset.add_test_case(
            LLMTestCase(
                input=golden.input,
                expected_output=golden.expected_output,
                actual_output=golden.actual_output,
            )
        )


# @pytest.mark.parametrize("test_case", updated_dataset)
# def test_advisory(test_case: LLMTestCase):
#     selected_metrics = [
#                         EvaluationMetric.ADVISORY_COMPLETENESS,
#                         EvaluationMetric.ADVISORY_CORRECTNESS,
#                         EvaluationMetric.ANS_RELEVANCY
#                         ]
#     evals = EvaluationConfig()
#     metrics_list = []
#     for metric in selected_metrics:
#         metrics_list.append(evals.create_metric(metric))
#     assert_test(test_case, metrics=metrics_list)


# raw testing
selected_metrics = [
    EvaluationMetric.ADVISORY_COMPLETENESS,
    EvaluationMetric.ADVISORY_CORRECTNESS,
    EvaluationMetric.ANS_RELEVANCY,
]
evals = EvaluationConfig()
metrics_list = []
for metric in selected_metrics:
    metrics_list.append(evals.create_metric(metric))
results = evaluate(test_cases=updated_dataset.test_cases, metrics=metrics_list)
