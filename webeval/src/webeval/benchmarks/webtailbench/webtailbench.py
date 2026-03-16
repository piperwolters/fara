"""
WebTailBench benchmark: same evaluation flow as WebVoyager but loads tasks from
a WebTail-style JSON (array of {benchmark, id, task_summary}).
Uses the same GPT-based judge as WebVoyager.
"""

import json
import os
import random
import asyncio
from typing import List, Dict, Any

from ...benchmark import Benchmark
from ...eval_result import EvalResult
from ...utils import load_json
from ...evaluators import (
    compute_aggregate_metrics_gpt_evaluator,
    filter_no_answer_no_error,
    safe_mean,
    compute_refusal_metrics,
)
from ...trajectory import FinalAnswer, Trajectory
from ..webvoyager.webvoyager import (
    SYSTEM_PROMPT,
    USER_PROMPT,
)
from autogen_core.components.models import UserMessage
from autogen_core.components import Image as AGImage


class WebTailBenchBenchmark(Benchmark):
    """
    Loads a WebTailBench JSON (array of {benchmark, id, task_summary}),
    runs the same WebSurfer flow as WebVoyager, and evaluates with the same GPT judge.
    """

    def __init__(
        self,
        data_dir: str,
        data_json: str,
        eval_method: str = "gpt_eval",
        model_client=None,
        max_images: int = 30,
        subset: str = "full",
        seed_val: int = 42,
    ):
        super().__init__(name="WebTailBench", data_dir=data_dir)
        if eval_method not in ("exact_match", "gpt_eval"):
            raise ValueError("eval_method must be 'exact_match' or 'gpt_eval'")
        self.eval_method = eval_method
        if eval_method == "gpt_eval" and model_client is None:
            raise ValueError("model_client must be provided for gpt_eval")
        self.model_client = model_client
        self.data_json = data_json
        self.max_images = max_images
        self.subset = subset
        self.seed_val = seed_val
        self.examples = []

    def download_dataset(self) -> None:
        pass

    def load_dataset(self) -> None:
        path = self.data_json
        if not os.path.isabs(path):
            path = os.path.join(self.data_dir, path)
        with open(path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        if not isinstance(tasks, list):
            tasks = list(tasks.values()) if isinstance(tasks, dict) else []

        examples = []
        for task in tasks:
            ex = {
                "id": f"{task['benchmark']}_{task['id']}" if task.get("benchmark") else task["id"],
                "web_name": task.get("web_name", task.get("benchmark", "webtailbench")),
                "question": task.get("task_summary", task.get("question", "")),
                "benchmark": task.get("benchmark", "webtailbench"),
                "url": task.get("url", "about:blank"),
                "web": task.get("web", ""),
                "set": "webtailbench",
            }
            if not ex["question"]:
                continue
            examples.append(ex)

        if self.subset in ("full", "mini", "micro", "nano"):
            subset_to_size = dict(
                full=len(examples),
                mini=min(200, len(examples)),
                micro=min(20, len(examples)),
                nano=min(2, len(examples)),
            )
            random.seed(self.seed_val)
            examples = random.sample(examples, subset_to_size[self.subset])
        elif self.subset and self.subset.split("_")[0] == "range":
            start, end = self.subset.split("_")[1:]
            examples = examples[int(start) : int(end)]
        elif self.subset:
            examples = [ex for ex in examples if ex.get("benchmark") == self.subset]

        self.examples = examples
        print(f"Loaded {len(self.examples)} examples for WebTailBench benchmark.")

    def get_split_examples(self, split: str) -> List[Dict[str, Any]]:
        if split != "webtailbench":
            return [ex for ex in self.examples if ex.get("set") == split]
        return list(self.examples)

    def evaluator(self, question_data: Dict[str, Any], candidate: Trajectory):
        if self.eval_method == "exact_match":
            raise NotImplementedError("Exact match not implemented for WebTailBench.")
        if self.eval_method == "gpt_eval":
            verdict, gpt_response_text = asyncio.run(
                self.gpt_evaluator_async(question_data, candidate.answer)
            )
            return verdict, gpt_response_text

    async def gpt_evaluator_async(
        self, question_data: Dict[str, Any], candidate: FinalAnswer
    ):
        """Same judge as WebVoyagerBenchmark."""
        task_content = question_data.get("question", "")
        answer_content = candidate.final_answer
        screenshot_paths = candidate.screenshots
        num_screens = len(screenshot_paths)

        user_prompt_tmp = USER_PROMPT.replace("<task>", task_content)
        user_prompt_tmp = user_prompt_tmp.replace("<answer>", answer_content)
        user_prompt_tmp = user_prompt_tmp.replace("<num>", str(num_screens))

        images = []
        for path in screenshot_paths:
            image = AGImage.from_file(path)
            images.append(image)
        if len(images) > self.max_images:
            images = images[-self.max_images :]

        if len(images) > 0:
            user_message = [user_prompt_tmp]
            user_message.extend(images)
        else:
            user_message = user_prompt_tmp

        messages = [
            UserMessage(source="system", content=SYSTEM_PROMPT),
            UserMessage(source="user", content=user_message),
            UserMessage(source="user", content="Your verdict:\n."),
        ]
        response = await self.model_client.create(messages)
        assert isinstance(response.content, str)
        gpt_response_text = response.content
        verdict = 0.0
        if "NOT SUCCESS" in gpt_response_text:
            verdict = 0.0
        elif "SUCCESS" in gpt_response_text:
            verdict = 1.0
        else:
            verdict = 0.0
        return verdict, gpt_response_text

    def compute_aggregate_metrics(self, scores: List[EvalResult]) -> Dict[str, Any]:
        filtered_scores = filter_no_answer_no_error(scores)
        id_to_web_name = {
            ex["id"]: ex.get("web_name") for ex in self.examples if "web_name" in ex
        }
        web_name_to_scores = {}
        for score in scores:
            web_name = id_to_web_name.get(score.qid)
            if web_name is not None:
                web_name_to_scores.setdefault(web_name, []).append(score.score)
        accuracy_by_web_name = {
            k: (safe_mean(v), len(v)) for k, v in web_name_to_scores.items()
        }
        accuracy_for_key = {}
        samples_by_key = {}
        for web_name, web_scores in web_name_to_scores.items():
            accuracy_for_key[f"accuracy_{web_name}"] = safe_mean(web_scores)
            samples_by_key[f"samples_{web_name}"] = len(web_scores)

        metrics = compute_aggregate_metrics_gpt_evaluator(scores)
        if self.model_client is not None:
            refusal_metrics = compute_refusal_metrics(scores, self.model_client)
            metrics.update(refusal_metrics)
        metrics["accuracy_by_web_name"] = accuracy_by_web_name
        metrics.update(accuracy_for_key)
        metrics.update(samples_by_key)
        return metrics

    def exec_hash(self) -> str:
        base = os.path.basename(self.data_json) if self.data_json else "webtailbench"
        return f"{super().exec_hash()}_{base}"

    def eval_hash(self) -> str:
        return self.eval_method
