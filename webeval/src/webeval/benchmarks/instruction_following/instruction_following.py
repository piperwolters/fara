"""
Instruction Following Benchmark (low-level steps).

Loads a JSON of web browsing tasks with high_level, mid_level, and low_level (atomic steps).
Evaluation runs each task by feeding low-level steps one at a time; when the model
signals step completion (stop/terminate), the same browser env is kept and the next
step is fed. Final success is judged against the high-level task using the same
WebVoyager GPT judge as the WebVoyager benchmark.
"""

import json
import os
from typing import List, Dict, Any

from ...benchmark import Benchmark
from ...eval_result import EvalResult
from ...evaluators import (
    compute_aggregate_metrics_gpt_evaluator,
    compute_refusal_metrics,
)
from ...trajectory import FinalAnswer, Trajectory
from ..webvoyager.webvoyager import (
    SYSTEM_PROMPT,
    USER_PROMPT,
)
from autogen_core.components.models import UserMessage
from autogen_core.components import Image as AGImage
import asyncio


def get_low_level_steps(low_level: list | str) -> list:
    """Return a list of step strings from low_level (list or comma-separated string)."""
    if isinstance(low_level, list):
        return [s.strip() for s in low_level if s and str(s).strip()]
    if isinstance(low_level, str):
        return [s.strip() for s in low_level.split(",") if s.strip()]
    return []


class InstructionFollowingBenchmark(Benchmark):
    """
    Loads a JSON of instruction-following tasks with low_level steps.
    Each example has id, high_level, mid_level, low_level (list), and optional web_name, source.
    The system runs by feeding each low-level step in sequence on the same browser session;
    evaluation compares the final outcome to the high-level task (GPT eval).
    """

    def __init__(
        self,
        data_dir: str,
        data_json: str,
        eval_method: str = "gpt_eval",
        model_client=None,
        max_images: int = 30,
    ):
        super().__init__(name="InstructionFollowing", data_dir=data_dir)
        self.data_json = data_json
        if eval_method not in ("exact_match", "gpt_eval"):
            raise ValueError("eval_method must be 'exact_match' or 'gpt_eval'")
        self.eval_method = eval_method
        if eval_method == "gpt_eval" and model_client is None:
            raise ValueError("model_client must be provided for gpt_eval")
        self.model_client = model_client
        self.max_images = max_images
        self.examples = []

    def download_dataset(self) -> None:
        pass

    def load_dataset(self) -> None:
        path = self.data_json
        if not os.path.isabs(path):
            path = os.path.join(self.data_dir, path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict) and "tasks" in data:
            items = data["tasks"]
        else:
            items = list(data.values()) if isinstance(data, dict) else []
        examples = []
        for item in items:
            low_level_raw = item.get("low_level", [])
            low_level_steps = get_low_level_steps(low_level_raw)
            example = {
                "id": item.get("id", ""),
                "web_name": item.get("web_name", item.get("id", "").split("--")[0]),
                "source": item.get("source", "custom"),
                "question": item.get("high_level", ""),
                "high_level": item.get("high_level", ""),
                "mid_level": item.get("mid_level", ""),
                "low_level": low_level_steps,
                "url": item.get("url", "about:blank"),
                "web": item.get("web", ""),
                "set": "instruction_following",
            }
            if not example["question"] or not low_level_steps:
                continue
            examples.append(example)
        self.examples = examples

    def get_split_examples(self, split: str) -> List[Dict[str, Any]]:
        if split and split != "instruction_following":
            return [ex for ex in self.examples if ex.get("set") == split]
        return list(self.examples)

    def evaluator(self, question_data: Dict[str, Any], candidate: Trajectory):
        if self.eval_method == "exact_match":
            raise NotImplementedError("Exact match not implemented for instruction following.")
        if self.eval_method == "gpt_eval":
            verdict, gpt_response_text = asyncio.run(
                self.gpt_evaluator_async(question_data, candidate.answer)
            )
            return verdict, gpt_response_text

    async def gpt_evaluator_async(
        self, question_data: Dict[str, Any], candidate: FinalAnswer
    ):
        """Same judge as WebVoyagerBenchmark.gpt_evaluator_async."""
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
            images = images[-self.max_images:]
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
        metrics = compute_aggregate_metrics_gpt_evaluator(scores)
        if self.model_client is not None:
            refusal_metrics = compute_refusal_metrics(scores, self.model_client)
            metrics.update(refusal_metrics)
        return metrics

    def exec_hash(self) -> str:
        base = os.path.basename(self.data_json) if self.data_json else "instruction_following"
        return f"{super().exec_hash()}_{base}"

    def eval_hash(self) -> str:
        return self.eval_method
