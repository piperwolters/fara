"""
Standalone OM2W evaluation script that uses the openai client directly,
bypassing the autogen/GracefulRetryClient stack.

Usage:
    python om2w_eval_standalone.py \
        --traj_dir /path/to/om2w_eval_results_30_steps/runs/WebSurfer-fara-30-max_n_images-3/external_model/root/OnlineM2W_Online_Mind2Web_06042025.json/1/traj \
        --eval_oai_config ../webeval/endpoint_configs_o4/dev/config.json \
        --score_threshold 3 \
        --redo_eval
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from openai import AsyncOpenAI
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from webeval.benchmarks.om2w.impl.src.utils import encode_image, extract_predication

EVAL_METHOD = "WebJudge_Online_Mind2Web_eval"
SCORE_THRESHOLD = 3
MAX_IMAGE = 50


def load_benchmark_examples(data_path: Path):
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        ex["task_id"]: {
            "id": ex["task_id"],
            "level": ex["level"],
            "question": ex["confirmed_task"],
            "web": ex["website"],
            "reference_length": ex["reference_length"],
        }
        for ex in raw
    }


def load_actions_from_trajectory_json(traj_path: Path):
    """Load actions and thoughts from trajectory.json (FaraAgent format)."""
    tj = traj_path / "trajectory.json"
    if not tj.exists():
        return [], []
    with open(tj, "r", encoding="utf-8") as f:
        data = json.load(f)

    actions, thoughts = [], []
    for step_key in sorted(data.keys(), key=lambda k: int(k)):
        step = data[step_key]
        action_info = step.get("action")
        if action_info is None:
            continue
        action_output = action_info.get("action_output") or {}
        thought = action_output.get("thought", "")
        action_args = action_output.get("action")
        action_name = action_output.get("action_name", "unknown")

        if action_args is not None and isinstance(action_args, dict):
            action_args["action"] = action_name
            actions.append(json.dumps(action_args))
        elif action_info.get("action_str"):
            actions.append(action_info["action_str"])
        else:
            continue
        thoughts.append(thought)
    return actions, thoughts


def load_screenshots(traj_path: Path):
    """Load screenshot paths from final_answer.json."""
    answer_files = list(traj_path.glob("*_final_answer.json"))
    if not answer_files:
        return [], True
    with open(answer_files[0], "r") as f:
        ans = json.load(f)
    is_aborted = ans.get("is_aborted", False)
    ss = ans.get("screenshots", [])
    paths = [traj_path / s for s in ss]
    return [p for p in paths if p.exists()], is_aborted


# ---------- LLM call helpers (use openai directly) ----------

async def call_llm(client: AsyncOpenAI, model: str, messages, max_retries=5):
    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
            )
            return resp.choices[0].message.content
        except Exception as e:
            wait = 2 ** attempt
            print(f"  LLM call failed (attempt {attempt+1}/{max_retries}): {e}, retrying in {wait}s")
            await asyncio.sleep(wait)
    raise RuntimeError(f"LLM call failed after {max_retries} attempts")


async def identify_key_points(client, model, task):
    system_msg = """You are an expert tasked with analyzing a given task to identify the key points explicitly stated in the task description.

**Objective**: Carefully analyze the task description and extract the critical elements explicitly mentioned in the task for achieving its goal.

**Instructions**:
1. Read the task description carefully.
2. Identify and extract **key points** directly stated in the task description.
   - A **key point** is a critical element, condition, or step explicitly mentioned in the task description.
   - Do not infer or add any unstated elements.
   - Words such as "best," "highest," "cheapest," "latest," "most recent," "lowest," "closest," "highest-rated," "largest," and "newest" must go through the sort function(e.g., the key point should be "Filter by highest").

**Respond with**:
- **Key Points**: A numbered list of the explicit key points for completing this task, one per line, without explanations or additional details."""

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": [{"type": "text", "text": f"Task: {task}"}]},
    ]
    return await call_llm(client, model, messages)


async def judge_image(client, model, task, image_path, key_points):
    system_msg = """You are an expert evaluator tasked with determining whether an image contains information about the necessary steps to complete a task.

**Objective**: Analyze the provided image and decide if it shows essential steps or evidence required for completing the task. Use your reasoning to explain your decision before assigning a score.

**Instructions**:
1. Provide a detailed description of the image, including its contents, visible elements, text (if any), and any notable features.

2. Carefully examine the image and evaluate whether it contains necessary steps or evidence crucial to task completion:  
- Identify key points that could be relevant to task completion, such as actions, progress indicators, tool usage, applied filters, or step-by-step instructions.  
- Does the image show actions, progress indicators, or critical information directly related to completing the task?  
- Is this information indispensable for understanding or ensuring task success?
- If the image contains partial but relevant information, consider its usefulness rather than dismissing it outright.

3. Provide your response in the following format:  
- **Reasoning**: Explain your thought process and observations. Mention specific elements in the image that indicate necessary steps, evidence, or lack thereof.  
- **Score**: Assign a score based on the reasoning, using the following scale:  
    - **1**: The image does not contain any necessary steps or relevant information.  
    - **2**: The image contains minimal or ambiguous information, unlikely to be essential.  
    - **3**: The image includes some relevant steps or hints but lacks clarity or completeness.  
    - **4**: The image contains important steps or evidence that are highly relevant but not fully comprehensive.  
    - **5**: The image clearly displays necessary steps or evidence crucial for completing the task.

Respond with:  
1. **Reasoning**: [Your explanation]  
2. **Score**: [1-5]"""

    jpg_base64_str = encode_image(Image.open(image_path))
    text = f"""**Task**: {task}

**Key Points for Task Completion**: {key_points}

The snapshot of the web page is shown in the image."""

    messages = [
        {"role": "system", "content": system_msg},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg_base64_str}", "detail": "high"}},
            ],
        },
    ]
    return await call_llm(client, model, messages)


async def evaluate_single(client, model, task, last_actions, images_path, score_threshold):
    """Full WebJudge_Online_Mind2Web_eval pipeline for one trajectory."""

    # Step 1: identify key points
    key_points_raw = await identify_key_points(client, model, task)
    key_points = key_points_raw.replace("\n\n", "\n")
    try:
        key_points = key_points.split("**Key Points**:")[1]
        key_points = "\n".join(line.lstrip() for line in key_points.splitlines())
    except Exception:
        key_points = key_points.split("Key Points:")[-1]
        key_points = "\n".join(line.lstrip() for line in key_points.splitlines())

    # Step 2: score each screenshot (concurrently, batched to avoid rate limits)
    batch_size = 10
    image_responses = []
    for i in range(0, len(images_path), batch_size):
        batch = images_path[i : i + batch_size]
        batch_results = await asyncio.gather(
            *[judge_image(client, model, task, ip, key_points) for ip in batch]
        )
        image_responses.extend(batch_results)

    # Step 3: filter screenshots above threshold
    whole_content_img = []
    whole_thoughts = []
    pattern = r"[1-5]"
    for response, image_path in zip(image_responses, images_path):
        try:
            score_text = response.split("Score")[1]
            thought = response.split("**Reasoning**:")[-1].strip().lstrip("\n").split("\n\n")[0].replace("\n", " ")
            score = re.findall(pattern, score_text)[0]
        except Exception:
            score = 0
            thought = ""

        if int(score) >= score_threshold:
            jpg_base64_str = encode_image(Image.open(image_path))
            whole_content_img.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{jpg_base64_str}", "detail": "high"}}
            )
            if thought:
                whole_thoughts.append(thought)

    whole_content_img = whole_content_img[:MAX_IMAGE]
    whole_thoughts = whole_thoughts[:MAX_IMAGE]

    # Step 4: build final evaluation prompt
    system_msg = """You are an expert in evaluating the performance of a web navigation agent. The agent is designed to help a human user navigate a website to complete a task. Given the user's task, the agent's action history, key points for task completion, some potentially important web pages in the agent's trajectory and their reasons, your goal is to determine whether the agent has completed the task and achieved all requirements.

Your response must strictly follow the following evaluation criteria!
*Important Evaluation Criteria*:
1: The filtered results must be displayed correctly. If filters were not properly applied (i.e., missing selection, missing confirmation, or no visible effect in results), the task is not considered successful.
2: You must carefully check whether these snapshots and action history meet these key points. Ensure that specific filter conditions, such as "best," "highest," "cheapest," "latest," "most recent," "lowest," "closest," "highest-rated," "largest," and "newest" are correctly applied using the filter function(e.g., sort function).
3: Certain key points or requirements should be applied by the filter. Otherwise, a search with all requirements as input will be deemed a failure since it cannot guarantee that all results meet the requirements!
4: If the task requires filtering by a specific range of money, years, or the number of beds and bathrooms, the applied filter must exactly match the given requirement. Any deviation results in failure. To ensure the task is successful, the applied filter must precisely match the specified range without being too broad or too narrow.
Examples of Failure Cases:
- If the requirement is less than $50, but the applied filter is less than $25, it is a failure.
- If the requirement is $1500-$2500, but the applied filter is $2000-$2500, it is a failure.
- If the requirement is $25-$200, but the applied filter is $0-$200, it is a failure.
- If the required years are 2004-2012, but the filter applied is 2001-2012, it is a failure.
- If the required years are before 2015, but the applied filter is 2000-2014, it is a failure.
- If the task requires exactly 2 beds, but the filter applied is 2+ beds, it is a failure.
5: Some tasks require a submission action or a display of results to be considered successful.
6: If the retrieved information is invalid or empty(e.g., No match was found), but the agent has correctly performed the required action, it should still be considered successful.
7: If the current page already displays all available items, then applying a filter is not necessary. As long as the agent selects items that meet the requirements (e.g., the cheapest or lowest price), the task is still considered successful.

*IMPORTANT*
Format your response into two lines as shown below:

Thoughts: <your thoughts and reasoning process based on double-checking each key points and the evaluation criteria>
Status: "success" or "failure"
"""

    if len(whole_content_img) == 0:
        prompt_template = """User Task: {task}

Key Points: {key_points}

Action History:
{last_actions}"""
    else:
        prompt_template = """User Task: {task}

Key Points: {key_points}

Action History:
{last_actions}

The potentially important snapshots of the webpage in the agent's trajectory and their reasons:
{thoughts}"""

    actions_str = "\n".join(f"{i+1}. {a}" for i, a in enumerate(last_actions))
    thoughts_str = "\n".join(f"{i+1}. {t}" for i, t in enumerate(whole_thoughts))
    text = prompt_template.format(
        task=task, last_actions=actions_str, key_points=key_points, thoughts=thoughts_str
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": [{"type": "text", "text": text}] + whole_content_img},
    ]

    # Step 5: get final verdict
    gpt_response = await call_llm(client, model, messages)
    verdict = extract_predication(gpt_response, EVAL_METHOD)
    return verdict, gpt_response


async def main():
    parser = argparse.ArgumentParser(description="Standalone OM2W evaluation using openai directly")
    parser.add_argument("--traj_dir", type=str, required=True,
                        help="Path to the traj/ directory containing per-task subdirectories")
    parser.add_argument("--eval_oai_config", type=str, required=True,
                        help="Path to the OpenAI config JSON file")
    parser.add_argument("--benchmark_data", type=str, default=None,
                        help="Path to Online_Mind2Web_06042025.json (auto-detected if not set)")
    parser.add_argument("--score_threshold", type=int, default=3)
    parser.add_argument("--redo_eval", action="store_true",
                        help="Re-evaluate even if score file already exists")
    parser.add_argument("--model", type=str, default="o4-mini")
    args = parser.parse_args()

    # Load OpenAI config
    with open(args.eval_oai_config, "r") as f:
        cfg = json.load(f)
    kwargs = cfg.get("CHAT_COMPLETION_KWARGS_JSON", cfg)
    client = AsyncOpenAI(
        api_key=kwargs["api_key"],
        base_url=kwargs.get("base_url", "https://api.openai.com/v1"),
    )

    # Find benchmark data
    if args.benchmark_data:
        data_path = Path(args.benchmark_data)
    else:
        data_path = Path(__file__).resolve().parent.parent / "data" / "om2w" / "Online_Mind2Web_06042025.json"
    if not data_path.exists():
        print(f"ERROR: Benchmark data not found at {data_path}")
        sys.exit(1)

    examples = load_benchmark_examples(data_path)
    print(f"Loaded {len(examples)} benchmark examples")

    traj_dir = Path(args.traj_dir)
    if not traj_dir.exists():
        print(f"ERROR: Trajectory directory not found: {traj_dir}")
        sys.exit(1)

    eval_hash = f"{EVAL_METHOD}-{args.score_threshold}"
    task_dirs = sorted([d for d in traj_dir.iterdir() if d.is_dir()])
    print(f"Found {len(task_dirs)} trajectory directories")

    scores = []
    skipped = 0
    errors = 0
    evaluated = 0

    for idx, task_dir in enumerate(task_dirs):
        task_id = task_dir.name
        score_dir = task_dir / "scores"
        score_dir.mkdir(exist_ok=True)
        score_path = score_dir / f"{eval_hash}.json"

        # Skip if already evaluated
        if score_path.exists() and not args.redo_eval:
            with open(score_path) as f:
                existing = json.load(f)
            score = existing.get("score")
            if score is not None:
                scores.append(score)
                skipped += 1
                continue

        # Look up the example
        if task_id not in examples:
            print(f"  [{idx+1}/{len(task_dirs)}] {task_id}: not found in benchmark data, skipping")
            continue

        example = examples[task_id]
        task_question = example["question"]

        # Load trajectory data
        screenshots, is_aborted = load_screenshots(task_dir)
        if is_aborted:
            print(f"  [{idx+1}/{len(task_dirs)}] {task_id}: aborted, skipping")
            continue
        if not screenshots:
            print(f"  [{idx+1}/{len(task_dirs)}] {task_id}: no screenshots, skipping")
            continue

        actions, thoughts = load_actions_from_trajectory_json(task_dir)

        print(f"  [{idx+1}/{len(task_dirs)}] {task_id}: {len(actions)} actions, {len(screenshots)} screenshots ... ", end="", flush=True)

        try:
            start = time.time()
            verdict, gpt_response = await evaluate_single(
                client, args.model, task_question, actions, screenshots, args.score_threshold
            )
            elapsed = time.time() - start
            print(f"score={verdict} ({elapsed:.1f}s)")

            with open(score_path, "w") as f:
                json.dump({"score": verdict, "gpt_response_text": gpt_response}, f)
            scores.append(verdict)
            evaluated += 1
        except Exception as e:
            print(f"ERROR: {e}")
            errors += 1

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total trajectories:  {len(task_dirs)}")
    print(f"Evaluated (new):     {evaluated}")
    print(f"Loaded from cache:   {skipped}")
    print(f"Errors:              {errors}")
    print(f"Total scored:        {len(scores)}")
    if scores:
        avg = sum(scores) / len(scores)
        print(f"Average score:       {avg:.4f} ({sum(scores)}/{len(scores)})")

        # Per-level breakdown
        level_scores = {}
        for task_dir in task_dirs:
            tid = task_dir.name
            if tid in examples:
                sp = task_dir / "scores" / f"{eval_hash}.json"
                if sp.exists():
                    with open(sp) as f:
                        sc = json.load(f).get("score")
                    if sc is not None:
                        lvl = examples[tid]["level"]
                        level_scores.setdefault(lvl, []).append(sc)
        for lvl in sorted(level_scores):
            ls = level_scores[lvl]
            print(f"  {lvl:>8s}: {sum(ls)/len(ls):.4f} ({sum(ls)}/{len(ls)})")

    # Save aggregate metrics
    metrics_path = traj_dir.parent / f"{eval_hash}" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "accuracy": sum(scores) / len(scores) if scores else 0,
        "total_scored": len(scores),
        "total_trajectories": len(task_dirs),
        "evaluated": evaluated,
        "cached": skipped,
        "errors": errors,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    asyncio.run(main())
