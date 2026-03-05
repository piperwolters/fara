"""
Run instruction-following eval on a JSON of web browsing tasks with low-level steps.

Each task has high_level, mid_level, and low_level (list of atomic steps). The agent
is fed one low-level step at a time; when it signals step completion (stop/terminate),
the same browser env is kept and the next step is fed. Success is judged against the
high-level task (GPT eval).

Usage:
  python instruction_following.py --data_json /path/to/tasks.json --model_endpoint /path/to/endpoint_config ...
"""

from webeval.systems.websurfer import WebSurferSystem
from webeval.benchmarks.instruction_following import InstructionFollowingBenchmark
from pathlib import Path
import numpy as np
import os
import logging
import mlflow
from eval_exp import EvalExp, ModelReference, get_foundry_endpoint_configs
from webeval.oai_clients.graceful_client import GracefulRetryClient
from webeval.eval_result import EvalResult, Stage
from arg_parsing import get_eval_args


class Callback:
    def __init__(self):
        self.scores = []

    def __call__(self, result: EvalResult, mlflow_facade, mlflow_run_id: str):
        if result.stage == Stage.EVALUATED:
            self.scores.append(result.score)
        mlflow_facade.log_metric("score", np.mean(self.scores or [0]), run_id=mlflow_run_id)


def add_instruction_following_args(parser):
    parser.add_argument(
        "--data_json",
        type=str,
        required=True,
        help="Path to JSON file of tasks. Each item: id, high_level, mid_level, low_level (list), optional web_name, source.",
    )


def main():
    args = get_eval_args(add_instruction_following_args)

    if args.browserbase:
        assert os.environ.get("BROWSERBASE_API_KEY"), "BROWSERBASE_API_KEY must be set"
        assert os.environ.get("BROWSERBASE_PROJECT_ID"), "BROWSERBASE_PROJECT_ID must be set"

    experiment = EvalExp(ws=None, user=args.user, seed=args.seed)

    with experiment.start_run() as run:
        model_ref = ModelReference(
            args.model_url,
            args.model_port,
            args.device_id,
            args.web_surfer_kwargs.get("max_n_images", 3),
            args.gpt_solver_model_name,
            args.dtype,
            args.enforce_eager,
            use_external_endpoint=bool(args.model_endpoint),
        )

        logger = logging.getLogger("instruction_following-eval")
        logger.setLevel(logging.INFO)

        mlflow.log_param("max_rounds", args.max_rounds)
        mlflow.log_param("web_surfer_model_type", args.web_surfer_model_type)
        mlflow.log_param("fn_call_template", args.fn_call_template)

        if args.model_endpoint:
            websurfer_client_cfg = get_foundry_endpoint_configs(args.model_endpoint)
            logger.info(f"Loaded {len(websurfer_client_cfg)} endpoint config(s) from {args.model_endpoint}")
            model_ref.model_url_to_log = websurfer_client_cfg[0]["base_url"]
            model_ref.model_to_log = websurfer_client_cfg[0]["base_url"]
            mlflow.log_param("using_external_endpoint", True)
        else:
            websurfer_client_cfg = {
                "api_key": "NONE",
                "model": "gpt-4o-mini-2024-07-18",
                "base_url": f"http://0.0.0.0:{args.model_port}/v1",
            }
            if args.web_surfer_client_cfg is not None:
                websurfer_client_cfg = args.web_surfer_client_cfg
        if args.web_surfer_kwargs:
            mlflow.log_params({f"web_surfer_kwargs.{k}": v for k, v in args.web_surfer_kwargs.items()})

        # Start at about:blank; first low-level step is e.g. "goto: weather.gov"
        system = WebSurferSystem(
            system_name="WebSurfer",
            web_surfer_model_type=args.web_surfer_model_type,
            max_rounds=args.max_rounds,
            websurfer_client_cfg=websurfer_client_cfg,
            start_on_target_url=False,
            browserbase=args.browserbase,
            web_surfer_kwargs=args.web_surfer_kwargs,
            gpt_solver_model_name=args.gpt_solver_model_name,
            fn_call_template=args.fn_call_template,
            step_budgets=args.step_budgets,
            max_rounds_per_step=args.max_rounds_per_step,
        )

        mlflow.log_param("data_json", args.data_json)
        mlflow.log_param("eval_model", args.eval_model)
        data_dir = Path(__file__).resolve().parent.parent / "data" / "instruction_following"
        data_dir.mkdir(parents=True, exist_ok=True)
        eval_client = GracefulRetryClient.from_path(
            args.eval_oai_config, logger=logger, eval_model=args.eval_model
        )
        benchmark = InstructionFollowingBenchmark(
            data_dir=str(data_dir),
            data_json=args.data_json,
            eval_method="gpt_eval",
            model_client=eval_client,
        )

        mlflow.log_param("subsample", args.subsample)
        mlflow.log_param("processes", args.processes)
        mlflow.log_param("max_rounds_per_step", args.max_rounds_per_step)
        mlflow.log_param("max_error_task_retries", args.max_error_task_retries)
        experiment.run(
            model_ref=model_ref,
            system=system,
            benchmark=benchmark,
            out_url=args.out_url,
            subsample=args.subsample,
            redo_eval=args.redo_eval,
            run_id=args.run_id,
            split="instruction_following",
            processes=args.processes,
            callbacks=[Callback()],
            eval_only=args.eval_only,
            max_error_task_retries=args.max_error_task_retries,
        )


if __name__ == "__main__":
    main()
