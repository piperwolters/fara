"""
Run WebTailBench benchmark with a JSON of tasks (array of {benchmark, id, task_summary}).
Same flow as webvoyager.py but uses --data_json and WebTailBenchBenchmark.
"""

from webeval.systems.websurfer import WebSurferSystem
from webeval.benchmarks import WebTailBenchBenchmark
from pathlib import Path
import numpy as np
import os
import logging
import mlflow
from eval_exp import EvalExp, ModelReference, get_foundry_endpoint_configs
from webeval.oai_clients.graceful_client import GracefulRetryClient
from webeval.eval_result import EvalResult, Stage
from arg_parsing import get_eval_args


DEFAULT_DATA_JSON = "../data/webtailbench/WebTailBench_timecorrected.json"


def add_webtailbench_args(parser):
    parser.add_argument(
        "--data_json",
        type=str,
        default=DEFAULT_DATA_JSON,
        help="Path to WebTailBench JSON (array of {benchmark, id, task_summary})",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="full",
        help="Subset: full, mini, micro, nano, range_0_N, or benchmark name (e.g. flights)",
    )


class Callback:
    def __init__(self):
        self.scores = []

    def __call__(self, result: EvalResult, mlflow_facade, mlflow_run_id: str):
        if result.stage == Stage.EVALUATED:
            self.scores.append(result.score)
        mlflow_facade.log_metric("score", np.mean(self.scores or [0]), run_id=mlflow_run_id)


def main():
    args = get_eval_args(add_webtailbench_args)

    # WebTailBench: 30 max steps, single round (no step-budget scoring)
    args.max_rounds = 30
    args.step_budgets = []
    args.max_rounds_per_step = 30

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

        logger = logging.getLogger("webtailbench-eval")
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
            mlflow.log_param("endpoint_config_path", args.model_endpoint)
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

        system = WebSurferSystem(
            system_name="WebSurfer",
            web_surfer_model_type=args.web_surfer_model_type,
            max_rounds=args.max_rounds,
            websurfer_client_cfg=websurfer_client_cfg,
            start_on_target_url=True,
            browserbase=args.browserbase,
            web_surfer_kwargs=args.web_surfer_kwargs,
            gpt_solver_model_name=args.gpt_solver_model_name,
            fn_call_template=args.fn_call_template,
            step_budgets=args.step_budgets,
        )

        mlflow.log_param("data_json", args.data_json)
        mlflow.log_param("subset", args.subset)
        mlflow.log_param("eval_model", args.eval_model)
        data_dir = Path(__file__).resolve().parent.parent / "data" / "webtailbench"
        data_dir.mkdir(parents=True, exist_ok=True)
        eval_client = GracefulRetryClient.from_path(args.eval_oai_config, logger=logger, eval_model=args.eval_model)
        benchmark = WebTailBenchBenchmark(
            data_dir=str(data_dir),
            data_json=args.data_json,
            eval_method="gpt_eval",
            model_client=eval_client,
            max_images=30,
            subset=args.subset,
        )

        mlflow.log_param("subsample", args.subsample)
        mlflow.log_param("processes", args.processes)
        mlflow.log_param("max_error_task_retries", args.max_error_task_retries)
        experiment.run(
            model_ref=model_ref,
            system=system,
            benchmark=benchmark,
            out_url=args.out_url,
            subsample=args.subsample,
            redo_eval=args.redo_eval,
            run_id=args.run_id,
            split="webtailbench",
            processes=args.processes,
            callbacks=[Callback()],
            eval_only=args.eval_only,
            max_error_task_retries=args.max_error_task_retries,
        )


if __name__ == "__main__":
    main()
