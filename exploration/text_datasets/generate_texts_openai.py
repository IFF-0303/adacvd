import argparse
import logging
import os
import time
from os.path import join
from typing import Dict, Iterable, List, Optional

import datasets as hf_datasets
import pandas as pd
import yaml
from accelerate.utils import set_seed
from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from tqdm import tqdm

import adacvd.utils.logger  # noqa: F401
from adacvd.data.prompt import join_prompt_parts
from adacvd.training.dataset import get_column_names, load_prompt_parts, sample_columns


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_dir",
        help="Path to the training directory. Should contain a 'text_generation_settings.yaml' file.",
        default="config/text_generation",
    )
    parser.add_argument(
        "--num_samples",
        help="Number of training and evaluation samples (for debugging). If None, use all samples.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--api_key_env_var",
        help="Environment variable containing the API key (e.g. OPENAI_API_KEY or DEEPSEEK_API_KEY).",
        default="OPENAI_API_KEY",
    )
    parser.add_argument(
        "--api_base",
        help="Optional API base URL (set for providers like DeepSeek).",
        default=None,
    )
    parser.add_argument(
        "--model",
        help="Model name to send to the OpenAI-compatible API. Defaults to the value in the config file.",
        default=None,
    )
    parser.add_argument(
        "--max_retries",
        help="Maximum number of retries for a failed API request.",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--request_timeout",
        help="Timeout (in seconds) for each API request.",
        type=float,
        default=60.0,
    )
    parser.add_argument(
        "--output",
        help="Path to the output CSV file.",
        default=None,
    )
    parser.add_argument(
        "--temperature",
        help="Sampling temperature for the API call (set to 0 for deterministic output).",
        type=float,
        default=0.0,
    )
    return parser.parse_args()


def build_prompt(example: Dict, data_config: dict, prompt_part_names: List[str]) -> str:
    sampling_config = data_config.get("sampling")
    shuffle = data_config.get("shuffle", False)
    if sampling_config is not None:
        selected_columns = sample_columns(
            cols=prompt_part_names,
            feature_config=data_config["feature_config"],
            sampling_config=sampling_config,
        )
    else:
        selected_columns = prompt_part_names

    base_prompt = join_prompt_parts(
        prompt_parts=[example[col] for col in selected_columns], shuffle=shuffle
    )
    prompt_start = "Here is a description of a patient:"
    prompt_end = (
        "Based on this information, generate a brief summary of the patient with an "
        "emphasis on relevant cardiovascular-related information. Do not provide risk "
        "evaluation or any clinical judgment."
    )
    return f"{prompt_start}\n\n{base_prompt}.\n\n{prompt_end}\n\n"


def get_client(api_key_env_var: str, api_base: Optional[str]) -> OpenAI:
    api_key = os.getenv(api_key_env_var)
    if api_key is None:
        raise ValueError(
            f"Environment variable {api_key_env_var} not set. Please provide an API key."
        )
    return OpenAI(api_key=api_key, base_url=api_base)


def request_completion(
    client: OpenAI,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    request_timeout: float,
) -> str:
    errors = (RateLimitError, APIError, APITimeoutError)
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=request_timeout,
            )
            return response.choices[0].message.content.strip()
        except errors as exc:  # type: ignore
            wait_time = min(2 ** attempt, 60)
            logging.warning(
                "API request failed (attempt %s/%s): %s. Retrying in %s seconds.",
                attempt + 1,
                max_retries,
                exc,
                wait_time,
            )
            time.sleep(wait_time)
    raise RuntimeError(f"Failed to get completion after {max_retries} attempts.")


def iter_dataset_rows(dataset: hf_datasets.Dataset) -> Iterable[Dict]:
    for row in dataset:
        yield row


def main():
    args = parse_args()
    logger = logging.getLogger()
    logger.info("args: %s", args.__dict__)

    set_seed(0)
    settings_path = join(args.train_dir, "text_generation_settings.yaml")
    with open(settings_path, "r") as f:
        config = yaml.safe_load(f)

    if config["training"].get("random_seed") is not None:
        set_seed(config["training"]["random_seed"])
        logger.info("Set random seed to %s", config["training"]["random_seed"])

    config["train_dir"] = args.train_dir
    config["num_samples"] = args.num_samples

    dataset = load_prompt_parts(data_config=config["data"], num_samples=args.num_samples)
    logger.info(
        "Dataset sizes: Train: %s, Test: %s, Validation: %s",
        len(dataset["train"]),
        len(dataset["test"]),
        len(dataset["validation"]),
    )

    prompt_part_names = get_column_names(config["data"]["feature_config"])
    concatenated_dataset = hf_datasets.concatenate_datasets(
        [dataset[key] for key in dataset.keys()]
    )

    output_csv = (
        args.output
        if args.output is not None
        else join(args.train_dir, "text_generation_output_api.csv")
    )
    if os.path.exists(output_csv):
        os.remove(output_csv)

    client = get_client(args.api_key_env_var, args.api_base)
    max_tokens = config["model"]["max_new_tokens"]
    model_name = args.model or config["model"].get("api_model") or config["model"]["name"]

    rows = []
    for row in tqdm(iter_dataset_rows(concatenated_dataset), total=len(concatenated_dataset)):
        prompt = build_prompt(row, config["data"], prompt_part_names)
        completion_text = request_completion(
            client=client,
            model=model_name,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=args.temperature,
            max_retries=args.max_retries,
            request_timeout=args.request_timeout,
        )
        rows.append(
            {
                "eid": row["eid"],
                "text_summary": completion_text,
                "prompt": prompt,
                "completion": row.get("completion"),
                "ends_with_eos": None,
            }
        )

        if len(rows) >= 50:  # write in chunks to avoid excessive memory usage
            pd.DataFrame(rows).to_csv(
                output_csv, mode="a", header=not os.path.exists(output_csv), index=False
            )
            rows = []

    if rows:
        pd.DataFrame(rows).to_csv(
            output_csv, mode="a", header=not os.path.exists(output_csv), index=False
        )

    logger.info("Finished text generation. Output saved to %s", output_csv)


if __name__ == "__main__":
    main()
