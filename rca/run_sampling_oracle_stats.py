import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
import pandas as pd
import argparse
from datetime import datetime, timedelta, timezone
from loguru import logger
from copy import deepcopy

from rca.baseline.direct_lm import DirectLM
from rca.baseline.cot_lm import CoTLM
from main.evaluate import evaluate
from time import time
from rca.api_router import configs


def cache_df_dict(dataset_name: str, allowed_dates: set | None = None):

    df_dict = dict()

    if dataset_name == "Telecom":
        from rca.baseline.oracle_kpis import kpi_Telecom

        selected_kpi_dict = kpi_Telecom

        example_df_dict = {
            "metric": [],
            "trace": [],
        }
        dataset_path = "Telecom"

        import rca.baseline.rca_agent.prompt.basic_prompt_Telecom as bp

        cand = bp.cand

    elif dataset_name == "Bank":
        from rca.baseline.oracle_kpis import kpi_Bank

        selected_kpi_dict = kpi_Bank

        example_df_dict = {
            "log": [],
            "metric": [],
            "trace": [],
        }
        dataset_path = "Bank"

        import rca.baseline.rca_agent.prompt.basic_prompt_Bank as bp

        cand = bp.cand

    elif dataset_name == "Market/cloudbed-1":
        from rca.baseline.oracle_kpis import kpi_Market

        selected_kpi_dict = kpi_Market

        example_df_dict = {
            "log": [],
            "metric": [],
            "trace": [],
        }
        dataset_path = "Market/cloudbed-1"

        import rca.baseline.rca_agent.prompt.basic_prompt_Market as bp

        cand = bp.cand

    elif dataset_name == "Market/cloudbed-2":
        from rca.baseline.oracle_kpis import kpi_Market

        selected_kpi_dict = kpi_Market

        example_df_dict = {
            "log": [],
            "metric": [],
            "trace": [],
        }
        dataset_path = "Market/cloudbed-2"

        import rca.baseline.rca_agent.prompt.basic_prompt_Market as bp

        cand = bp.cand

    for day_time in os.listdir(f"dataset/{dataset_path}/telemetry/"):
        if day_time == ".DS_Store":
            continue
        if allowed_dates and day_time not in allowed_dates:
            logger.info(f"Skipping {day_time} (not in allowed_dates)")
            continue
        if day_time not in df_dict:
            df_dict[day_time] = deepcopy(example_df_dict)

        for data_type in os.listdir(f"dataset/{dataset_path}/telemetry/{day_time}"):
            if data_type == ".DS_Store":
                continue
            for fname in os.listdir(f"dataset/{dataset_path}/telemetry/{day_time}/{data_type}"):
                if not fname.endswith(".csv"):
                    continue
                t0 = time()
                cur_df = pd.read_csv(
                    f"dataset/{dataset_path}/telemetry/{day_time}/{data_type}/{fname}",
                    dtype={"timestamp": float, "startTime": float},
                )
                t1 = time()
                logger.debug(f"{round(t1 - t0, 1)} seconds for reading {fname}")

                cur_df = cur_df.reset_index()
                if "timestamp" in cur_df.columns:
                    col = "timestamp"
                elif "startTime" in cur_df.columns:
                    col = "startTime"
                else:
                    logger.error("There is no 'startTime' or 'timestamp' indicating the timestamp of the data entries")
                    raise IndexError

                cur_df[col] = cur_df[col].apply(lambda x: int(x // 1000) if x > 1e12 else int(x))
                t2 = time()
                logger.debug(f"{round(t2 - t1, 1)} seconds for prerpocessing DataFrame")
                if cur_df.empty:
                    logger.warning(f"{fname} is empty")
                else:
                    df_dict[day_time][data_type].append((fname, cur_df))

    return df_dict, selected_kpi_dict, cand


def _numeric_columns(df: pd.DataFrame, exclude: list[str] | None = None) -> list[str]:
    exclude = exclude or []
    num_cols = df.select_dtypes(include=["float64", "float32", "int64", "int32"]).columns.tolist()
    return [c for c in num_cols if c not in exclude]


# OpenRCA FAQ: fault times are recorded in UTC+8
_TZ_UTC8 = timezone(timedelta(hours=8))


def _ts_unix_to_str(ts: int | None) -> str:
    if ts is None:
        return "N/A"
    return datetime.fromtimestamp(int(ts), tz=_TZ_UTC8).strftime("%Y-%m-%d %H:%M:%S")


def _summarize_anomalies(
    values: pd.Series,
    timestamps: pd.Series,
    z_thresh: float = 3.0,
    iqr_mult: float = 1.5,
) -> dict:
    """Per-metric stats over the 30m window; includes first/last anomaly timestamps (aligned rows)."""
    aligned = pd.DataFrame({"v": values, "ts": timestamps}).dropna(subset=["v", "ts"])
    aligned["v"] = aligned["v"].astype(float)
    aligned["ts"] = aligned["ts"].astype(int)
    s = aligned["v"]
    ts = aligned["ts"]
    if s.empty:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "z_max": None,
            "z_min": None,
            "num_z_anom": 0,
            "num_iqr_anom": 0,
            "first_z_anom_ts": None,
            "last_z_anom_ts": None,
            "first_iqr_anom_ts": None,
            "last_iqr_anom_ts": None,
        }

    mean = float(s.mean())
    std = float(s.std(ddof=0)) if len(s) > 1 else 0.0
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    first_z_anom_ts = last_z_anom_ts = None
    if std > 0:
        z = (s - mean) / std
        z_mask = z.abs() >= z_thresh
        num_z_anom = int(z_mask.sum())
        z_max = float(z.max())
        z_min = float(z.min())
        if z_mask.any():
            z_ts = ts[z_mask]
            first_z_anom_ts = int(z_ts.min())
            last_z_anom_ts = int(z_ts.max())
    else:
        num_z_anom = 0
        z_max = 0.0
        z_min = 0.0

    first_iqr_anom_ts = last_iqr_anom_ts = None
    if iqr > 0:
        lower = q1 - iqr_mult * iqr
        upper = q3 + iqr_mult * iqr
        iqr_mask = (s < lower) | (s > upper)
        num_iqr_anom = int(iqr_mask.sum())
        if iqr_mask.any():
            t_i = ts[iqr_mask]
            first_iqr_anom_ts = int(t_i.min())
            last_iqr_anom_ts = int(t_i.max())
    else:
        num_iqr_anom = 0

    return {
        "count": int(len(s)),
        "mean": mean,
        "std": std,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "z_max": z_max,
        "z_min": z_min,
        "num_z_anom": num_z_anom,
        "num_iqr_anom": num_iqr_anom,
        "first_z_anom_ts": first_z_anom_ts,
        "last_z_anom_ts": last_z_anom_ts,
        "first_iqr_anom_ts": first_iqr_anom_ts,
        "last_iqr_anom_ts": last_iqr_anom_ts,
    }


def extract_period_data_with_stats(
    df_list: list,
    data_type: str,
    target_timestamp: int,
    sample_interval: int = 60,
    selected_kpi: set | None = None,
) -> str:

    logger.debug(f"Extracting {data_type} data with anomaly stats ...")

    extracted_data = ""
    for fname, df_file in df_list:
        if "timestamp" in df_file.columns:
            col = "timestamp"
        elif "startTime" in df_file.columns:
            col = "startTime"
        else:
            logger.error("There is no 'startTime' or 'timestamp' indicating the timestamp of the data entries")
            raise IndexError

        t1 = time()
        start_timestamp = target_timestamp - target_timestamp % 1800
        end_timestamp = start_timestamp + 1800
        filtered_df = df_file[(df_file[col] >= start_timestamp) & (df_file[col] <= end_timestamp)]
        filtered_df = filtered_df.drop(columns=["index"])

        t2 = time()
        logger.debug(f"{round(t2 - t1, 1)} seconds for filtering 30 min data")

        if filtered_df.empty:
            extracted_data += f"\n\n#### {fname}\nDATA NOT AVAILABLE IN WINDOW\n"
            continue

        if data_type == "log":
            tmp = filtered_df.copy()
            for c in ["log_id", "cmdb_id", "log_name"]:
                if c in tmp.columns:
                    tmp = tmp.drop(columns=[c])
            schema = tmp.columns
            extracted_data = extracted_data + f"\n\n#### {fname}"
            extracted_data = extracted_data + f" Schema: " + ",".join(schema) + "\n"
            resampled_df = tmp.groupby(tmp[col] // (sample_interval / 5)).first()
            if resampled_df.empty:
                extracted_data = extracted_data + "DATA NOT AVAILABLE\n"
            else:
                data = resampled_df.astype(str).agg(",".join, axis=1)
                extracted_data = extracted_data + "\n".join(data) + "\n"

        elif data_type == "trace":
            opt_traceid_field_name = ["traceId", "trace_id"]
            traceid_field_name = None
            for opt_name in opt_traceid_field_name:
                if opt_name in df_file.columns:
                    traceid_field_name = opt_name
            if traceid_field_name is None:
                logger.error("There is no 'traceId' or 'trace_id' indicating the trace_id of the data entries")
                raise IndexError
            opt_spanid_field_name = ["id", "span_id"]
            spanid_field_name = None
            for opt_name in opt_spanid_field_name:
                if opt_name in df_file.columns:
                    spanid_field_name = opt_name
            if spanid_field_name is None:
                logger.error("There is no 'id' or 'span_id' indicating the span_id of the data entries")
                raise IndexError
            opt_parent_field_name = ["pid", "parent_id", "parent_span"]
            parent_field_name = None
            for opt_name in opt_parent_field_name:
                if opt_name in df_file.columns:
                    parent_field_name = opt_name
            if parent_field_name is None:
                logger.error("There is no 'pid' or 'parent_id' indicating the parent_id of the data entries")
                raise IndexError
            opt_duration_field_name = ["elapsedTime", "duration"]
            duration_field_name = None
            for opt_name in opt_duration_field_name:
                if opt_name in df_file.columns:
                    duration_field_name = opt_name
            if duration_field_name is None:
                logger.error("There is no 'elapsedTime' or 'duration' indicating the duration of the data entries")
                raise IndexError

            tmp = filtered_df[
                [col, traceid_field_name, spanid_field_name, parent_field_name, duration_field_name, "cmdb_id"]
            ]
            schema = tmp.columns
            schema = schema.drop([traceid_field_name])
            extracted_data = extracted_data + f"\n\n#### {fname}"
            extracted_data = extracted_data + f" Schema: " + ",".join([s for s in schema if s != col]) + "\n"
            resampled_df = tmp.groupby(tmp[col] // sample_interval).first()
            trace_ids = resampled_df[traceid_field_name]
            trace_dfs = tmp[tmp[traceid_field_name].isin(trace_ids)]
            trace_grouped_df = trace_dfs.groupby(traceid_field_name)
            for trace_id, trace_df in trace_grouped_df:
                resource_name = f"{trace_id}"
                for field in trace_df.columns:
                    if trace_df[field].dtype in [float, "float64"]:
                        trace_df[field] = trace_df[field].apply(lambda x: round(x, 2))
                trace_df = trace_df.drop(columns=[traceid_field_name, col])
                if "group" in trace_df.columns:
                    trace_df = trace_df.drop(columns=["group"])
                if trace_df.empty:
                    extracted_data = (
                        extracted_data + f"Trace ID: {resource_name}\n```\n" + "DATA NOT AVAILABLE\n```\n"
                    )
                else:
                    data = trace_df.astype(str).agg(",".join, axis=1)
                    extracted_data = (
                        extracted_data + f"Trace ID: {resource_name}\n```\n" + "\n".join(data) + "\n```\n"
                    )

        elif data_type == "metric":
            opt_kpi_field_name = ["name", "kpi_name", "serviceName", "tc", "service"]
            kpi_field_name = None
            for opt_name in opt_kpi_field_name:
                if opt_name in df_file.columns:
                    kpi_field_name = opt_name
                    break
            if kpi_field_name is None:
                logger.error("There is no 'name' or 'serviceName' indicating the kpi_name of the data entries")
                raise IndexError

            window_df = filtered_df.copy()

            if selected_kpi and (kpi_field_name in ["name", "kpi_name"]):
                window_df = window_df[window_df[kpi_field_name].isin(selected_kpi)]

            if window_df.empty:
                extracted_data += f"\n\n#### {fname}\nNO KPI DATA AFTER FILTERING\n"
                continue

            window_df["group"] = window_df[col] // sample_interval
            if "cmdb_id" not in window_df.columns:
                window_df["resource_name"] = window_df[kpi_field_name]
                window_df = window_df.drop(columns=[kpi_field_name])
            else:
                window_df["resource_name"] = window_df["cmdb_id"] + "_" + window_df[kpi_field_name]
                window_df = window_df.drop(columns=["cmdb_id", kpi_field_name])
            if "itemid" in window_df.columns:
                window_df = window_df.drop(columns=["itemid"])
            if "bomc_id" in window_df.columns:
                window_df = window_df.drop(columns=["bomc_id"])

            schema = window_df.columns
            schema = schema.drop("resource_name")
            schema = schema.drop("group")

            extracted_data = extracted_data + f"\n\n#### {fname}"
            extracted_data = extracted_data + f" Schema: " + ",".join([s for s in schema if s != col]) + "\n"

            resource_grouped_df = window_df.groupby("resource_name")
            for resource_name, resource_df in resource_grouped_df:
                numeric_cols = _numeric_columns(resource_df, exclude=[col, "group"])
                if not numeric_cols:
                    continue

                extracted_data += f"{resource_name}\n```\n"
                for metric_col in numeric_cols:
                    stats = _summarize_anomalies(resource_df[metric_col], resource_df[col])
                    if stats["count"] == 0:
                        continue
                    fz = stats["first_z_anom_ts"]
                    lz = stats["last_z_anom_ts"]
                    fi = stats["first_iqr_anom_ts"]
                    li = stats["last_iqr_anom_ts"]
                    extracted_data += (
                        f"{metric_col}: "
                        f"count={stats['count']}, "
                        f"mean={stats['mean']:.3f}, std={stats['std']:.3f}, "
                        f"q1={stats['q1']:.3f}, q3={stats['q3']:.3f}, iqr={stats['iqr']:.3f}, "
                        f"z_max={stats['z_max']:.3f}, z_min={stats['z_min']:.3f}, "
                        f"num_z_anom={stats['num_z_anom']}, num_iqr_anom={stats['num_iqr_anom']}, "
                        f"first_z_ts={fz} ({_ts_unix_to_str(fz)}), last_z_ts={lz} ({_ts_unix_to_str(lz)}), "
                        f"first_iqr_ts={fi} ({_ts_unix_to_str(fi)}), last_iqr_ts={li} ({_ts_unix_to_str(li)})\n"
                    )
                extracted_data += "```\n"

    return extracted_data


def main(args):
    import rca.baseline.rca_agent.prompt.agent_prompt as ap

    if args.dataset == "Telecom":
        import rca.baseline.rca_agent.prompt.basic_prompt_Telecom as bp
    elif args.dataset == "Bank":
        import rca.baseline.rca_agent.prompt.basic_prompt_Bank as bp
    elif args.dataset == "Market/cloudbed-1" or args.dataset == "Market/cloudbed-2":
        import rca.baseline.rca_agent.prompt.basic_prompt_Market as bp

    inst_file = f"dataset/{args.dataset}/query.csv"
    gt_file = f"dataset/{args.dataset}/record.csv"
    eval_file = (
        f"test/result/{args.dataset}/oracle_stats_{args.tag}_{args.mode}-{configs['MODEL'].split('/')[-1]}.csv"
    )
    obs_path = (
        f"test/monitor/{args.dataset}/oracle_stats_{args.tag}_{args.mode}-{configs['MODEL'].split('/')[-1]}"
    )
    unique_obs_path = f"{obs_path}/{uid}"

    instruct_data = pd.read_csv(inst_file)
    gt_data = pd.read_csv(gt_file)
    if not os.path.exists(inst_file) or not os.path.exists(gt_file):
        raise FileNotFoundError("Please download the dataset first.")

    if not os.path.exists(f"{unique_obs_path}/prompt"):
        os.makedirs(f"{unique_obs_path}/prompt")
    if not os.path.exists(eval_file):
        if not os.path.exists(f"test/result/{args.dataset}"):
            os.makedirs(f"test/result/{args.dataset}")
        eval_df = pd.DataFrame(columns=["instruction", "prediction", "groundtruth", "passed", "failed", "score"])
    else:
        eval_df = pd.read_csv(eval_file)

    logfile = f"{unique_obs_path}/batch.log"
    logger.remove()
    logger.add(sys.stdout, colorize=True, enqueue=True, level="INFO")
    logger.add(logfile, colorize=True, enqueue=True, level="INFO")

    scores = {
        "total": 0,
        "easy": 0,
        "middle": 0,
        "hard": 0,
    }
    nums = {
        "total": 0,
        "easy": 0,
        "middle": 0,
        "hard": 0,
    }

    logger.info(f"Using dataset: {args.dataset}")
    logger.info(f"Using model: {configs['MODEL'].split('/')[-1]}")
    logger.info("Start caching dataframes ...")

    if args.date_filter:
        allowed_dates = set(args.date_filter)
        logger.info(f"Caching only dates: {allowed_dates}")
    else:
        allowed_dates = None

    df_dict, selected_kpi_dict, cand = cache_df_dict(args.dataset, allowed_dates=allowed_dates)

    selected_kpi = []
    for typ, ls in selected_kpi_dict.items():
        selected_kpi.extend(ls)
    selected_kpi = set(selected_kpi)

    for idx, row in instruct_data.iterrows():
        if idx < args.start_idx:
            continue
        if idx > args.end_idx:
            break

        date_time = gt_data.iloc[idx]["datetime"].split(" ")[0].replace("-", "_")
        if allowed_dates and date_time not in allowed_dates:
            logger.info(f"Skipping idx {idx} (date {date_time} not in allowed_dates)")
            continue

        instruction = row["instruction"]
        timestamp = int(gt_data.iloc[idx]["timestamp"])
        task_index = row["task_index"]
        scoring_points = row["scoring_points"]
        task_id = int(task_index.split("_")[1])
        best_score = 0

        if task_id <= 3:
            catalog = "easy"
        elif task_id <= 6:
            catalog = "middle"
        elif task_id <= 7:
            catalog = "hard"
        else:
            catalog = "hard"

        for i in range(args.sample_num):
            uuid = uid + f"_#{idx}-{i}"
            promptfile = f"{unique_obs_path}/prompt/{uuid}.txt"
            logger.debug("\n" + "#" * 80 + f"\n{uuid}: {task_index}\n" + "#" * 80)

            period_data = dict()

            if args.dataset != "Telecom":
                period_data["log"] = extract_period_data_with_stats(
                    deepcopy(df_dict[date_time]["log"]),
                    "log",
                    timestamp,
                    sample_interval=args.sample_interval,
                    selected_kpi=None,
                )

            period_data["metric"] = extract_period_data_with_stats(
                deepcopy(df_dict[date_time]["metric"]),
                "metric",
                timestamp,
                sample_interval=args.sample_interval,
                selected_kpi=selected_kpi,
            )

            period_data["trace"] = extract_period_data_with_stats(
                deepcopy(df_dict[date_time]["trace"]),
                "trace",
                timestamp,
                sample_interval=args.sample_interval,
                selected_kpi=None,
            )

            try:
                if args.mode == "direct":
                    model = DirectLM(gt_data, cand)
                elif args.mode == "cot":
                    model = CoTLM(gt_data, cand)
                else:
                    raise ValueError(f"Unknown mode: {args.mode}")

                prediction, prompt = model.run(instruction, period_data, args.sample_interval, logger)
                with open(promptfile, "w") as f:
                    for p in prompt:
                        f.write(str(p["content"]))
                    f.write("\n\n")
                    f.write(str(prediction))

                new_eval_df = pd.DataFrame(
                    [
                        {
                            "row_id": idx,
                            "task_index": task_index,
                            "instruction": instruction,
                            "prediction": prediction,
                            "groundtruth": "\n".join(
                                [
                                    f"{col}: {gt_data.iloc[idx][col]}"
                                    for col in gt_data.columns
                                    if col != "description"
                                ]
                            ),
                            "passed": "N/A",
                            "failed": "N/A",
                            "score": "N/A",
                        }
                    ]
                )
                eval_df = pd.concat([eval_df, new_eval_df], ignore_index=True)
                eval_df.to_csv(eval_file, index=False)

                if prediction == "EXCEED!":
                    passed_criteria = ["EXCEED!"]
                    failed_criteria = ["EXCEED!"]
                    score = 0.0
                else:
                    passed_criteria, failed_criteria, score = evaluate(prediction, scoring_points)
                logger.info(f"Prediction: {prediction}")
                logger.info(f"Scoring Points: {scoring_points}")
                logger.info(f"Passed Criteria: {passed_criteria}")
                logger.info(f"Failed Criteria: {failed_criteria}")
                logger.info(f"Score: {score}")
                best_score = max(best_score, score)

                eval_df.loc[eval_df.index[-1], "passed"] = "\n".join(passed_criteria)
                eval_df.loc[eval_df.index[-1], "failed"] = "\n".join(failed_criteria)
                eval_df.loc[eval_df.index[-1], "score"] = score
                eval_df.to_csv(eval_file, index=False)

                temp_scores = scores.copy()
                temp_scores[catalog] += best_score
                temp_scores["total"] += best_score
                temp_nums = nums.copy()
                temp_nums[catalog] += 1
                temp_nums["total"] += 1

            except Exception as e:
                logger.error(e)
                continue

        if "temp_scores" in locals():
            scores = temp_scores
            nums = temp_nums


if __name__ == "__main__":
    uid = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Market/cloudbed-1")
    parser.add_argument("--sample_num", type=int, default=1)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=150)
    parser.add_argument("--sample_interval", type=int, default=60)
    parser.add_argument("--mode", type=str, default="direct")
    parser.add_argument("--tag", type=str, default="lm")
    parser.add_argument("--date_filter", type=str, nargs="+", default=None)

    args = parser.parse_args()

    main(args)

