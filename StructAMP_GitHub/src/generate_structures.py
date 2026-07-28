import argparse
import json
import multiprocessing as mp
import os
import queue
import re
import time
from pathlib import Path

import pandas as pd
import torch


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def parse_args():
    project_root = Path(__file__).resolve().parents[1]
    default_csv = project_root / "data" / "dataset.csv"
    parser = argparse.ArgumentParser(description="Generate stable ESMFold structures for StructAMP.")
    parser.add_argument("--input-csv", type=Path, default=default_csv)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs, or 'cpu'.")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--num-recycles", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Use 5-10 for the required smoke test.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_sequence(sequence):
    sequence = str(sequence).strip().upper()
    return sequence if sequence and set(sequence) <= STANDARD_AA else None


def read_ca_plddt(pdb_path):
    values = []
    with open(pdb_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            try:
                values.append(round(float(line[60:66]), 4))
            except ValueError:
                continue
    if not values:
        raise ValueError(f"No CA pLDDT values found in {pdb_path}")
    return values, round(sum(values) / len(values), 4)


def load_model(device, chunk_size):
    import esm

    model = esm.pretrained.esmfold_v1()
    model = model.eval().to(device)
    model.set_chunk_size(chunk_size)
    return model


def process_worker(worker_name, device_name, records, output_dir, args, result_queue):
    try:
        device = torch.device(device_name)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        model = load_model(device, args["chunk_size"])

        for sample_id, sequence in records:
            pdb_path = output_dir / f"{sample_id}.pdb"
            try:
                if pdb_path.exists() and not args["overwrite"]:
                    per_residue, mean_plddt = read_ca_plddt(pdb_path)
                    status = "existing"
                else:
                    with torch.no_grad():
                        pdb_text = model.infer_pdb(sequence, num_recycles=args["num_recycles"])
                    temp_path = pdb_path.with_suffix(".pdb.tmp")
                    with open(temp_path, "w", encoding="utf-8") as handle:
                        handle.write(pdb_text)
                    os.replace(temp_path, pdb_path)
                    per_residue, mean_plddt = read_ca_plddt(pdb_path)
                    status = "generated"

                result_queue.put({
                    "sample_id": sample_id,
                    "pLDDT": mean_plddt,
                    "pLDDT_per_residue": json.dumps(per_residue, separators=(",", ":")),
                    "structure_status": status,
                    "structure_error": "",
                })
                print(
                    f"[{worker_name}] {sample_id} length={len(sequence)} "
                    f"mean_pLDDT={mean_plddt:.2f} status={status}",
                    flush=True,
                )
            except Exception as exc:
                if "out of memory" in str(exc).lower() and device.type == "cuda":
                    torch.cuda.empty_cache()
                result_queue.put({
                    "sample_id": sample_id,
                    "pLDDT": None,
                    "pLDDT_per_residue": None,
                    "structure_status": "failed",
                    "structure_error": str(exc)[:500],
                })
                print(f"[{worker_name}] {sample_id} failed: {exc}", flush=True)
    except Exception as exc:
        result_queue.put({"worker_error": worker_name, "message": str(exc)[:1000]})
    finally:
        result_queue.put({"worker_done": worker_name})


def parse_devices(gpu_argument):
    if gpu_argument.strip().lower() == "cpu":
        return ["cpu"]
    gpu_ids = [item.strip() for item in gpu_argument.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("At least one GPU ID is required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --gpus cpu only for a small diagnostic run")
    invalid = [gpu_id for gpu_id in gpu_ids if not gpu_id.isdigit() or int(gpu_id) >= torch.cuda.device_count()]
    if invalid:
        raise ValueError(f"Invalid GPU IDs: {invalid}; visible GPU count={torch.cuda.device_count()}")
    return [f"cuda:{gpu_id}" for gpu_id in gpu_ids]


def update_dataset(input_csv, data, results):
    result_frame = pd.DataFrame(results).set_index("sample_id")
    for column in ["pLDDT", "pLDDT_per_residue", "structure_status", "structure_error"]:
        if column not in data.columns:
            data[column] = pd.NA
        mapped = data["sample_id"].map(result_frame[column])
        data.loc[mapped.notna(), column] = mapped[mapped.notna()]

    temp_csv = input_csv.with_suffix(".csv.tmp")
    data.to_csv(temp_csv, index=False)
    os.replace(temp_csv, input_csv)


def main():
    args = parse_args()
    input_csv = args.input_csv.resolve()
    output_dir = (args.output_dir or input_csv.parent / "pdb").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_csv, dtype={"sample_id": str})
    required = {"sample_id", "Sequence"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data["sample_id"].duplicated().any():
        raise ValueError("sample_id values must be unique")

    records = []
    for row in data[["sample_id", "Sequence"]].itertuples(index=False):
        sample_id = str(row.sample_id)
        sequence = validate_sequence(row.Sequence)
        if not SAFE_ID.fullmatch(sample_id):
            raise ValueError(f"Unsafe sample_id for a filename: {sample_id}")
        if sequence is None:
            raise ValueError(f"Invalid amino-acid sequence for sample_id={sample_id}")
        records.append((sample_id, sequence))

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        records = records[:args.limit]
    if not records:
        raise ValueError("No sequences selected")

    devices = parse_devices(args.gpus)
    devices = devices[:len(records)]
    assignments = [records[i::len(devices)] for i in range(len(devices))]
    print(
        f"Input={input_csv}\nOutput={output_dir}\nSequences={len(records)} "
        f"Devices={devices}\n",
        flush=True,
    )

    context = mp.get_context("spawn")
    result_queue = context.Queue()
    worker_args = {
        "chunk_size": args.chunk_size,
        "num_recycles": args.num_recycles,
        "overwrite": args.overwrite,
    }
    workers = []
    for index, (device, assignment) in enumerate(zip(devices, assignments)):
        worker = context.Process(
            target=process_worker,
            args=(f"worker-{index}", device, assignment, output_dir, worker_args, result_queue),
        )
        worker.start()
        workers.append(worker)

    start_time = time.time()
    completed_workers = 0
    results = []
    worker_errors = []
    while completed_workers < len(workers):
        try:
            message = result_queue.get(timeout=30)
        except queue.Empty:
            if not any(worker.is_alive() for worker in workers):
                break
            continue
        if "worker_done" in message:
            completed_workers += 1
        elif "worker_error" in message:
            worker_errors.append(message)
        else:
            results.append(message)

    for worker in workers:
        worker.join()

    update_dataset(input_csv, data, results)
    failed = sum(result["structure_status"] == "failed" for result in results)
    print(
        f"Completed={len(results) - failed} Failed={failed} "
        f"Elapsed={time.time() - start_time:.1f}s Dataset updated={input_csv}",
        flush=True,
    )
    if worker_errors:
        raise RuntimeError(f"Worker initialization errors: {worker_errors}")
    if len(results) != len(records):
        raise RuntimeError(f"Expected {len(records)} results but received {len(results)}")


if __name__ == "__main__":
    main()
