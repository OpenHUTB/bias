"""Small NNI demo using the project's untrained-network bias score."""
import argparse
import json
import math
import os
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

import nni
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from search_logic import (
    INVALID_SCORE_THRESHOLD, build_search_space, calculate_geometric_fitness,
    normalize_parameter_payload, parse_metric, set_global_seed,
)
from model import MacroBiasNet


def arguments():
    parser = argparse.ArgumentParser(description="Search untrained image architectures with NNI")
    parser.add_argument("--dataset", required=True, help="image_data root or its train directory")
    parser.add_argument("--target-class", required=True, help="target class directory name")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--samples-per-class", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent.parent / "nas_demo_results"))
    parser.add_argument("--no-wait", action="store_true", help="stop NNI after search without waiting for Enter")
    parser.add_argument("--trial", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.trials, args.batch_size) < 1 or args.samples_per_class < 2:
        parser.error("trials and batch size must be positive; samples per class must be at least 2")
    return args


def load_data(args):
    root = Path(args.dataset).expanduser().resolve()
    train_dir = root / "train" if (root / "train").is_dir() else root
    transform = transforms.Compose([
        transforms.Resize((128, 128)), transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    dataset = datasets.ImageFolder(str(train_dir), transform=transform)
    if len(dataset.classes) < 2:
        raise ValueError("评分函数至少需要两个类别")
    if args.target_class not in dataset.class_to_idx:
        raise ValueError("找不到目标类别 {!r}，可选类别: {}".format(args.target_class, dataset.classes))
    rng = random.Random(args.seed)
    selected = []
    for class_index, name in enumerate(dataset.classes):
        indices = [i for i, label in enumerate(dataset.targets) if label == class_index]
        if len(indices) < 2:
            raise ValueError("类别 {} 至少需要两张图片".format(name))
        selected.extend(rng.sample(indices, min(len(indices), args.samples_per_class)))
    return dataset, selected, train_dir


def trial(args):
    torch.set_num_threads(2)
    set_global_seed(args.seed)
    dataset, selected, _ = load_data(args)
    loader = DataLoader(Subset(dataset, selected), batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MacroBiasNet(nni.get_next_parameter(), num_classes=len(dataset.classes)).to(device)
    score = calculate_geometric_fitness(model, loader, device, len(dataset.classes),
                                        dataset.class_to_idx[args.target_class])
    if not math.isfinite(score):
        raise ValueError("评估结果不是有限数值")
    print("target={} device={} score={}".format(args.target_class, device, score), flush=True)
    nni.report_final_result(float(score))


def launch(args):
    from nni.experiment import Experiment

    dataset, selected, train_dir = load_data(args)
    print("训练目录: {}；类别: {}；抽样图片: {}".format(train_dir, len(dataset.classes), len(selected)), flush=True)
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    exp = Experiment("local")
    exp.config.experiment_name = "simple_nas_" + args.target_class
    exp.config.experiment_working_directory = str(output / "nni_experiments")
    exp.config.trial_concurrency = 1
    exp.config.max_trial_number = args.trials
    exp.config.search_space = build_search_space()
    exp.config.tuner.name = "Random"
    exp.config.tuner.class_args = {"optimize_mode": "maximize"}
    command = [sys.executable, str(Path(__file__).resolve()), "--trial", "--dataset", str(train_dir),
               "--target-class", args.target_class, "--samples-per-class", str(args.samples_per_class),
               "--batch-size", str(args.batch_size), "--seed", str(args.seed)]
    exp.config.trial_command = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
    exp.config.trial_code_directory = str(Path(__file__).resolve().parent)
    started = False
    try:
        exp.run(port=args.port, wait_completion=False)
        started = True
        print("NNI Manager: http://127.0.0.1:{}".format(args.port), flush=True)
        while True:
            status = str(exp.get_status()).upper().split(".")[-1]
            if status in ("DONE", "STOPPED", "ERROR"):
                break
            time.sleep(3)
        records = []
        for item in exp.export_data():
            value = item.get("value") if isinstance(item, dict) else getattr(item, "value", None)
            params = (item.get("parameter", item.get("parameters")) if isinstance(item, dict)
                      else getattr(item, "parameter", getattr(item, "parameters", None)))
            score, params = parse_metric(value), normalize_parameter_payload(params)
            if score is not None and math.isfinite(score) and score > INVALID_SCORE_THRESHOLD and params:
                records.append((score, params))
        if not records:
            raise RuntimeError("没有有效的搜索结果；请检查 NNI 界面中的 trial 日志，并尝试增加 trial 次数。")
        score, params = max(records, key=lambda record: record[0])
        result = {"score": score, "parameters": params, "target_class": args.target_class,
                  "classes": dataset.classes, "train_dir": str(train_dir), "seed": args.seed,
                  "samples_per_class": args.samples_per_class, "experiment_id": str(exp.id)}
        result_path = output / ("best_{}.json".format(exp.id))
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("最佳评分: {}；网络结构: {}".format(score, result_path), flush=True)
        if status != "DONE":
            print("注意：实验状态为 {}，以上结果仅来自已完成的有效 trial。".format(status), flush=True)
        if not args.no_wait:
            input("按 Enter 关闭 NNI Manager... ")
    finally:
        if started:
            exp.stop()


if __name__ == "__main__":
    args = arguments()
    trial(args) if args.trial else launch(args)
