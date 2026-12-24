"""生成说话人互斥的 RAVDESS 清单和按 fold 留出的 ESC-50 清单。"""

import argparse
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import csv_rows, scan_ravdess
from src.settings import PROJECT_ROOT, SPLITS, load_config, project_path


def portable_path(path):
    return path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else path.as_posix()


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def prepare_noise(cfg, output):
    root = project_path(cfg["esc50_dir"])
    paths = {name: output / f"noise_{name}.csv" for name in ("train", "test")}
    if not root.is_dir():
        for path in paths.values():
            path.unlink(missing_ok=True)
        print(f"ESC-50 not found at {root}. Gaussian noise is available. "
              "Set noise.esc50_dir to an ESC-50 root with meta/esc50.csv and audio/, then rerun.")
        return
    groups = {name: [] for name in paths}
    categories = set(cfg["esc50_categories"])
    folds = set(cfg["esc50_test_folds"])
    for row in csv_rows(root / "meta" / "esc50.csv"):
        if row["category"] not in categories:
            continue
        fold = int(row["fold"])
        path = root / "audio" / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(path)
        groups["test" if fold in folds else "train"].append(
            (portable_path(path), row["category"], fold, row["src_file"]),
        )
    if not all(groups.values()) or set(row[0] for row in groups["train"]) & set(row[0] for row in groups["test"]):
        raise ValueError("ESC-50 训练与测试清单必须非空且音频互斥")
    for name, rows in groups.items():
        write_csv(paths[name], ("path", "category", "fold", "src_file"), sorted(rows))
        print(f"ESC-50 {name}: {len(rows)} clips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    cfg = load_config(parser.parse_args().config)
    data = cfg["data"]
    labels = data["labels"]
    groups = {name: set(data["actors"][name]) for name in SPLITS}
    if any(a & b for a, b in combinations(groups.values(), 2)):
        raise ValueError("训练、验证、测试 Actor 有重叠")
    records = scan_ravdess(project_path(data["ravdess_dir"]), data["emotion_codes"], labels)
    if {record.actor_id for record in records} != set.union(*groups.values()):
        raise ValueError("实际 RAVDESS Actor 与配置不一致")
    selected = {name: [record for record in records if record.actor_id in actors] for name, actors in groups.items()}
    for name, subset in selected.items():
        if set(record.label for record in subset) != set(range(len(labels))):
            raise ValueError(f"{name} 未覆盖所有情感类别")
    output = project_path(data["splits_dir"])
    output.mkdir(parents=True, exist_ok=True)
    for name, subset in selected.items():
        rows = [(portable_path(item.path), item.actor_id, item.label, labels[item.label]) for item in subset]
        write_csv(output / f"{name}.csv", ("path", "actor_id", "label_id", "label"), rows)
        counts = Counter(item.label for item in subset)
        print(f"{name}: {len(rows)} samples, actors={sorted(groups[name])}, "
              + ", ".join(f"{label}={counts[index]}" for index, label in enumerate(labels)))
    print("Speaker overlap: 0")
    prepare_noise(cfg["noise"], output)


if __name__ == "__main__":
    main()
