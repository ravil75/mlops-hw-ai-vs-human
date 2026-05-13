import argparse
import json
import os
import random
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import models, transforms
from tqdm import tqdm


def load_config(path="params.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def mkdir_for(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    mkdir_for(path)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_from(cfg):
    name = cfg["project"].get("device", "auto")
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)


def image_transforms(train):
    ops = [transforms.Resize((224, 224))]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(ops)


class ImageCsvDataset(Dataset):
    def __init__(self, cfg, name, train=False):
        data = cfg["data"]
        item = data["datasets"][name]
        root = Path(data["root"])

        self.df = pd.read_csv(root / item["csv"])
        self.img_dir = root / item["images"]
        self.file_col = data["file_column"]
        self.label_col = data["label_column"]
        self.label_map = {str(k): v for k, v in data.get("label_mapping", {}).items()}
        self.tf = image_transforms(train)
        self.files = {
            p.name: p for p in self.img_dir.rglob("*")
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        file_name = str(row[self.file_col])
        path = self.img_dir / file_name

        if not path.exists():
            path = self.files.get(Path(file_name).name)

        if path is None or not path.exists():
            raise FileNotFoundError(f"Image not found: {file_name} in {self.img_dir}")

        image = Image.open(path).convert("RGB")
        raw_label = row[self.label_col]
        label = self.label_map.get(str(raw_label), raw_label)
        return self.tf(image), int(label)



def make_loader(cfg, name, train, batch):
    ds = ImageCsvDataset(cfg, name, train)
    dl = DataLoader(
        ds,
        batch_size=batch,
        shuffle=train,
        num_workers=cfg["project"].get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )
    return ds, dl


def make_model(cfg, pretrained=True):
    pretrained = pretrained and cfg["model"].get("pretrained", True)

    try:
        if hasattr(models, "ResNet18_Weights"):
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
        else:
            model = models.resnet18(pretrained=pretrained)
    except Exception as e:
        if not cfg["model"].get("allow_random_init_on_weight_download_error", True):
            raise
        warnings.warn(f"Pretrained weights are not available, using random init: {e}")
        model = models.resnet18(weights=None) if hasattr(models, "ResNet18_Weights") else models.resnet18(pretrained=False)

    model.fc = nn.Linear(model.fc.in_features, cfg["model"]["num_classes"])
    return model


def load_model(cfg, path, device):
    model = make_model(cfg, pretrained=False)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state.get("model_state_dict", state))
    return model.to(device)


def calc_metrics(loss, y_true, y_pred, num_classes):
    avg = "binary" if num_classes == 2 else "macro"
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
    }


def run_epoch(model, loader, loss_fn, device, num_classes, optimizer=None, amp=False):
    train = optimizer is not None
    model.train(train)

    total_loss, y_true, y_pred = 0, [], []
    scaler = torch.cuda.amp.GradScaler(enabled=train and amp and device.type == "cuda")

    for x, y in tqdm(loader, desc="train" if train else "eval", leave=False):
        x, y = x.to(device), y.to(device)

        with torch.set_grad_enabled(train):
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=train and amp and device.type == "cuda"):
                out = model(x)
                loss = loss_fn(out, y)
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * x.size(0)
        y_true += y.cpu().tolist()
        y_pred += out.argmax(1).detach().cpu().tolist()

    return calc_metrics(total_loss / len(loader.dataset), y_true, y_pred, num_classes)


def tb_writer(cfg, name):
    path = Path(cfg["project"]["log_dir"]) / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    path.mkdir(parents=True, exist_ok=True)
    save_json(path / "params.json", cfg)
    return SummaryWriter(str(path))


def train_phase(cfg, phase, checkpoint_path=None):
    set_seed(cfg["project"]["seed"])
    p = cfg["training"][phase]
    device = device_from(cfg)
    num_classes = cfg["model"]["num_classes"]
    ds, loader = make_loader(cfg, p["train_dataset"], True, p["batch_size"])

    model = load_model(cfg, checkpoint_path, device) if checkpoint_path else make_model(cfg).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=p["learning_rate"], weight_decay=p.get("weight_decay", 0))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=p["step_size"], gamma=p["gamma"])
    writer = tb_writer(cfg, f"{p['run_name']}_train")
    writer.add_text("params", f"```json\n{json.dumps(cfg, ensure_ascii=False, indent=2)}\n```")

    history = []
    for epoch in range(1, p["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        metrics = run_epoch(model, loader, loss_fn, device, num_classes, optimizer, p.get("amp", True))
        scheduler.step()

        row = {"epoch": epoch, "learning_rate": lr, **metrics}
        history.append(row)
        for k, v in metrics.items():
            writer.add_scalar(f"train/{k}", v, epoch)
        writer.add_scalar("train/lr", lr, epoch)
        print(f"[{phase}] {epoch}/{p['epochs']} loss={metrics['loss']:.4f} acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")

    result = {
        "phase": phase,
        "split": "train",
        "epochs": p["epochs"],
        "samples": len(ds),
        "device": str(device),
        "checkpoint_loaded": str(checkpoint_path) if checkpoint_path else None,
        **history[-1],
    }

    mkdir_for(p["model_path"])
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "metrics": result}, p["model_path"])
    mkdir_for(p["history_path"])
    pd.DataFrame(history).to_csv(p["history_path"], index=False)
    save_json(p["train_metrics_path"], result)
    writer.close()
    return result


def evaluate_phase(cfg, phase, checkpoint_path=None, dataset_key=None, metrics_path=None):
    set_seed(cfg["project"]["seed"])
    p = cfg["training"][phase]
    device = device_from(cfg)
    ds, loader = make_loader(cfg, dataset_key or p["test_dataset"], False, p["batch_size"])

    model = load_model(cfg, checkpoint_path or p["model_path"], device)
    metrics = run_epoch(model, loader, nn.CrossEntropyLoss(), device, cfg["model"]["num_classes"])
    result = {"phase": phase, "split": "test", "samples": len(ds), "device": str(device), **metrics}

    save_json(metrics_path or p["test_metrics_path"], result)
    writer = tb_writer(cfg, f"{p['run_name']}_test")
    for k, v in metrics.items():
        writer.add_scalar(f"test/{k}", v, 0)
    writer.close()

    print(f"[{phase}] test loss={metrics['loss']:.4f} acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")
    return result


def s3_client(cfg):
    import boto3
    from botocore.client import Config

    s3 = cfg["s3"]
    return boto3.client(
        "s3",
        endpoint_url=s3["endpoint_url"],
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", s3["access_key_id"]),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", s3["secret_access_key"]),
        region_name=s3.get("region_name", "us-east-1"),
        config=Config(signature_version="s3v4"),
    )


def upload_phase(cfg, phase, metadata_path=None):
    s3, p = cfg["s3"], cfg["training"][phase]
    path = Path(p["model_path"])
    if not path.exists():
        raise FileNotFoundError(path)

    client = s3_client(cfg)
    try:
        client.head_bucket(Bucket=s3["bucket"])
    except Exception:
        client.create_bucket(Bucket=s3["bucket"])

    key = s3["artifacts"][phase]
    client.upload_file(str(path), s3["bucket"], key)
    info = {"bucket": s3["bucket"], "key": key, "uri": f"s3://{s3['bucket']}/{key}", "local_path": str(path)}
    if metadata_path:
        save_json(metadata_path, info)
    print(f"uploaded: {info['uri']}")
    return info


def download_phase(cfg, phase, output_path=None):
    s3, p = cfg["s3"], cfg["training"][phase]
    key = s3["artifacts"][phase]
    out = output_path or p["model_path"]
    mkdir_for(out)
    s3_client(cfg).download_file(s3["bucket"], key, out)

    info = {"bucket": s3["bucket"], "key": key, "uri": f"s3://{s3['bucket']}/{key}", "local_path": str(out)}
    print(f"downloaded: {info['uri']} -> {out}")
    return info


def compare_metrics(cfg, write_file=True):
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    base_cfg = cfg["training"]["base"]
    fine_cfg = cfg["training"]["finetune"]
    base = {"train": read(base_cfg["train_metrics_path"]), "test": read(base_cfg["test_metrics_path"])}
    fine = {"train": read(fine_cfg["train_metrics_path"]), "test": read(fine_cfg["test_metrics_path"])}
    delta = {k: fine["test"][k] - base["test"][k] for k in ["loss", "accuracy", "f1", "precision", "recall"]}

    result = {
        "base": base,
        "finetune": fine,
        "delta_finetune_minus_base": delta,
        "best_by_test_f1": "finetune" if fine["test"]["f1"] >= base["test"]["f1"] else "base",
    }
    result["conclusion"] = (
        "Дообученная модель лучше по test F1."
        if result["best_by_test_f1"] == "finetune"
        else "Базовая модель лучше по test F1; стоит проверить переобучение и параметры дообучения."
    )

    if write_file:
        save_json(cfg["comparison"]["output_path"], result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ["train", "evaluate", "upload", "download"]:
        p = sub.add_parser(name)
        p.add_argument("--phase", choices=["base", "finetune"], required=True)
    sub.choices["train"].add_argument("--checkpoint")
    sub.choices["evaluate"].add_argument("--checkpoint")
    sub.choices["evaluate"].add_argument("--dataset")
    sub.choices["evaluate"].add_argument("--metrics-path")
    sub.choices["upload"].add_argument("--metadata-path")
    sub.choices["download"].add_argument("--output")
    sub.add_parser("compare")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.cmd == "train":
        train_phase(cfg, args.phase, args.checkpoint)
    elif args.cmd == "evaluate":
        evaluate_phase(cfg, args.phase, args.checkpoint, args.dataset, args.metrics_path)
    elif args.cmd == "upload":
        upload_phase(cfg, args.phase, args.metadata_path)
    elif args.cmd == "download":
        download_phase(cfg, args.phase, args.output)
    else:
        compare_metrics(cfg)


if __name__ == "__main__":
    main()
