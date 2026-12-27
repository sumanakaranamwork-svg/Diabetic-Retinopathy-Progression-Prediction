"""Train and evaluate the per-image ResNet18 severity classifier."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import random

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)

from eye_severity import GRADES, SEED, retina_mask, prepare

NORMALIZE = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])


def balance_training(labels, work):
    """Save actual augmented training images and their provenance."""
    work = Path(work)
    train = labels[labels.split == "train"].copy()
    train["augmented"] = False
    counts = train.grade.value_counts().reindex(GRADES, fill_value=0)
    if (counts == 0).any():
        raise ValueError("Every grade must be present in training")
    target = int(counts.max())
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=15, scale=(.95, 1.05), fill=0),
        transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.1)])
    out = work / "augmented"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for grade in GRADES:
        originals = train[train.grade == grade].sample(frac=1, random_state=SEED)
        for n in range(target - int(counts[grade])):
            if n and n % 250 == 0:
                print(f"Augmenting grade {grade}: {n}/{target - int(counts[grade])}", flush=True)
            row = originals.iloc[n % len(originals)].copy()
            with Image.open(work / row.image) as im:
                aug = np.asarray(transform(im.convert("RGB"))).copy()
            mask = retina_mask(aug)
            aug = cv2.bitwise_and(aug, aug, mask=mask)
            path = out / f"grade{grade}_{n:05d}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(aug, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Cannot save {path}")
            row["image"] = str(path.relative_to(work))
            row["augmented"] = True
            rows.append(row)
    balanced = pd.concat([train, pd.DataFrame(rows)], ignore_index=True) if rows else train
    if balanced.grade.value_counts().nunique() != 1 or set(balanced.split) != {"train"}:
        raise ValueError("Training balance or split check failed")
    balanced.to_csv(work / "train_balanced.csv", index=False)
    return balanced


class Photos(Dataset):
    def __init__(self, frame, root):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with Image.open(self.root / row.image) as image:
            x = NORMALIZE(image.convert("RGB"))
        return x, int(row.grade) - 1


def backbone(pretrained=True):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Identity()
    return model.eval()


def features(frame, work, model, tag):
    """Extract frozen CNN features; cache by image metadata and preprocessing version."""
    work = Path(work)
    manifest = [(str(work / row.image), (work / row.image).stat().st_size,
                 (work / row.image).stat().st_mtime_ns, int(row.grade))
                for row in frame.itertuples(index=False)]
    digest = hashlib.sha256(json.dumps([manifest, "resnet18-v1-224"]).encode()).hexdigest()
    cache = work / "features"
    cache.mkdir(exist_ok=True)
    path = cache / f"{tag}-{digest}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            return f["x"], f["y"]
    xs, ys = [], []
    with torch.no_grad():
        for x, y in DataLoader(Photos(frame, work), batch_size=32, shuffle=False):
            xs.append(model(x).numpy())
            ys.append(y.numpy())
    x, y = np.concatenate(xs), np.concatenate(ys)
    np.savez(path, x=x, y=y)
    return x, y


class Classifier(nn.Module):
    def __init__(self, dropout=.3):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(512, 128), nn.ReLU(),
                                    nn.Dropout(dropout), nn.Linear(128, 5))

    def forward(self, x):
        return self.layers(x)


def probabilities(model, x):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.as_tensor(x, dtype=torch.float32)), dim=1).numpy()


def fit_head(x, y, xv, yv, lr, dropout, epochs=25, patience=5):
    torch.manual_seed(SEED)
    model = Classifier(dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    xv = torch.as_tensor(xv, dtype=torch.float32)
    yv = torch.as_tensor(yv, dtype=torch.long)
    rng = torch.Generator().manual_seed(SEED)
    best, state, best_epoch, stale = -1., None, 0, 0
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.
        for idx in torch.randperm(len(xt), generator=rng).split(32):
            optimizer.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            logits = model(xv)
            val_loss = loss_fn(logits, yv).item()
            pred = logits.argmax(1).numpy()
        score = f1_score(yv.numpy(), pred, labels=range(5), average="macro", zero_division=0)
        log.append({"epoch": epoch, "train_loss": loss_sum / len(xt),
                    "validation_loss": val_loss, "validation_accuracy": accuracy_score(yv, pred),
                    "validation_macro_f1": score})
        if score > best + 1e-6:
            best, state, best_epoch, stale = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return state, best, best_epoch, log


def train(work, results):
    work, results = Path(work), Path(results)
    results.mkdir(parents=True, exist_ok=True)
    if (work / "test_started.json").exists():
        raise RuntimeError("This experiment has already used its test set. Start a new study with fresh test patients.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    random.seed(SEED)
    np.random.seed(SEED)
    labels = pd.read_csv(work / "labels.csv")
    print("Balancing training images", flush=True)
    train_frame = balance_training(labels, work)
    original_counts = labels[labels.split == "train"].grade.value_counts().reindex(GRADES, fill_value=0)
    balanced_counts = train_frame.grade.value_counts().reindex(GRADES, fill_value=0)
    pd.DataFrame({"grade": GRADES, "original": original_counts.to_numpy(),
                  "augmented": (balanced_counts - original_counts).to_numpy(),
                  "balanced": balanced_counts.to_numpy()}).to_csv(
                      results / "augmentation_counts.csv", index=False)
    val = labels[labels.split == "validation"]
    net = backbone()
    print("Extracting training and validation features", flush=True)
    x, y = features(train_frame, work, net, "train-balanced")
    xv, yv = features(val, work, net, "validation")
    logs, epochs_log, best_score, chosen = [], [], -1., None

    def trial(lr, dropout, stage):
        nonlocal best_score, chosen
        name = f"lr{lr:g}_drop{dropout:g}"
        print("Training", name, flush=True)
        state, score, epoch, history = fit_head(x, y, xv, yv, lr, dropout)
        logs.append({"run": name, "stage": stage, "learning_rate": lr, "dropout": dropout,
                     "best_epoch": epoch, "validation_macro_f1": score,
                     "validation_accuracy": history[epoch - 1]["validation_accuracy"]})
        epochs_log.extend({"run": name, **entry} for entry in history)
        if score > best_score:
            best_score, chosen = score, {"state": state, "dropout": dropout,
                                         "learning_rate": lr, "run": name}

    for lr in (3e-4, 1e-3, 1e-4, 3e-5):
        trial(lr, .3, "learning_rate")
    selected_lr = chosen["learning_rate"]
    for dropout in (0., .5):
        trial(selected_lr, dropout, "dropout")
    pd.DataFrame(logs).to_csv(results / "tuning_log.csv", index=False)
    pd.DataFrame(epochs_log).to_csv(results / "training_history.csv", index=False)
    torch.save({**chosen, "backbone": net.state_dict()}, work / "final_model.pth")
    (results / "selected_settings.json").write_text(json.dumps({
        "run": chosen["run"], "dropout": chosen["dropout"], "learning_rate": chosen["learning_rate"],
        "selection_metric": "validation macro F1", "seed": SEED,
        "backbone": "ImageNet ResNet18 frozen", "optimizer": "AdamW",
        "weight_decay": 1e-4, "batch_size": 32, "max_epochs": 25, "patience": 5}, indent=2), encoding="utf8")
    return chosen["run"]


def load_model(work):
    checkpoint = torch.load(Path(work) / "final_model.pth", map_location="cpu", weights_only=True)
    net = backbone(pretrained=False)
    net.load_state_dict(checkpoint["backbone"])
    head = Classifier(checkpoint["dropout"]).eval()
    head.load_state_dict(checkpoint["state"])
    return net.eval(), head


def metric_tables(y, probs):
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=range(5))
    rows = []
    for k, grade in enumerate(GRADES):
        tp = int(cm[k, k])
        fn = int(cm[k, :].sum() - tp)
        fp = int(cm[:, k].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        binary = np.asarray(y) == k
        auc = roc_auc_score(binary, probs[:, k]) if binary.any() and not binary.all() else np.nan
        rows.append({"grade": grade, "support": tp + fn,
                     "class_accuracy": tp / (tp + fn) if tp + fn else np.nan,
                     "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                     "specificity": tn / (tn + fp) if tn + fp else np.nan,
                     "roc_auc": auc})
    table = pd.DataFrame(rows)
    summary = {"accuracy": accuracy_score(y, pred),
               "balanced_accuracy": table.sensitivity.mean(),
               "macro_f1": f1_score(y, pred, labels=range(5), average="macro", zero_division=0),
               "macro_sensitivity": table.sensitivity.mean(),
               "macro_specificity": table.specificity.mean(), "macro_roc_auc": table.roc_auc.mean()}
    return summary, table, cm


def evaluate_test(work, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    work, results = Path(work), Path(results)
    results.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(work / "labels.csv")
    test = labels[labels.split == "test"].reset_index(drop=True)
    if test.empty:
        raise ValueError("No test images")
    net, head = load_model(work)
    # Lock the test before inference. A failed run requires a documented recovery.
    with (work / "test_started.json").open("x", encoding="utf8") as lock:
        json.dump({"study_seed": SEED, "images": len(test)}, lock)
    x, y = features(test, work, net, "test")
    probs = probabilities(head, x)
    pred = probs.argmax(axis=1)
    saved = test[["key", "patient_id", "eye", "visit", "grade", "image"]].copy()
    saved["predicted_grade"] = pred + 1
    for k, grade in enumerate(GRADES):
        saved[f"prob_grade_{grade}"] = probs[:, k]
    saved.to_csv(work / "test_predictions.csv", index=False)
    summary, table, cm = metric_tables(y, probs)
    pd.DataFrame([summary]).to_csv(results / "test_metrics.csv", index=False)
    table.to_csv(results / "class_metrics.csv", index=False)
    pd.DataFrame(cm, index=GRADES, columns=GRADES).to_csv(results / "confusion_counts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, values, fmt, title in [
        (axes[0], cm, "d", "Counts"),
        (axes[1], cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), ".2f", "Row proportions")]:
        ax.imshow(values, cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, format(values[i, j], fmt), ha="center", va="center")
        ax.set(xticks=range(5), yticks=range(5), xticklabels=GRADES, yticklabels=GRADES,
               xlabel="Predicted grade", ylabel="Actual grade", title=title)
    fig.tight_layout()
    fig.savefig(results / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, grade in enumerate(GRADES):
        binary = y == k
        if binary.any() and not binary.all():
            fpr, tpr, _ = roc_curve(binary, probs[:, k])
            ax.plot(fpr, tpr, label=f"Grade {grade} AUC {roc_auc_score(binary, probs[:, k]):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "roc_curves.png", dpi=160)
    plt.close(fig)
    eye_rows = []
    for eye, group in saved.groupby("eye"):
        y_eye = group.grade.to_numpy() - 1
        p_eye = group[[f"prob_grade_{g}" for g in GRADES]].to_numpy()
        eye_summary, _, _ = metric_tables(y_eye, p_eye)
        eye_rows.append({"eye": eye, "images": len(group), **eye_summary})
    pd.DataFrame(eye_rows).to_csv(results / "eye_metrics.csv", index=False)
    return summary


def training_plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = Path(results)
    selected = json.loads((results / "selected_settings.json").read_text(encoding="utf8"))["run"]
    log = pd.read_csv(results / "training_history.csv")
    log = log[log.run == selected]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(log.epoch, log.train_loss, label="Training")
    axes[0].plot(log.epoch, log.validation_loss, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(log.epoch, log.validation_macro_f1)
    axes[1].set(xlabel="Epoch", ylabel="Validation macro F1")
    fig.tight_layout()
    fig.savefig(results / "training_curves.png", dpi=160)
    plt.close(fig)


def augmentation_preview(work):
    """Save a local contact sheet of original and augmented training images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    work = Path(work)
    frame = pd.read_csv(work / "train_balanced.csv")
    fig, axes = plt.subplots(5, 3, figsize=(8, 13), squeeze=False)
    for i, grade in enumerate(GRADES):
        subset = frame[frame.grade == grade]
        examples = pd.concat([subset[~subset.augmented].head(1),
                              subset[subset.augmented].head(2)])
        for j, ax in enumerate(axes[i]):
            ax.axis("off")
            if j < len(examples):
                row = examples.iloc[j]
                with Image.open(work / row.image) as image:
                    ax.imshow(image.convert("RGB"))
                ax.set_title(f"Grade {grade} · {'augmented' if row.augmented else 'original'}")
    fig.tight_layout()
    path = work / "augmentation_preview.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def explain(work):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    work = Path(work)
    predictions = pd.read_csv(work / "test_predictions.csv")
    net, head = load_model(work)
    out = work / "gradcam"
    out.mkdir(exist_ok=True)
    for grade in GRADES:
        subset = predictions[predictions.grade == grade]
        correct = subset[subset.predicted_grade == grade].head(2)
        wrong = subset[subset.predicted_grade != grade].head(2)
        examples = pd.concat([correct, wrong])
        if examples.empty:
            continue
        fig, axes = plt.subplots(len(examples), 2, figsize=(7, 3.5 * len(examples)), squeeze=False)
        for i, row in enumerate(examples.itertuples(index=False)):
            with Image.open(work / row.image) as im:
                rgb = np.asarray(im.convert("RGB").resize((224, 224))).copy()
                x = NORMALIZE(im.convert("RGB")).unsqueeze(0).requires_grad_(True)
            captured = []
            hook = net.layer4[-1].register_forward_hook(lambda m, a, out: captured.append(out))
            try:
                logits = head(net(x))
                p = torch.softmax(logits, 1)[0].detach().numpy()
                k = int(p.argmax())
                grad = torch.autograd.grad(logits[0, k], captured[0])[0]
                cam = torch.relu((grad.mean((2, 3), keepdim=True) * captured[0]).sum(1, keepdim=True))
                cam = torch.nn.functional.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)
                heat = cam[0, 0].detach().numpy()
                heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
            finally:
                hook.remove()
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title(f"True {grade}, predicted {k+1}, p={p[k]:.2f}")
            axes[i, 1].imshow(rgb)
            axes[i, 1].imshow(heat, cmap="jet", alpha=.4, vmin=0, vmax=1)
            axes[i, 1].set_title("Grad-CAM")
            for ax in axes[i]:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"grade_{grade}.png", dpi=140)
        plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "train", "evaluate", "explain", "plots", "preview"])
    parser.add_argument("--data", default="dataset/retinal-dr-longitudinal")
    parser.add_argument("--work", default="data/eye_severity")
    parser.add_argument("--results", default="eye_results")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.step == "prepare":
        prepare(args.data, args.work, args.results)
    elif args.step == "train":
        print(train(args.work, args.results))
    elif args.step == "evaluate":
        print(evaluate_test(args.work, args.results))
        training_plot(args.results)
    elif args.step == "explain":
        print(explain(args.work))
    elif args.step == "preview":
        print(augmentation_preview(args.work))
    else:
        training_plot(args.results)


if __name__ == "__main__":
    main()
