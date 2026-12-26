"""Image-only prediction of patient-level two-year DR severity.

Baseline images are grouped by patient. Follow-up grades are targets only.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

GRADES = [1, 2, 3, 4, 5]
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_patients(data_dir):
    """Use only baseline photographs as inputs and follow-up worse-eye grade as target."""
    data_dir = Path(data_dir)
    followup = pd.read_excel(data_dir / "Organized_Data of Patients.xlsx", sheet_name="2 year follow-up")
    if not followup["ID"].is_unique:
        raise ValueError("Follow-up patient IDs must be unique")
    target = pd.to_numeric(followup["At-risk Eye Grade（Worse eye）"], errors="coerce")
    labels = dict(zip(followup.loc[target.isin(GRADES), "ID"].astype(int),
                      target[target.isin(GRADES)].astype(int)))
    patients = {}
    for folder in sorted((data_dir / "baseline fundus images").iterdir()):
        if not folder.is_dir() or not folder.name.isdigit() or int(folder.name) not in labels:
            continue
        paths = sorted(p for p in folder.iterdir() if p.is_file() and
                       not p.name.startswith(".") and p.suffix.lower() in EXTENSIONS)
        if paths:
            patient_id = int(folder.name)
            if patient_id in patients:
                raise ValueError("Duplicate baseline patient folder")
            patients[patient_id] = {"grade": int(labels[patient_id]), "paths": paths}
    if not patients:
        raise ValueError("No baseline images with valid follow-up grades")
    return patients


def split_patients(patients, seed=SEED):
    """Stratify within grade, reserving at least one patient per split."""
    rng = np.random.default_rng(seed)
    splits = {"train": [], "validation": [], "test": []}
    for grade in GRADES:
        ids = sorted(pid for pid, row in patients.items() if row["grade"] == grade)
        if len(ids) < 3:
            raise ValueError(f"Grade {grade} needs at least 3 patients for three splits")
        rng.shuffle(ids)
        n_val = max(1, round(len(ids) * 0.15))
        n_test = max(1, round(len(ids) * 0.15))
        if n_val + n_test >= len(ids):
            n_val = n_test = 1
        splits["validation"].extend(ids[:n_val])
        splits["test"].extend(ids[n_val:n_val + n_test])
        splits["train"].extend(ids[n_val + n_test:])
    for values in splits.values():
        values.sort()
    sets = [set(values) for values in splits.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Patient overlap across splits")
    return splits


def image_transform(augment=False):
    steps = [transforms.Resize((224, 224))]
    if augment:
        # Mild changes preserve retinal structure and color information.
        steps += [transforms.RandomHorizontalFlip(),
                  transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)]
    return transforms.Compose(steps + [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


class Images(Dataset):
    def __init__(self, entries, augment=False):
        self.entries = entries
        self.transform = image_transform(augment)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        pid, path = self.entries[index]
        with Image.open(path) as image:
            # JPEG draft reduces decoding cost for large fundus photographs.
            image.draft("RGB", (448, 448))
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, pid


class Extractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone.fc = nn.Identity()

    def forward(self, images):
        return self.backbone(images)


def extract_features(patients, ids, extractor, augment=False, batch_size=32):
    entries = [(pid, path) for pid in ids for path in patients[pid]["paths"]]
    loader = DataLoader(Images(entries, augment), batch_size=batch_size, shuffle=False, num_workers=0)
    sums, counts = {}, {}
    extractor.eval()
    with torch.no_grad():
        for images, patient_ids in loader:
            vectors = extractor(images).cpu().numpy()
            for pid, vector in zip(patient_ids.tolist(), vectors):
                sums[pid] = sums.get(pid, np.zeros_like(vector)) + vector
                counts[pid] = counts.get(pid, 0) + 1
    return np.stack([sums[pid] / counts[pid] for pid in ids])


def cached_features(patients, ids, extractor, cache_dir, tag, augment=False, seed=SEED):
    # Cache keys include image metadata, split membership and augmentation settings.
    manifest = [(pid, str(path), path.stat().st_size, path.stat().st_mtime_ns)
                for pid in ids for path in patients[pid]["paths"]]
    digest = hashlib.sha256(json.dumps([manifest, augment, seed, "resnet18-imagenet-v1-v1"]).encode()).hexdigest()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{tag}-{digest}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    torch.manual_seed(seed)
    features = extract_features(patients, ids, extractor, augment)
    np.save(path, features)
    return features


def balanced_training(patients, ids, original, extractor, cache_dir):
    """Balance training with up to three augmented views per minority patient."""
    labels = np.array([patients[pid]["grade"] for pid in ids])
    counts = {g: int((labels == g).sum()) for g in GRADES}
    target = max(counts.values())
    features, targets = [original], [labels]
    rng = np.random.default_rng(SEED)
    for grade in GRADES:
        members = [pid for pid in ids if patients[pid]["grade"] == grade]
        needed = target - len(members)
        if needed <= 0:
            continue
        # Create a bounded pool of transformed views, then sample it to balance
        # the training rows. Repeated views remain in the training split.
        pool = []
        variants = min(3, (needed + len(members) - 1) // len(members))
        for repeat in range(variants):
            augmented = cached_features(patients, members, extractor, cache_dir,
                                        f"aug-g{grade}-r{repeat}", augment=True,
                                        seed=SEED + grade * 1000 + repeat)
            pool.append(augmented)
        pool = np.concatenate(pool)
        indices = np.concatenate([rng.permutation(len(pool))
                                  for _ in range((needed + len(pool) - 1) // len(pool))])[:needed]
        features.append(pool[indices])
        targets.append(np.full(needed, grade))
    return np.concatenate(features), np.concatenate(targets), counts


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 5))

    def forward(self, x):
        return self.layers(x)


def head_probabilities(head, features):
    head.eval()
    with torch.no_grad():
        return torch.softmax(head(torch.as_tensor(features, dtype=torch.float32)), dim=1).numpy()


def train_head(x_train, y_train, x_val, y_val, epochs=80):
    torch.manual_seed(SEED)
    head = Head()
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.as_tensor(x_train, dtype=torch.float32)
    y = torch.as_tensor(y_train - 1, dtype=torch.long)
    best_score, best_state, stale = -1.0, None, 0
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(x), generator=generator).split(64):
            optimizer.zero_grad()
            loss = loss_fn(head(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        pred = head_probabilities(head, x_val).argmax(axis=1) + 1
        score = f1_score(y_val, pred, labels=GRADES, average="macro", zero_division=0)
        if score > best_score + 1e-6:
            best_score, best_state, stale = score, copy.deepcopy(head.state_dict()), 0
        else:
            stale += 1
            if stale >= 12:
                break
    head.load_state_dict(best_state)
    return head.eval()


def evaluate(y, probabilities, model, split):
    pred = np.asarray(GRADES)[probabilities.argmax(axis=1)]
    cm = confusion_matrix(y, pred, labels=GRADES)
    rows = []
    for i, grade in enumerate(GRADES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        binary = np.asarray(y) == grade
        auc = roc_auc_score(binary, probabilities[:, i]) if binary.any() and not binary.all() else np.nan
        rows.append({"Model": model, "Split": split, "Grade": grade, "Support": tp + fn,
                     "Class accuracy (recall)": tp / (tp + fn) if tp + fn else np.nan,
                     "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                     "Specificity": tn / (tn + fp) if tn + fp else np.nan,
                     "ROC AUC (one vs rest)": auc})
    summary = {"Model": model, "Split": split, "Patients": len(y),
               "Accuracy": accuracy_score(y, pred),
               "Balanced accuracy": np.nanmean([r["Sensitivity"] for r in rows]),
               "Macro F1": f1_score(y, pred, labels=GRADES, average="macro", zero_division=0),
               "Macro ROC AUC": np.nanmean([r["ROC AUC (one vs rest)"] for r in rows])}
    return summary, rows, cm


def run(data_dir, output_dir, work_dir):
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output_dir, work_dir = Path(output_dir), Path(work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    patients = load_patients(data_dir)
    splits = split_patients(patients)
    split_table = pd.DataFrame([{"patient_id": pid, "split": split, "grade": patients[pid]["grade"],
                                 "images": len(patients[pid]["paths"])}
                                for split, ids in splits.items() for pid in ids])
    split_table.to_csv(work_dir / "patient_splits.csv", index=False)
    extractor = Extractor(pretrained=True).eval()
    cache = work_dir / "features"
    print("Extracting training and validation image features", flush=True)
    x_train = cached_features(patients, splits["train"], extractor, cache, "train")
    x_val = cached_features(patients, splits["validation"], extractor, cache, "validation")
    x_train, y_train, original_counts = balanced_training(
        patients, splits["train"], x_train, extractor, cache)
    y_val = np.array([patients[pid]["grade"] for pid in splits["validation"]])

    candidates = {
        "Random Forest": [RandomForestClassifier(n_estimators=300, max_depth=d,
                          random_state=SEED, n_jobs=-1) for d in (8, None)],
        "Logistic Regression": [make_pipeline(StandardScaler(), LogisticRegression(
                                 C=c, max_iter=3000, random_state=SEED)) for c in (0.1, 1.0)]
    }
    selected = {}
    for name, choices in candidates.items():
        print(f"Selecting {name} on validation patients", flush=True)
        best_score = -1
        for model in choices:
            model.fit(x_train, y_train)
            pred = model.predict(x_val)
            score = f1_score(y_val, pred, labels=GRADES, average="macro", zero_division=0)
            if score > best_score:
                best_score, selected[name] = score, model
    print("Training neural head with validation early stopping", flush=True)
    head = train_head(x_train, y_train, x_val, y_val)

    # A constant predictor based on the original training patients provides a
    # reference for interpreting accuracy in this imbalanced cohort.
    majority_grade = max(GRADES, key=lambda grade: original_counts[grade])

    # The test images are first processed after all model choices are complete.
    print("Evaluating the held-out test patients", flush=True)
    x_test = cached_features(patients, splits["test"], extractor, cache, "test")
    y_test = np.array([patients[pid]["grade"] for pid in splits["test"]])
    joblib.dump(selected, work_dir / "image_models.joblib")
    torch.save(head.state_dict(), work_dir / "head.pth")
    summaries, classes = [], []
    for split, x, y in [("validation", x_val, y_val), ("test", x_test, y_test)]:
        probabilities = {}
        for name, model in selected.items():
            if list(model.classes_) != GRADES:
                raise ValueError("Unexpected classifier class order")
            probabilities[name] = model.predict_proba(x)
        probabilities["ResNet18 + neural head"] = head_probabilities(head, x)
        majority_prob = np.zeros((len(y), len(GRADES)))
        majority_prob[:, GRADES.index(majority_grade)] = 1.0
        probabilities["Training majority baseline"] = majority_prob
        for name, prob in probabilities.items():
            summary, rows, cm = evaluate(y, prob, name, split)
            summaries.append(summary)
            classes.extend(rows)
            if split == "test":
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.imshow(cm, cmap="Blues")
                for i in range(5):
                    for j in range(5):
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
                ax.set(xticks=range(5), yticks=range(5), xticklabels=GRADES, yticklabels=GRADES,
                       xlabel="Predicted grade", ylabel="Actual grade", title=name)
                fig.tight_layout()
                fig.savefig(output_dir / (name.lower().replace(" ", "_").replace("+", "plus") + "_confusion.png"), dpi=160)
                plt.close(fig)
    pd.DataFrame(summaries).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame(classes).to_csv(output_dir / "class_metrics.csv", index=False)
    counts = {"original_train": original_counts,
              "balanced_train": {g: int((y_train == g).sum()) for g in GRADES},
              "splits": {s: {"patients": len(ids), "images": sum(len(patients[p]["paths"]) for p in ids),
                             "grades": {g: sum(patients[p]["grade"] == g for p in ids) for g in GRADES}}
                         for s, ids in splits.items()}}
    (output_dir / "split_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf8")
    return pd.DataFrame(summaries)


def explain_validation(data_dir, work_dir, destination):
    """Grad-CAM for the first validation patient's pooled prediction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    work_dir, destination = Path(work_dir), Path(destination)
    patients = load_patients(data_dir)
    splits = split_patients(patients)
    pid = splits["validation"][0]
    entries = [(pid, path) for path in patients[pid]["paths"]]
    images = torch.stack([Images(entries)[i][0] for i in range(len(entries))])
    images.requires_grad_(True)
    extractor = Extractor(pretrained=True).eval()
    head = Head().eval()
    head.load_state_dict(torch.load(work_dir / "head.pth", map_location="cpu", weights_only=True))
    captured = []
    handle = extractor.backbone.layer4[-1].register_forward_hook(
        lambda module, inputs, output: captured.append(output))
    try:
        logits = head(extractor(images).mean(dim=0, keepdim=True))
        predicted = int(logits.argmax(dim=1).item())
        gradient = torch.autograd.grad(logits[0, predicted], captured[0])[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cams = torch.relu((weights * captured[0]).sum(dim=1, keepdim=True)).detach()
        cams = torch.nn.functional.interpolate(cams, size=(224, 224), mode="bilinear", align_corners=False)
        cams = cams[:, 0].numpy()
    finally:
        handle.remove()
    fig, axes = plt.subplots(len(entries), 2, figsize=(8, 4 * len(entries)), squeeze=False)
    for i, (_, path) in enumerate(entries):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB").resize((224, 224)))
        cam = cams[i]
        cam = (cam - cam.min()) / max(float(cam.max() - cam.min()), 1e-8)
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title("Baseline image")
        axes[i, 1].imshow(rgb)
        axes[i, 1].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        axes[i, 1].set_title(f"Grad-CAM, predicted grade {GRADES[predicted]}")
        for axis in axes[i]:
            axis.axis("off")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="dataset/retinal-dr-longitudinal")
    parser.add_argument("--output", default="image_results")
    parser.add_argument("--work", default="models/image_only")
    args = parser.parse_args()
    print(run(args.data, args.output, args.work).to_string(index=False))


if __name__ == "__main__":
    main()
