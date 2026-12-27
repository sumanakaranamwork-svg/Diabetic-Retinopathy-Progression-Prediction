"""Five-grade, per-eye, per-visit fundus image classification."""
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from PIL import Image

GRADES = [1, 2, 3, 4, 5]
SEED = 42


def read_rgb(path, size=1024):
    with Image.open(path) as image:
        image.draft("RGB", (size, size))
        image = image.convert("RGB")
        image.thumbnail((size, size))
        return np.asarray(image).copy()


def retina_mask(rgb):
    """Keep the largest connected retinal field, excluding corner text."""
    red = rgb[:, :, 0]
    binary = (red > 20).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No retinal field detected")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < rgb.shape[0] * rgb.shape[1] * 0.12:
        raise ValueError("Retinal field is too small")
    mask = np.zeros(red.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cv2.convexHull(contour)], -1, 255, thickness=-1)
    return cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def processed_image(path, size=320):
    rgb = read_rgb(path)
    mask = retina_mask(rgb)
    x, y, w, h = cv2.boundingRect(mask)
    masked = cv2.bitwise_and(rgb, rgb, mask=mask)[y:y+h, x:x+w]
    side = max(w, h)
    square = np.zeros((side, side, 3), dtype=np.uint8)
    top, left = (side-h)//2, (side-w)//2
    square[top:top+h, left:left+w] = masked
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


def printed_eye(path):
    """Read the fixed R/L glyph beside 'Color' when present.

    Return None for absent or unrecognised glyphs. Coordinates are relative
    to the original image, before any cropping or resizing.
    """
    with Image.open(path) as image:
        w, h = image.size
        patch = np.asarray(image.crop((int(.975*w), int(.895*h),
                                       int(.998*w), int(.945*h))).convert("L"))
    binary = (patch > 180).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    candidates = [(int(stats[i, cv2.CC_STAT_AREA]), int(stats[i, cv2.CC_STAT_HEIGHT]))
                  for i in range(1, n) if stats[i, cv2.CC_STAT_HEIGHT] > .015*h]
    if not candidates:
        return None
    area, height = max(candidates)
    scale = (3472 * 2320) / (w * h)
    area *= scale
    if 480 <= area <= 850:
        return "OS"
    if 1000 <= area <= 1550:
        return "OD"
    return None


def disc_eye(path):
    """Estimate laterality from the brightest disc-sized region in the field."""
    rgb = read_rgb(path, 768)
    mask = retina_mask(rgb)
    x, y, w, h = cv2.boundingRect(mask)
    green = rgb[y:y+h, x:x+w, 1].astype(np.float32)
    field = mask[y:y+h, x:x+w]
    # Local contrast suppresses gradual illumination changes.
    score = cv2.GaussianBlur(green, (0, 0), 8) - cv2.GaussianBlur(green, (0, 0), 35)
    inner = cv2.erode(field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55)))
    yy, xx = np.indices(score.shape)
    inner = (inner > 0) & (yy > .15*h) & (yy < .85*h)
    if not inner.any():
        return None, 0.0
    score[~inner] = -np.inf
    _, _, _, (cx, _) = cv2.minMaxLoc(score)
    offset = (cx - (w-1)/2) / w
    if abs(offset) < .06:
        return None, float(offset)
    return ("OD" if offset > 0 else "OS"), float(offset)


def grade_columns(workbook, sheet):
    columns = pd.read_excel(workbook, sheet_name=sheet, nrows=0).columns
    selected = {"ID": "patient_id"}
    for eye in ("OD", "OS"):
        matches = [c for c in columns if c.startswith(f"{eye} Grade")]
        if len(matches) != 1:
            raise ValueError(f"Expected one {eye} grade column in {sheet}")
        selected[matches[0]] = eye
    frame = pd.read_excel(workbook, sheet_name=sheet, usecols=list(selected))
    frame = frame.rename(columns=selected)
    if not frame.patient_id.is_unique:
        raise ValueError(f"Duplicate patient IDs in {sheet}")
    return frame.set_index("patient_id")


def patient_splits(frame, seed=SEED):
    """Stratify patients by their worst included grade."""
    rng = np.random.default_rng(seed)
    worst = frame.groupby("patient_id").grade.max()
    split = {}
    for grade in GRADES:
        ids = worst.index[worst == grade].to_numpy().copy()
        if len(ids) < 3:
            raise ValueError(f"Grade {grade} needs at least three patients")
        rng.shuffle(ids)
        n = max(1, round(.15 * len(ids)))
        if 2*n >= len(ids):
            n = 1
        split.update({int(p): "validation" for p in ids[:n]})
        split.update({int(p): "test" for p in ids[n:2*n]})
        split.update({int(p): "train" for p in ids[2*n:]})
    return split


def prepare(data_dir, work_dir, result_dir):
    data_dir, work_dir, result_dir = map(Path, (data_dir, work_dir, result_dir))
    if (work_dir / "test_started.json").exists():
        raise RuntimeError("This study has already used its test set. Use a new work directory for a new study.")
    work_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    workbook = data_dir / "Organized_Data of Patients.xlsx"
    grades = {visit: grade_columns(workbook, sheet) for visit, sheet in
              [("baseline", "Baseline"), ("followup", "2 year follow-up")]}
    manifest = pd.read_csv(data_dir / "corrected_manifest.csv")
    if manifest.key.duplicated().any():
        raise ValueError("Duplicate manifest keys")
    records, audit, checks = [], [], Counter()
    for number, row in enumerate(manifest.itertuples(index=False), 1):
        pid = int(row.patient_id)
        baseline, followup = data_dir / row.baseline_path, data_dir / row.followup_path
        try:
            printed = printed_eye(followup)
            b_eye, b_offset = disc_eye(baseline)
            f_eye, f_offset = disc_eye(followup)
        except (OSError, ValueError, cv2.error) as exc:
            audit.append({"key": row.key, "status": f"unreadable: {type(exc).__name__}"})
            continue
        if printed and f_eye:
            checks["printed_disc_comparable"] += 1
            checks["printed_disc_agree"] += int(printed == f_eye)
        if printed:
            eye, source = printed, "printed"
        elif b_eye and b_eye == f_eye and min(abs(b_offset), abs(f_offset)) >= .10:
            eye, source = b_eye, "disc_agreement"
        else:
            eye, source = None, "uncertain"
        audit.append({"key": row.key, "patient_id": pid, "printed": printed,
                      "baseline_disc": b_eye, "followup_disc": f_eye,
                      "baseline_offset": b_offset, "followup_offset": f_offset,
                      "eye": eye, "source": source, "status": "assigned" if eye else "excluded"})
        if eye:
            for visit, path in [("baseline", baseline), ("followup", followup)]:
                # A baseline image must agree with the assigned laterality.
                if visit == "baseline" and b_eye != eye:
                    continue
                if pid not in grades[visit].index:
                    continue
                value = pd.to_numeric(grades[visit].loc[pid, eye], errors="coerce")
                if value not in GRADES:
                    continue
                records.append({"key": row.key, "patient_id": pid, "eye": eye,
                                "eye_source": source, "visit": visit, "grade": int(value),
                                "source_path": str(path)})
        if number % 100 == 0:
            print(f"Checked {number}/{len(manifest)} pairs", flush=True)

    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("No reliably labelled images")
    # Discard ambiguous duplicate eye assignments within a visit.
    duplicate = frame.duplicated(["patient_id", "eye", "visit"], keep=False)
    checks["duplicate_eye_rows_excluded"] = int(duplicate.sum())
    frame = frame.loc[~duplicate].copy()
    splits = patient_splits(frame)
    frame["split"] = frame.patient_id.map(splits)
    out = work_dir / "processed"
    out.mkdir(exist_ok=True)
    for i, row in frame.iterrows():
        name = f"{row['key']}_{row['visit']}.png"
        destination = out / name
        if not cv2.imwrite(str(destination), cv2.cvtColor(processed_image(row.source_path), cv2.COLOR_RGB2BGR)):
            raise OSError(f"Cannot save {destination}")
        frame.loc[i, "image"] = str(destination.relative_to(work_dir))
    frame.to_csv(work_dir / "labels.csv", index=False)
    pd.DataFrame(audit).to_csv(work_dir / "eye_assignment_audit.csv", index=False)
    counts = frame.groupby(["split", "grade"]).size().unstack(fill_value=0).reindex(columns=GRADES, fill_value=0)
    counts.to_csv(result_dir / "split_grade_counts.csv")
    frame.groupby(["split", "eye", "grade"]).size().unstack(fill_value=0).reindex(columns=GRADES, fill_value=0).to_csv(result_dir / "eye_grade_counts.csv")
    pd.DataFrame([dict(checks)]).to_csv(result_dir / "eye_assignment_checks.csv", index=False)
    audit_summary(data_dir, work_dir, result_dir)
    return frame


def audit_summary(data_dir, work_dir, result_dir):
    data_dir, work_dir, result_dir = map(Path, (data_dir, work_dir, result_dir))
    workbook = data_dir / "Organized_Data of Patients.xlsx"
    rows, differences = [], []
    for visit, sheet in [("baseline", "Baseline"), ("followup", "2 year follow-up")]:
        table = grade_columns(workbook, sheet)
        for eye in ("OD", "OS"):
            values = pd.to_numeric(table[eye], errors="coerce").fillna(-1).astype(int)
            for grade, count in values.value_counts().sort_index().items():
                rows.append({"visit": visit, "eye": eye, "grade": "blank" if grade == -1 else grade,
                             "count": count})
        od = pd.to_numeric(table.OD, errors="coerce")
        os = pd.to_numeric(table.OS, errors="coerce")
        valid = od.isin(GRADES) & os.isin(GRADES)
        differences.append({"visit": visit, "patients_with_two_valid_grades": int(valid.sum()),
                            "different_eye_grades": int((valid & (od != os)).sum())})
    pd.DataFrame(rows).to_csv(result_dir / "workbook_grade_counts.csv", index=False)
    pd.DataFrame(differences).to_csv(result_dir / "eye_grade_differences.csv", index=False)
    labels = pd.read_csv(work_dir / "labels.csv")
    labels.groupby(["visit", "eye_source"]).size().rename("images").reset_index().to_csv(
        result_dir / "label_source_counts.csv", index=False)
    manifest = pd.read_csv(data_dir / "corrected_manifest.csv")
    eye_counts = manifest.groupby("patient_id").size().value_counts().sort_index()
    eye_counts.rename_axis("manifest_eyes_per_patient").rename("patients").to_csv(
        result_dir / "manifest_patient_eye_counts.csv")
    audit = pd.read_csv(work_dir / "eye_assignment_audit.csv")
    printed = audit.dropna(subset=["printed"]).groupby("patient_id").printed.agg(list)
    pairs = [eyes for eyes in printed if len(eyes) == 2]
    pd.DataFrame([{"patients_with_two_printed_eyes": len(pairs),
                   "opposite_printed_eyes": sum(set(eyes) == {"OD", "OS"} for eyes in pairs)}]).to_csv(
        result_dir / "printed_eye_pair_checks.csv", index=False)
    patients = labels.groupby("patient_id").split.nunique()
    split_patients = labels.groupby("split").patient_id.nunique()
    pd.DataFrame([{"split": split, "patients": int(count),
                   "patients_in_multiple_splits": int((patients > 1).sum())}
                  for split, count in split_patients.items()]).to_csv(
        result_dir / "patient_split_checks.csv", index=False)
