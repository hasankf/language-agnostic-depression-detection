import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", message=".*load_with_torchcodec.*")

import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from dataset import DAICDepressionDataset, PatientBagDataset
from train import LanguageAgnosticAcousticNet


def run_evaluation():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Running evaluation on device: {device}")

    test_seg_ds = DAICDepressionDataset(split="test")
    test_bag_ds = PatientBagDataset(test_seg_ds, bag_size=25)

    checkpoint = torch.load("output/best_model.pth", map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    threshold = float(checkpoint.get("best_threshold", 0.50))
    pros_mean = checkpoint["prosody_mean"].to(device)
    pros_std = checkpoint["prosody_std"].to(device)

    model = LanguageAgnosticAcousticNet(num_classes=2, prosody_dim=30)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    all_preds, all_targets, all_genders = [], [], []
    subj_preds, subj_targets, subj_genders, subj_probs, pids_list = [], [], [], [], []

    with torch.no_grad():
        for idx in range(len(test_bag_ds)):
            spec_bag, pros_bag, label, pid, gender, _ = test_bag_ds[idx]
            spec_in = spec_bag.unsqueeze(0).to(device)
            pros_norm = ((pros_bag.to(device) - pros_mean) / pros_std).clamp(-4.0, 4.0)
            pros_in = pros_norm.unsqueeze(0)

            pat_logits, _, _ = model.forward_patient_bag(spec_in, pros_in)
            dep_prob = float(torch.softmax(pat_logits, dim=-1)[0, 1].item())
            pat_pred = 1 if dep_prob >= threshold else 0

            pids_list.append(pid)
            subj_probs.append(dep_prob)
            subj_preds.append(pat_pred)
            subj_targets.append(label)
            subj_genders.append(gender)

            seg_logits = model(spec_bag.to(device), pros_norm)
            seg_probs = torch.softmax(seg_logits, dim=-1)[:, 1]
            seg_preds = (seg_probs >= threshold).long().cpu().numpy()
            all_preds.extend(seg_preds)
            all_targets.extend([label] * len(seg_preds))
            all_genders.extend([gender] * len(seg_preds))

    print("\n" + "=" * 65)
    print(f"     SEGMENT-LEVEL TEST METRICS (Threshold tau={threshold:.2f})     ")
    print("=" * 65)
    print(classification_report(all_targets, all_preds, target_names=test_seg_ds.classes))

    subj_acc = accuracy_score(subj_targets, subj_preds)
    subj_f1 = f1_score(subj_targets, subj_preds, average="macro")
    subj_auc = roc_auc_score(subj_targets, subj_probs)
    cm_patient = confusion_matrix(subj_targets, subj_preds)
    tn, fp, fn, tp = cm_patient.ravel()
    dep_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    norm_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    uar = 0.5 * (dep_recall + norm_spec)

    print("=" * 65)
    print(f"   PATIENT-LEVEL METRICS (Attention MIL | tau={threshold:.2f})    ")
    print("=" * 65)
    print(f"Total Test Patients:    {len(subj_targets)} (Normal: {tn + fp}, Depressed: {tp + fn})")
    print(f"Patient-Level Accuracy: {subj_acc * 100:.2f}%")
    print(f"Patient-Level Macro F1: {subj_f1 * 100:.2f}%")
    print(f"Patient-Level UAR:      {uar * 100:.2f}%")
    print(f"Patient-Level AUROC:    {subj_auc * 100:.2f}%")
    print(f"Depressed Recall:       {dep_recall * 100:.2f}% ({tp}/{tp + fn} caught)")
    print(f"Normal Specificity:     {norm_spec * 100:.2f}% ({tn}/{tn + fp} normal | {fp} false alarms)")
    print("-" * 65)

    for i, p in enumerate(pids_list):
        actual_str = "Depressed" if subj_targets[i] == 1 else "Normal"
        pred_str = "Depressed" if subj_preds[i] == 1 else "Normal"
        correct = "✅ Correct" if subj_targets[i] == subj_preds[i] else "❌ Missed"
        print(
            f"  • Patient {p} ({subj_genders[i]}): Actual={actual_str:<9} | "
            f"Predicted={pred_str:<9} (p={subj_probs[i]:.2f}) -> {correct}"
        )

    p_male_idx = [i for i, g in enumerate(subj_genders) if g.upper() == "M"]
    p_female_idx = [i for i, g in enumerate(subj_genders) if g.upper() == "F"]

    p_male_acc = (
        accuracy_score([subj_targets[i] for i in p_male_idx], [subj_preds[i] for i in p_male_idx])
        if p_male_idx
        else 0.0
    )
    p_female_acc = (
        accuracy_score([subj_targets[i] for i in p_female_idx], [subj_preds[i] for i in p_female_idx])
        if p_female_idx
        else 0.0
    )

    s_male_idx = [i for i, g in enumerate(all_genders) if str(g).upper() == "M"]
    s_female_idx = [i for i, g in enumerate(all_genders) if str(g).upper() == "F"]

    s_male_acc = (
        accuracy_score([all_targets[i] for i in s_male_idx], [all_preds[i] for i in s_male_idx])
        if s_male_idx
        else 0.0
    )
    s_female_acc = (
        accuracy_score([all_targets[i] for i in s_female_idx], [all_preds[i] for i in s_female_idx])
        if s_female_idx
        else 0.0
    )

    print("\n" + "=" * 65)
    print("                 GENDER SUBGROUP TEST ACCURACY                   ")
    print("=" * 65)
    print(f"Patient-Level Male Accuracy:   {p_male_acc * 100:.2f}% ({len(p_male_idx)} patients)")
    print(f"Patient-Level Female Accuracy: {p_female_acc * 100:.2f}% ({len(p_female_idx)} patients)")
    print(f"Gender Gap (Patient-Level):    {abs(p_female_acc - p_male_acc) * 100:.2f}%")
    print("-" * 65)
    print(f"Segment-Level Male Accuracy:   {s_male_acc * 100:.2f}% ({len(s_male_idx)} segments)")
    print(f"Segment-Level Female Accuracy: {s_female_acc * 100:.2f}% ({len(s_female_idx)} segments)")
    print("=" * 65)

    cm_seg = confusion_matrix(all_targets, all_preds)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    sns.heatmap(
        cm_seg,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=test_seg_ds.classes,
        yticklabels=test_seg_ds.classes,
        ax=axes[0],
    )
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("Actual Class")
    axes[0].set_title("Segment-Level (1,050 Clips)")

    sns.heatmap(
        cm_patient,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=test_seg_ds.classes,
        yticklabels=test_seg_ds.classes,
        ax=axes[1],
    )
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("Actual Class")
    axes[1].set_title("Patient-Level (42 Participants)")

    plt.tight_layout()
    plt.savefig("output/confusion_matrix.png")
    print("\nSaved confusion matrices to output/confusion_matrix.png")


if __name__ == "__main__":
    run_evaluation()
