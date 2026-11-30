import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", message=".*load_with_torchcodec.*")

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)
import matplotlib.pyplot as plt

from train import LanguageAgnosticAcousticNet
from dataset_italian import ItalianAndroidsDataset, ItalianPatientBagDataset


def load_frozen_checkpoint(ckpt_path, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. Ensure your frozen model is saved in output/."
        )
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    model = LanguageAgnosticAcousticNet(num_classes=2, prosody_dim=30, dropout_rate=0.35).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    tau = float(ckpt.get("best_threshold", 0.54))
    eng_mean = ckpt["prosody_mean"].to(device)
    eng_std = ckpt["prosody_std"].to(device)
    return model, tau, eng_mean, eng_std


def run_zero_shot_pass(model, cached_bags, pros_mean, pros_std, tau, device):
    probs_list, targets_list, genders_list, pids_list, cos_sims = [], [], [], [], []

    with torch.no_grad():
        for spec_bag, pros_bag, label, pid, gender in cached_bags:
            spec_dev = spec_bag.to(device)
            pros_norm = ((pros_bag.to(device) - pros_mean) / pros_std).clamp(-4.0, 4.0)

            logits, emb_fwd, _ = model.forward_patient_bag(spec_dev, pros_norm)
            prob_dep = float(torch.softmax(logits, dim=-1)[0, 1].item())

            # Measure lexical-order invariance on unseen Italian speech
            spec_bwd = torch.flip(spec_dev, dims=[-1]).clone()
            spec_bwd[:, :, 1, :, :] = -spec_bwd[:, :, 1, :, :]
            _, emb_bwd, _ = model.forward_patient_bag(spec_bwd, pros_norm)
            cos_sim = float(F.cosine_similarity(emb_fwd, emb_bwd, dim=-1).item())

            probs_list.append(prob_dep)
            targets_list.append(label)
            genders_list.append(gender)
            pids_list.append(pid)
            cos_sims.append(cos_sim)

    preds_list = [1 if p >= tau else 0 for p in probs_list]

    acc = accuracy_score(targets_list, preds_list) * 100.0
    macro_f1 = f1_score(targets_list, preds_list, average="macro") * 100.0
    uar = balanced_accuracy_score(targets_list, preds_list) * 100.0
    auroc = roc_auc_score(targets_list, probs_list) * 100.0

    cm = confusion_matrix(targets_list, preds_list, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = (tn / max(tn + fp, 1)) * 100.0
    recall_dep = (tp / max(tp + fn, 1)) * 100.0

    # Gender subgroup fairness
    m_correct = [int(p == y) for p, y, g in zip(preds_list, targets_list, genders_list) if g == "M"]
    f_correct = [int(p == y) for p, y, g in zip(preds_list, targets_list, genders_list) if g == "F"]
    male_acc = (np.mean(m_correct) * 100.0) if m_correct else float("nan")
    female_acc = (np.mean(f_correct) * 100.0) if f_correct else float("nan")
    gender_gap = abs(male_acc - female_acc) if (m_correct and f_correct) else float("nan")

    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "uar": uar,
        "auroc": auroc,
        "recall_dep": recall_dep,
        "specificity": specificity,
        "cm": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "male_acc": male_acc,
        "male_n": len(m_correct),
        "female_acc": female_acc,
        "female_n": len(f_correct),
        "gender_gap": gender_gap,
        "mean_cos_sim": float(np.mean(cos_sims)),
        "probs": probs_list,
        "preds": preds_list,
        "targets": targets_list,
        "genders": genders_list,
        "pids": pids_list,
    }


def print_report(title, res, tau):
    print("\n=================================================================")
    print(f"  {title} (tau={tau:.2f})")
    print("=================================================================")
    print(f"Total Italian Speakers: {len(res['targets'])} (Normal: {res['tn'] + res['fp']}, Depressed: {res['tp'] + res['fn']})")
    print(f"Patient-Level Accuracy: {res['acc']:.2f}% ({res['tn'] + res['tp']}/{len(res['targets'])})")
    print(f"Patient-Level Macro F1: {res['macro_f1']:.2f}%")
    print(f"Patient-Level UAR:      {res['uar']:.2f}%")
    print(f"Patient-Level AUROC:    {res['auroc']:.2f}%")
    print(f"Depressed Recall:       {res['recall_dep']:.2f}% ({res['tp']}/{res['tp'] + res['fn']} caught)")
    print(f"Normal Specificity:     {res['specificity']:.2f}% ({res['tn']}/{res['tn'] + res['fp']} normal | {res['fp']} false alarms)")
    print(f"Lexical-Order CosSim:   {res['mean_cos_sim']:.4f} (Forward vs. Time-Reversed Speech)")
    print("-----------------------------------------------------------------")
    print(f"Male Accuracy:          {res['male_acc']:.2f}% ({res['male_n']} speakers)")
    print(f"Female Accuracy:        {res['female_acc']:.2f}% ({res['female_n']} speakers)")
    print(f"Gender Subgroup Gap:    {res['gender_gap']:.2f}%")
    print("=================================================================")


def main():
    parser = argparse.ArgumentParser(description="Zero-Shot Cross-Lingual Evaluation on Italian Androids-Corpus")
    parser.add_argument("--corpus_dir", type=str, default="Androids-Corpus")
    parser.add_argument("--task", type=str, default="interview", choices=["interview", "reading"])
    parser.add_argument("--ckpt", type=str, default="output/daic_woz_best_model.pth")
    args = parser.parse_args()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    ckpt_path = args.ckpt if os.path.exists(args.ckpt) else "output/best_model.pth"
    print(f"Running frozen zero-shot Italian evaluation on device: {device}")
    print(f"Loaded English checkpoint: {ckpt_path}")

    model, tau, eng_mean, eng_std = load_frozen_checkpoint(ckpt_path, device)

    it_seg_ds = ItalianAndroidsDataset(
        corpus_dir=args.corpus_dir,
        task=args.task,
        segments_per_patient=25,
    )
    it_bag_ds = ItalianPatientBagDataset(it_seg_ds, bag_size=25)
    it_loader = DataLoader(it_bag_ds, batch_size=1, shuffle=False, num_workers=0)

    print(f"Extracting 25-segment bags for {len(it_bag_ds)} Italian speakers ({args.task} task)...")
    cached_bags = []
    all_it_prosody = []
    for spec_bag, pros_bag, label, pid, gender, _ in it_loader:
        cached_bags.append((spec_bag, pros_bag, int(label.item()), str(pid[0]), str(gender[0])))
        all_it_prosody.append(pros_bag.squeeze(0))

    # Mode 1: Strict Zero-Shot (uses English training prosody statistics)
    strict_res = run_zero_shot_pass(model, cached_bags, eng_mean, eng_std, tau, device)
    print_report(f"MODE 1: STRICT ZERO-SHOT ({args.task.upper()})", strict_res, tau)

    # Mode 2: Unsupervised Target-Language Calibration (uses unlabeled Italian audio mean/std)
    stacked_it_pros = torch.cat(all_it_prosody, dim=0).to(device)
    it_mean = stacked_it_pros.mean(dim=0)
    it_std = stacked_it_pros.std(dim=0).clamp(min=1e-4)

    calib_res = run_zero_shot_pass(model, cached_bags, it_mean, it_std, tau, device)
    print_report(f"MODE 2: UNLABELED PROSODY CALIBRATION ({args.task.upper()})", calib_res, tau)

    # Save side-by-side confusion matrices
    os.makedirs("output", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    panels = [
        (strict_res["cm"], f"Strict Zero-Shot (AUROC: {strict_res['auroc']:.1f}%)", "Blues"),
        (calib_res["cm"], f"Unlabeled Calibration (AUROC: {calib_res['auroc']:.1f}%)", "Greens"),
    ]
    for ax, (cm, title, cmap) in zip(axes, panels):
        im = ax.imshow(cm, cmap=cmap)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Depressed"])
        ax.set_yticklabels(["Normal", "Depressed"])
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title(title)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=13, fontweight="bold",
                )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_png = f"output/italian_{args.task}_confusion_matrix.png"
    plt.savefig(out_png)
    print(f"\nSaved Italian confusion matrices to {out_png}")


if __name__ == "__main__":
    main()
