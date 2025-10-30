import os
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import json
import random
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, device='cpu'):
    return torch.load(path, map_location=device)


def train_one_epoch(model, dataloader, criterion, optimizer, device,
                    global_step=0, warmup_steps=0, base_lr=None, min_lr=0.0):

    model.train()
    losses = []
    preds = []
    targets = []
    for imgs, labels in tqdm(dataloader, desc='train', leave=False):
        if warmup_steps and global_step < warmup_steps and base_lr is not None:
            lr = min_lr + (base_lr - min_lr) * ((global_step + 1) / float(warmup_steps))
            for g in optimizer.param_groups:
                g['lr'] = lr

        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        preds.extend(out.argmax(dim=1).detach().cpu().numpy().tolist())
        targets.extend(labels.detach().cpu().numpy().tolist())

        global_step += 1

    acc = accuracy_score(targets, preds)
    return np.mean(losses), acc, global_step


def validate(model, dataloader, criterion, device):
    model.eval()
    losses = []
    preds = []
    targets = []
    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc='val', leave=False):
            imgs = imgs.to(device)
            labels = labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            losses.append(loss.item())
            preds.extend(out.argmax(dim=1).cpu().numpy().tolist())
            targets.extend(labels.cpu().numpy().tolist())
    acc = accuracy_score(targets, preds)
    return np.mean(losses), acc, targets, preds


def save_metrics(metrics_dict, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(metrics_dict, ensure_ascii=False) + '\n')


def compute_and_print_report(targets, preds, class_names=None, save_path=None):

    acc = accuracy_score(targets, preds)
    clf_report = classification_report(targets, preds, target_names=class_names, output_dict=False)

    print('\n=== Evaluation Report ===')
    print('Accuracy:', acc)
    print('\nClassification report:\n', clf_report)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'a', encoding='utf-8') as f:
            f.write('\n=== Evaluation Report ===\n')
            f.write(f'Accuracy: {acc}\n')
            f.write('\nClassification report:\n')
            f.write(clf_report)
            f.write('\n' + '='*50 + '\n\n')


def plot_metrics(jsonl_path, save_dir=None):

    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"metrics.jsonl not found at: {jsonl_path}")

    if save_dir is None:
        save_dir = os.path.dirname(jsonl_path)
    os.makedirs(save_dir, exist_ok=True)

    epochs = []
    train_accs, val_accs = [], []
    train_losses, val_losses = [], []

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                epochs.append(data['epoch'])
                train_accs.append(data['train_acc'])
                val_accs.append(data['val_acc'])
                train_losses.append(data['train_loss'])
                val_losses.append(data['val_loss'])
            except (KeyError, json.JSONDecodeError) as e:
                print(f"Skip invalid line: {line[:50]}... Error: {e}")
                continue

    if not epochs:
        raise ValueError("No valid data found in metrics.jsonl")

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accs, label='Train Accuracy', marker='o', linewidth=2)
    plt.plot(epochs, val_accs, label='Val Accuracy', marker='s', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    acc_plot_path = os.path.join(save_dir, 'accuracy_curve.png')
    plt.savefig(acc_plot_path, dpi=200)
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss', marker='o', linewidth=2)
    plt.plot(epochs, val_losses, label='Val Loss', marker='s', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    loss_plot_path = os.path.join(save_dir, 'loss_curve.png')
    plt.savefig(loss_plot_path, dpi=200)
    plt.show()

    print(f"Plots saved to:\n - {acc_plot_path}\n - {loss_plot_path}")
