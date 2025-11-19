import argparse
import os
import re
import torch
from dataset import build_dataloader
from model import build_model
from utils import validate, compute_and_print_report, set_seed

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--data-dir', type=str, default='./ButterflyClassificationDataset')
    p.add_argument('--save-dir', type=str, default='./results/val_only')
    p.add_argument('--load-ckpt', type=str, required=True)
    return p.parse_args()

def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    set_seed(args.seed)

    _, val_loader, num_classes, class_names = build_dataloader(args)
    if val_loader is None:
        print("ERROR!!")
        return

    model = build_model(num_classes=num_classes, load_ckpt=args.load_ckpt)
    model = model.to(device)
    model.eval()

    criterion = torch.nn.CrossEntropyLoss()

    os.makedirs(args.save_dir, exist_ok=True)
    existing_runs = []
    for d in os.listdir(args.save_dir):
        full_path = os.path.join(args.save_dir, d)
        if os.path.isdir(full_path):
            match = re.match(r'^run(\d+)$', d)
            if match:
                existing_runs.append(int(match.group(1)))

    next_run_id = max(existing_runs) + 1 if existing_runs else 1
    args.save_dir = os.path.join(args.save_dir, f"run{next_run_id}")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Saving to: {args.save_dir}")
    
    with torch.no_grad():
        val_loss, val_acc, val_targets, val_preds = validate(model, val_loader, criterion, device)

    print("评估结果:")
    print(f"   Val Loss: {val_loss:.4f}")
    print(f"   Val Acc : {val_acc:.4f}")

    report_save_path = os.path.join(args.save_dir, 'evaluation_report.txt')
    compute_and_print_report(val_targets, val_preds, class_names=class_names, save_path=report_save_path)
    print(f"\n详细评估报告已保存到: {report_save_path}")

if __name__ == '__main__':
    main()
