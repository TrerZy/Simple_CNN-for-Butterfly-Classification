import argparse
import os
import re
import torch
from dataset import build_dataloader
from model import build_model
from utils import train_one_epoch, validate, save_checkpoint, save_metrics, compute_and_print_report, set_seed, plot_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--min-lr', type=float, default=1e-6, help='minimum lr for cosine scheduler and warmup start')
    p.add_argument('--lr-warmup-epochs', type=int, default=0, help='number of epochs for linear warmup')
    p.add_argument('--data-dir', type=str, default='./ButterflyClassificationDataset')
    p.add_argument('--save-dir', type=str, default='./results', help='path for saving checkpoints and logs')
    p.add_argument('--load-ckpt', type=str, default=None, help='path to load checkpoint from')
    return p.parse_args()


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    set_seed(args.seed)

    train_loader, val_loader, num_classes, class_names = build_dataloader(args)

    model = build_model(num_classes=num_classes, load_ckpt=args.load_ckpt)
    model = model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    base_lr = args.lr
    min_lr = args.min_lr

    remaining_epochs = max(0, args.epochs - args.lr_warmup_epochs)
    scheduler = None
    if remaining_epochs > 0:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining_epochs, eta_min=min_lr)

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

    steps_per_epoch = len(train_loader)
    warmup_steps = args.lr_warmup_epochs * steps_per_epoch

    if warmup_steps > 0:
        for g in optimizer.param_groups:
            g['lr'] = min_lr
    global_step = 0

    metrics_save_path = os.path.join(args.save_dir, 'metrics.jsonl')
    report_save_path = os.path.join(args.save_dir, 'evaluation_report.txt')

    best_val_acc = 0.0
    for epoch in range(1, args.epochs+1):

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{args.epochs} — device={device} — lr={current_lr:.6g}")

        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            global_step=global_step, warmup_steps=warmup_steps, base_lr=base_lr, min_lr=min_lr)
        
        val_loss, val_acc, val_targets, val_preds = validate(model, val_loader, criterion, device)

        print(f" train_loss={train_loss:.4f} train_acc={train_acc:.4f}")
        print(f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        ckpt = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'args': vars(args),
            'class_names': class_names
        }

        if epoch == args.epochs:
            save_checkpoint(ckpt, os.path.join(args.save_dir, f'model_epoch{epoch}.pt'))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(ckpt, os.path.join(args.save_dir, 'best_model.pt'))

        metrics = {
            'epoch': epoch,
            'train_loss': round(train_loss, 5),
            'train_acc': round(train_acc, 5),
            'val_loss': round(val_loss, 5),
            'val_acc': round(val_acc, 5),
            'lr': round(current_lr, 8)
        }
        save_metrics(metrics, metrics_save_path)

        if scheduler is not None and epoch > args.lr_warmup_epochs:
            scheduler.step()

    compute_and_print_report(val_targets, val_preds, class_names=class_names, save_path=report_save_path)

    plot_metrics(metrics_save_path, save_dir=args.save_dir)


if __name__ == '__main__':
    main()
