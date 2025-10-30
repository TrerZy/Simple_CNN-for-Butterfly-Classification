from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import random
import torch.nn.functional as F
import PIL.Image as Image


class LetterboxResize:
    def __init__(self, size=224):
        self.size = size

    def __call__(self, img):
        w, h = img.size
        scale = self.size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), resample=Image.BILINEAR)
        
        new_img = Image.new("RGB", (self.size, self.size), (128, 128, 128))
        new_img.paste(img, ((self.size - new_w) // 2, (self.size - new_h) // 2))
        return new_img


def build_dataloader(args):

    split_ratio = 0.8
    
    mean = [0.485, 0.456, 0.406]

    train_tf = transforms.Compose([
        LetterboxResize(args.img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, [0.229, 0.224, 0.225])
    ])

    val_tf = transforms.Compose([
        LetterboxResize(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, [0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(args.data_dir)
    num_classes = len(full_dataset.classes)
    class_names = full_dataset.classes

    targets = [label for _, label in full_dataset]
    train_idx = []
    val_idx = []
    for cls in range(num_classes):

        cls_indices = [i for i, label in enumerate(targets) if label == cls]
        random.shuffle(cls_indices)
        split = int(split_ratio * len(cls_indices))
        train_idx.extend(cls_indices[:split])
        val_idx.extend(cls_indices[split:])

    train_ds = Subset(datasets.ImageFolder(args.data_dir, transform=train_tf), train_idx)
    val_ds = Subset(datasets.ImageFolder(args.data_dir, transform=val_tf), val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    return train_loader, val_loader, num_classes, class_names