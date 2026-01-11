from GFNet import GFNet
from vit_pytorch import ViT, SimpleViT
import torch
import torch.nn as nn
from torchvision.models import vgg19, resnet50
from utils import evaluate, train_fl, plot_history
from load_dataset import test_loader
import pandas as pd
import os

def choose_model(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size = 224
    num_classes = 2
    patch_size = 16
    embed_dim = 768
    depth = 12
    heads = 16
    global_model = None
    if name == 'GFNet':
        global_model = GFNet(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            mlp_ratio=4.
        )
    elif name == 'ViT':
        global_model = ViT(
            image_size = img_size,
            patch_size = patch_size,
            num_classes = 2,
            dim = embed_dim,
            depth = depth,
            heads = heads,
            mlp_dim = embed_dim * 2,
            dropout = 0.1,
            emb_dropout = 0.1
        )
    elif name == 'SimpleViT':
        global_model = SimpleViT(
            image_size = img_size,
            patch_size = patch_size,
            num_classes = 2,
            dim = embed_dim,
            depth = depth,
            heads = heads,
            mlp_dim = embed_dim * 2
        )
    elif 'VGG19' in name:
        pretrained = True if '_pretrained' in name else False
        global_model = vgg19(pretrained=pretrained)
        global_model.classifier[6] = nn.Linear(4096, num_classes)
        global_model.classifier[2] = nn.Dropout(p=0.1)
        global_model.classifier[5] = nn.Dropout(p=0.1)
    elif 'ResNet' in name:
        pretrained = True if '_pretrained' in name else False
        global_model = resnet50(pretrained=pretrained)
        global_model.fc = nn.Linear(global_model.fc.in_features, num_classes)
        global_model.fc = nn.Sequential(
            nn.Dropout(p=0.1),
            nn.Linear(global_model.fc.in_features, num_classes)
        )
    global_model = global_model.to(device)
    return global_model

def main():
    loops = 10
    models = ['GFNet', 'ViT','SimpleViT', 'VGG19', 'VGG19_pretrained', 'ResNet', 'ResNet_pretrained']
    # models = ['ViT','SimpleViT', 'VGG19', 'VGG19_pretrained', 'ResNet', 'ResNet_pretrained']
    csv_file = 'results.csv'

    # Create CSV file with header if it doesn't exist
    if not os.path.exists(csv_file):
        df = pd.DataFrame(columns=['model_name', 'loop', 'best_acc', 'test_acc', 'precision', 'recall', 'f1', 'history'])
        df.to_csv(csv_file, index=False)

    for model_name in models:
        for l in range(loops):
            global_model = choose_model(model_name)
            _, best_acc, history = train_fl(global_model)
            test_acc, precision, recall, f1 = evaluate(global_model, test_loader)

            new_row = {
                'model_name': model_name,
                'loop': l + 1,
                'best_acc': best_acc,
                'test_acc': test_acc,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'history': history
            }

            df = pd.DataFrame([new_row])
            df.to_csv(csv_file, mode='a', header=False, index=False)

            print(f"Saved result: {model_name} - loop {l + 1}")

if __name__ == '__main__':
    main()