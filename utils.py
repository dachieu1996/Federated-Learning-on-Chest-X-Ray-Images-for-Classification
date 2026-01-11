import torch  
import torch.nn as nn
import torch.optim as optim
import copy
from torch.utils.data import DataLoader, Subset, random_split
from load_dataset import train_dataset, val_loader
import numpy as np
from tqdm import trange
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

def train(model, dataloader, client_id, epochs=1, lr=0.001):
    model = copy.deepcopy(model)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        for images, labels in dataloader:
            images, labels = images.cuda(), labels.cuda()
            #As usual, 
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
        print(f"Client {client_id} Epoch {epoch+1}/{epochs} Loss: {loss.item():.4f}")
    return model.state_dict()

def train_fedprox(model, dataloader, client_id, mu, epochs=1, lr=0.001, device="cuda"):
    local_model = copy.deepcopy(model).to(device)
    global_model = copy.deepcopy(model).to(device)

    local_model.train()
    optimizer = torch.optim.Adam(local_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    global_params = {name: param.clone().detach() 
                     for name, param in global_model.named_parameters()}

    for epoch in range(epochs):
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            output = local_model(images)
            loss = criterion(output, labels)

            prox_term = 0.0
            for name, param in local_model.named_parameters():
                prox_term += torch.norm(param - global_params[name]) ** 2
            loss = loss + (mu / 2) * prox_term

            loss.backward()
            optimizer.step()

        print(f"Client {client_id} | Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

    return local_model.state_dict()


# def evaluate(model, dataloader):
#     model.eval()
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for x, y in dataloader:
#             x, y = x.cuda(), y.cuda()
#             out = model(x)
#             pred = out.argmax(dim=1)
#             correct += (pred == y).sum().item()
#             total += y.size(0)
#     return correct / total

def evaluate(model, dataloader):
    model.eval()
    correct = 0
    total = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.cuda()
            labels = labels.cuda()

            out = model(imgs)
            pred = out.argmax(dim=1)

            correct += (pred == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())

    acc = correct / total

    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')

    return acc, precision, recall, f1

def partition_dataset(dataset, num_clients):
    data_len = len(dataset)
    indices = np.random.permutation(data_len)
    shard_size = data_len // num_clients
    subsets = []

    for i in range(num_clients):
        start = i * shard_size
        end = start + shard_size
        subset_indices = indices[start:end]
        subsets.append(Subset(dataset, subset_indices))

    return subsets

def fedavg(models, weights):
    global_model = copy.deepcopy(models[0])
    for key in global_model:
        global_model[key] = sum(w * m[key] for m, w in zip(models, weights))
    return global_model

def train_fl(global_model, train_dataset = train_dataset, val_loader = val_loader, type = 'fedavg', mu = 0.01, num_clients = 5, rounds = 10, epochs = 1, lr = 0.001):
    clients_data = partition_dataset(train_dataset, num_clients)
    clients_loaders = [DataLoader(d, batch_size=32, shuffle=True) for d in clients_data]
    history = []
    best_acc = 0
    for r in trange(rounds):
        client_weights = []
        client_sizes = [len(d) for d in clients_data]

        # Train on each client
        for client_id, loader in enumerate(clients_loaders):
            if type == 'fedavg':
                weights = train(global_model, loader, client_id, epochs, lr)
            elif type == 'fedprox':
                weights = train_fedprox(global_model, loader, client_id, mu, epochs, lr)
            else:
                raise ValueError("Unknown federated learning type")
            client_weights.append(weights)

        total_size = sum(client_sizes)
        normalized_weights = [s / total_size for s in client_sizes]

        # Aggregate
        global_weights = fedavg(client_weights, normalized_weights)
        global_model.load_state_dict(global_weights)

        # Evaluate
        val_acc, precision, recall, f1 = evaluate(global_model, val_loader)
        history.append(val_acc)
        print(f"Round {r+1}: Accuracy = {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(global_model.state_dict(), f"checkpoints/best_{type}_{global_model._get_name()}.pth")
            print("Saved best model")
    return global_model, best_acc, history
    
def plot_history(history):
    plt.plot(history)
    plt.title("Federated Learning Accuracy over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Test Accuracy")
    plt.grid(True)
    plt.show()