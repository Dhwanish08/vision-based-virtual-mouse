import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
import os
import time
import matplotlib.pyplot as plt
import datetime
from utils import get_model, get_transforms, DATA_DIR

# Hyperparameters
BATCH_SIZE = 64
LR = 0.001
HEAD_EPOCHS = 20  # Stage 1: Classifier head only
FINE_TUNE_EPOCHS = 15 # Stage 2: Fine-tune backbone
FINE_TUNE_LR = 1e-5  # Much lower LR for fine-tuning
TOTAL_EPOCHS = HEAD_EPOCHS + FINE_TUNE_EPOCHS
MODEL_SAVE_PATH = r'c:\SEM 6\DL\Project\models\gesture_model.pth'
REPORTS_DIR = r'c:\SEM 6\DL\Project\reports'

def train():
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    
    # Data Loading
    train_transform, val_transform = get_transforms()
    
    train_data = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transform)
    val_data = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=val_transform)
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    num_classes = len(train_data.classes)
    model = get_model(num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=LR)
    
    # History tracking
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    start_epoch = 0
    
    # Check for existing checkpoint
    CHECKPOINT_PATH = r'c:\SEM 6\DL\Project\models\checkpoint.pth'
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading checkpoint from: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        print(f"Resuming from Epoch {start_epoch}")

    print(f"Starting Training: {HEAD_EPOCHS} Head Epochs + {FINE_TUNE_EPOCHS} Fine-tuning Epochs...")
    for epoch in range(start_epoch, TOTAL_EPOCHS):
        start_time = time.time()
        
        # Stage 2 Transition: Unfreeze backbone at HEAD_EPOCHS
        if epoch == HEAD_EPOCHS:
            print("\n>>> STAGE 2: Unfreezing backbone for fine-tuning...")
            # Unfreeze top layers in model.features
            for param in model.features[-3:].parameters():
                param.requires_grad = True
            
            # Re-initialize optimizer with ALL trainable parameters and lower learning rate
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=FINE_TUNE_LR)
            print(f"Optimizer updated with LR: {FINE_TUNE_LR}")
        
        # Training Phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if i % 10 == 0:
                stage = "HEAD" if epoch < HEAD_EPOCHS else "FINE-TUNE"
                print(f"[{stage}] Epoch [{epoch+1}/{TOTAL_EPOCHS}], Step [{i}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc)
        
        # Validation Phase
        model.eval()
        v_loss = 0.0
        v_correct = 0
        v_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                v_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                v_total += labels.size(0)
                v_correct += (predicted == labels).sum().item()
        
        val_loss = v_loss / v_total
        val_acc = v_correct / v_total
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"New best model saved with Accuracy: {val_acc:.4f}")
            
        # Save regular checkpoint for resuming
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
        }, CHECKPOINT_PATH)
            
        duration = time.time() - start_time
        print(f"Epoch {epoch+1} Complete: Train Acc: {epoch_acc:.4f}, Val Acc: {val_acc:.4f}, Time: {duration:.2f}s")
        
    # Plotting
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title('Loss History')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Val')
    plt.title('Accuracy History')
    plt.legend()
    
    plt.savefig(os.path.join(REPORTS_DIR, 'training_plot.png'))
    print(f"Training plots saved to {REPORTS_DIR}")

if __name__ == "__main__":
    train()
