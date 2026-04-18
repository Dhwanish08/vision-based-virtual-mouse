import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import os
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from utils import get_model, get_transforms, DATA_DIR, CLASSES

# Configuration
BATCH_SIZE = 64
MODEL_PATH = r'c:\SEM 6\DL\Project\models\gesture_model.pth'
REPORTS_DIR = r'c:\SEM 6\DL\Project\reports'

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device}")
    
    _, val_transform = get_transforms()
    test_data = datasets.ImageFolder(os.path.join(DATA_DIR, 'test'), transform=val_transform)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    
    num_classes = len(test_data.classes)
    model = get_model(num_classes, pretrained=False).to(device)
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return
        
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    all_preds = []
    all_labels = []
    
    print("Starting Evaluation...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=test_data.classes, yticklabels=test_data.classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(REPORTS_DIR, 'confusion_matrix.png'))
    
    # Classification Report
    report = classification_report(all_labels, all_preds, target_names=test_data.classes, output_dict=True)
    df_report = pd.DataFrame(report).transpose()
    df_report.to_csv(os.path.join(REPORTS_DIR, 'classification_report.csv'))
    
    print(f"Evaluation complete. Reports saved to {REPORTS_DIR}")
    print("\nClassification Report Summary:")
    print(classification_report(all_labels, all_preds, target_names=test_data.classes))

if __name__ == "__main__":
    evaluate()