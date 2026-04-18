import torch
import os
import sys
from PIL import Image
sys.path.append(r'c:\SEM 6\DL\Project\src')
from utils import get_model, get_transforms, CLASSES, DATA_DIR
import torch.nn.functional as F

def diagnostic():
    device = torch.device('cpu')
    num_classes = len(CLASSES)
    model = get_model(num_classes, pretrained=False).to(device)
    model_path = r'c:\SEM 6\DL\Project\models\gesture_model.pth'
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    _, val_transform = get_transforms()
    
    test_dir = os.path.join(DATA_DIR, 'test')
    if not os.path.exists(test_dir):
        print("Error: Test directory not found.")
        return
        
    print(f"Verifying mapping for {num_classes} classes: {CLASSES}")
    
    for sub in os.listdir(test_dir):
        sub_path = os.path.join(test_dir, sub)
        if not os.path.isdir(sub_path): continue
        
        imgs = os.listdir(sub_path)
        if not imgs: continue
        
        img_path = os.path.join(sub_path, imgs[0])
        img = Image.open(img_path).convert('RGB')
        tensor = val_transform(img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(tensor)
            probs = F.softmax(output, dim=1)
            conf, pred_idx = torch.max(probs, 1)
            
        label = CLASSES[pred_idx.item()]
        print(f"Actual: {sub} -> Predicted: {label} (Idx: {pred_idx.item()}, Conf: {conf.item():.2f})")

if __name__ == "__main__":
    diagnostic()
