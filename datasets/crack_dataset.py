"""
Crack Segmentation Datasets
Supports: Crack500, CFD, MCD datasets
"""

from torch.utils.data import Dataset
import numpy as np
import os
import re
from PIL import Image


class CrackDataset(Dataset):
    """
    Unified dataset class for crack segmentation
    
    Supported datasets:
    - crack500: train/test/validation with image/mask folders
    - cfd: train/validation/test with special naming conventions
    - mcd: Similar structure (to be specified by user)
    """
    
    def __init__(self, path_Data, dataset_name, config, split='train'):
        """
        Args:
            path_Data: Root path to dataset
            dataset_name: One of ['crack500', 'cfd', 'mcd']
            config: Configuration object
            split: One of ['train', 'val', 'test']
        """
        super(CrackDataset, self).__init__()
        self.dataset_name = dataset_name
        self.split = split
        self.data = []
        
        # Build file list based on dataset type
        if dataset_name == 'crack500':
            self._load_crack500(path_Data, split)
        elif dataset_name == 'cfd':
            self._load_cfd(path_Data, split)
        elif dataset_name == 'mcd':
            self._load_mcd(path_Data, split)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Set transformer
        if split == 'train':
            self.transformer = config.train_transformer
        else:
            self.transformer = config.test_transformer
    
    def _load_crack500(self, path_Data, split):
        """Load Crack500 dataset
        Structure:
            crack500/
            ├── train/image/, train/mask/
            ├── test/image/, test/mask/
            └── validation/image/, validation/mask/
        """
        # Map split names
        folder_map = {
            'train': 'train',
            'val': 'validation',
            'test': 'test'
        }
        folder = folder_map.get(split, split)
        
        img_dir = os.path.join(path_Data, folder, 'image')
        mask_dir = os.path.join(path_Data, folder, 'mask')
        
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")
        if not os.path.exists(mask_dir):
            raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
        
        images_list = sorted(os.listdir(img_dir))
        
        for img_name in images_list:
            img_path = os.path.join(img_dir, img_name)
            # Mask has same name as image
            mask_name = img_name
            mask_path = os.path.join(mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                self.data.append([img_path, mask_path])
            else:
                print(f"Warning: Mask not found for {img_name}, skipping...")
        
        print(f"Crack500 {split}: Loaded {len(self.data)} samples")
    
    def _load_cfd(self, path_Data, split):
        """Load CFD dataset
        Structure:
            cfd/
            ├── train/image/, train/groundtruth/
            ├── validation/image/, validation/groundtruth/
            └── test/image/, test/groundtruth/
        
        Special naming:
        - Train: img_XXX.jpg -> img_XXX_label.png
        - Val: val_XXX_label.jpg -> val_XXX.png
        - Test: test_XXX.jpg -> test_XXX_label.png
        """
        folder_map = {
            'train': 'train',
            'val': 'validation',
            'test': 'test'
        }
        folder = folder_map.get(split, split)
        
        img_dir = os.path.join(path_Data, folder, 'image')
        mask_dir = os.path.join(path_Data, folder, 'groundtruth')
        
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")
        if not os.path.exists(mask_dir):
            raise FileNotFoundError(f"Groundtruth directory not found: {mask_dir}")
        
        images_list = sorted(os.listdir(img_dir))
        
        for img_name in images_list:
            img_path = os.path.join(img_dir, img_name)
            
            # Generate mask name based on CFD naming conventions
            if split == 'train':
                # img_001.jpg -> img_001_label.png
                mask_name = img_name.replace('.jpg', '_label.PNG')
            elif split == 'val':
                # val_001_label.jpg -> val_001.png
                mask_name = img_name.replace('.jpg', '_label.PNG')
            else:  # test
                # test_001.jpg -> test_001_label.png
                mask_name = img_name.replace('.jpg', '_label.PNG')
            
            mask_path = os.path.join(mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                self.data.append([img_path, mask_path])
            else:
                print(f"Warning: Mask not found for {img_name} (expected: {mask_name}), skipping...")
        
        print(f"CFD {split}: Loaded {len(self.data)} samples")
    
    def _load_mcd(self, path_Data, split):
        """Load MCD dataset
        Placeholder - structure to be confirmed by user
        Assuming similar structure to crack500
        """
        # Try common folder structures
        img_dir = os.path.join(path_Data, 'images')     
        mask_dir = os.path.join(path_Data, 'groundtruth')
        
        if img_dir is None:
            raise FileNotFoundError(f"Could not find image directory for MCD {split}")
        if mask_dir is None:
            raise FileNotFoundError(f"Could not find mask directory for MCD {split}")

        images_list = None          
        # Get image list from MCD slices
        if split == 'train':
            with open(os.path.join(path_Data, 'train_slices.txt'), 'r') as f:
                contents = f.read()
                images_list = contents.split('\n')
                images_list = list(filter(None,images_list))
        elif split == 'val':
            with open(os.path.join(path_Data, 'val_slices.txt'), 'r') as f:
                contents = f.read()
                images_list = contents.split('\n')
                images_list = list(filter(None,images_list))
        else:  # test
            with open(os.path.join(path_Data, 'test_slices.txt'), 'r') as f:
                contents = f.read()
                images_list = contents.split('\n')
                images_list = list(filter(None,images_list))    
        
        for img_name in images_list:
            img_path = os.path.join(img_dir, img_name)
            
            mask_name = os.path.splitext(img_name)[0] + '.png'
            mask_path = os.path.join(mask_dir, mask_name)
            if os.path.exists(mask_path):
                self.data.append([img_path, mask_path])
            else:
                print(f"Warning: Mask not found for {img_name}, skipping...")
        
        print(f"MCD {split}: Loaded {len(self.data)} samples")
    
    def __getitem__(self, index):
        img_path, mask_path = self.data[index]
        
        # Load image
        img = np.array(Image.open(img_path).convert('RGB'))
        
        # Load mask (grayscale, normalize to 0-1)
        mask = np.array(Image.open(mask_path).convert('L'))
        # Binarize mask (assuming crack is white/bright)
        mask = (mask > 127).astype(np.float32)
        mask = np.expand_dims(mask, axis=2)
        
        # Apply transforms
        img, mask = self.transformer((img, mask))
        
        return img, mask
    
    def __len__(self):
        return len(self.data)


class Crack500Dataset(Dataset):
    """Legacy Crack500 dataset class (kept for compatibility)"""
    
    def __init__(self, path_Data, config, train=True):
        super().__init__()
        if train:
            split = 'train'
        else:
            split = 'val'  # or 'test' if needed
        
        # Delegate to unified dataset
        self.dataset = CrackDataset(path_Data, 'crack500', config, split)
        self.transformer = self.dataset.transformer
        self.data = self.dataset.data
    
    def __getitem__(self, index):
        return self.dataset[index]
    
    def __len__(self):
        return len(self.dataset)


class CFDDataset(Dataset):
    """Legacy CFD dataset class (kept for compatibility)"""
    
    def __init__(self, path_Data, config, train=True):
        super().__init__()
        if train:
            split = 'train'
        else:
            split = 'val'
        
        # Delegate to unified dataset
        self.dataset = CrackDataset(path_Data, 'cfd', config, split)
        self.transformer = self.dataset.transformer
        self.data = self.dataset.data
    
    def __getitem__(self, index):
        return self.dataset[index]
    
    def __len__(self):
        return len(self.dataset)