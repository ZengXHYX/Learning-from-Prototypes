import os
import pandas as pd
from PIL import Image
from torchvision import datasets
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import numpy as np
from timm.data import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

# Define the standard CheXpert competition tasks/labels
CHEXPERT_COMPETITION_TASKS = [
    'No Finding',
    'Enlarged Cardiomediastinum',
    'Cardiomegaly',
    'Lung Opacity',
    'Lung Lesion',
    'Edema',
    'Consolidation',
    'Pneumonia',
    'Atelectasis',
    'Pneumothorax',
    'Pleural Effusion',
    'Pleural Other',
    'Fracture',
    'Support Devices'
]

class ImgDataset(datasets.VisionDataset):
    def __init__(self, image_dir, csv_dir, set_type, transform=None, target_transform=None):
        super().__init__(image_dir, transform=transform, target_transform=target_transform)
        self.set_type = set_type
        self.image_dir = image_dir
        self.csv_file = os.path.join(csv_dir, f'{set_type}_labels.csv') 

        self.data = pd.read_csv(self.csv_file)
        self.img_paths_relative_to_image_dir = self.data.iloc[:, 0].values
        self.labels = self.data.iloc[:, 1:].values.astype(np.float32)
        self.class_names = self.data.columns[1:].tolist()

    def __getitem__(self, index):
        img_path_relative = self.img_paths_relative_to_image_dir[index]
        img_path_absolute = os.path.join(self.image_dir, img_path_relative)

        try:
            img = Image.open(img_path_absolute).convert('RGB')
        except FileNotFoundError:
            print(f"Error: ImgDataset - File not found: {img_path_absolute}")
            raise

        label = self.labels[index]
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        if self.target_transform:
            label = self.target_transform(label)
        label = torch.tensor(label, dtype=torch.float32)
        return img, label

    def get_class_names(self):
        return self.class_names

    def __len__(self):
        return len(self.data)


class CheXpertDataset(datasets.VisionDataset):
    def __init__(self, image_dir_base, csv_loading_dir, set_type, uncertain_to_one, transform=None, target_transform=None):
        super().__init__(root=image_dir_base, transform=transform, target_transform=target_transform)

        self.image_base_dir = image_dir_base 
        self.set_type = set_type

        if self.set_type not in ['train', 'val', 'test']:
            raise ValueError(f"CheXpertDataset set_type must be 'train', 'val', or 'test', got: {self.set_type}")

        csv_file_path = os.path.join(csv_loading_dir, f'{self.set_type}_labels.csv')

        if not os.path.exists(csv_file_path):
            raise FileNotFoundError(f"CheXpert CSV file not found: {csv_file_path}.")

        specific_set_data = pd.read_csv(csv_file_path)
        self.img_paths_from_csv = specific_set_data.iloc[:, 0].values 

        self.class_names = CHEXPERT_COMPETITION_TASKS
        try:
            selected_label_df = specific_set_data[self.class_names]
        except KeyError as e:
            missing_cols = [col for col in self.class_names if col not in specific_set_data.columns]
            print(f"Error: CheXpertDataset - Missing label columns in CSV: {missing_cols}")
            raise e

        raw_labels = selected_label_df.fillna(-1).values

        processed_labels = np.zeros_like(raw_labels, dtype=np.float32)
        for i in range(raw_labels.shape[0]):
            for j in range(raw_labels.shape[1]):
                if raw_labels[i, j] == 1:
                    processed_labels[i, j] = 1.0
                elif raw_labels[i, j] == 0:
                    processed_labels[i, j] = 0.0
                elif raw_labels[i, j] == -1: 
                    processed_labels[i, j] = 1.0 if uncertain_to_one else 0.0
                else: 
                    processed_labels[i, j] = 0.0

        self.labels = processed_labels.astype(np.float32)

    def __getitem__(self, index):
        path_from_csv = self.img_paths_from_csv[index]
        final_img_path = os.path.join(self.image_base_dir, path_from_csv)

        try:
            img = Image.open(final_img_path).convert('RGB')
        except FileNotFoundError:
            print(f"Error: CheXpertDataset - File not found: {final_img_path}")
            raise

        label = self.labels[index]

        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        if self.target_transform:
            label = self.target_transform(label)

        label = torch.tensor(label, dtype=torch.float32)
        return img, label

    def get_class_names(self):
        return self.class_names

    def __len__(self):
        return len(self.img_paths_from_csv)


class MimicDataset(datasets.VisionDataset):
    def __init__(self, csv_dir, set_type, image_root, uncertain_to_one=True, transform=None): 
        super().__init__(root=image_root, transform=transform)
        self.image_root = image_root
        self.set_type = set_type 
        
        csv_filename = f'mimic_{set_type}.csv'
        csv_path = os.path.join(csv_dir, csv_filename)
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"MIMIC CSV file not found: {csv_path}.")
            
        self.data = pd.read_csv(csv_path)
        
        if 'image_path' not in self.data.columns:
            print("Warning: 'image_path' column not found in MIMIC CSV, defaulting to the first column.")
            self.img_paths = self.data.iloc[:, 0].values
        else:
            self.img_paths = self.data['image_path'].values
        
        self.class_names = CHEXPERT_COMPETITION_TASKS
        missing_cols = [col for col in self.class_names if col not in self.data.columns]
        if missing_cols:
            raise ValueError(f"Missing label columns in MIMIC CSV: {missing_cols}")
            
        raw_labels = self.data[self.class_names].fillna(-1).values 
        processed_labels = np.zeros_like(raw_labels, dtype=np.float32)
        
        processed_labels[raw_labels == 1] = 1.0
        processed_labels[raw_labels == 0] = 0.0
        
        if uncertain_to_one:
            processed_labels[raw_labels == -1] = 1.0
        else:
            processed_labels[raw_labels == -1] = 0.0
            
        self.labels = processed_labels

    def __getitem__(self, index):
        path_str = str(self.img_paths[index])
        
        if os.path.isabs(path_str):
            img_path = path_str
        else:
            img_path = os.path.join(self.image_root, path_str)

        try:
            img = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"\n[Error] File not found!")
            print(f"Mode: {self.set_type}")
            print(f"Original path from CSV: {path_str}")
            print(f"Attempted to open: {img_path}\n")
            img = Image.new('RGB', (512, 512))
            
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        label = torch.tensor(self.labels[index], dtype=torch.float32)
        return img, label

    def get_class_names(self):
        return self.class_names

    def __len__(self):
        return len(self.data)


def build_transform(is_training, args):
    resize_im = args.input_size > 32
    if is_training:
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
        )
        if not resize_im:
             transform.transforms.insert(0, transforms.RandomCrop(args.input_size, padding=4))
        return transform
    else:
        t = []
        if resize_im:
            size = int((256 / 224) * args.input_size)
            t.append(transforms.Resize(size, interpolation=InterpolationMode.BILINEAR))
            t.append(transforms.CenterCrop(args.input_size))
        t.append(transforms.ToTensor())
        t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
        return transforms.Compose(t)


def build_dataset(set_name_from_main, args):
    is_train_transform = False

    if set_name_from_main == 'train':
        is_train_transform = True

    transform = build_transform(is_training=is_train_transform, args=args)

    if args.dataset_name == 'chexpert':
        dataset = CheXpertDataset(
            image_dir_base=args.image_dir,
            csv_loading_dir=args.csv_dir,
            set_type=set_name_from_main,
            uncertain_to_one=args.chexpert_uncertain_to_one,
            transform=transform
        )
        nb_classes = len(dataset.get_class_names())

    elif args.dataset_name == 'chestxray14':
        dataset = ImgDataset(
            image_dir=args.image_dir,
            csv_dir=args.csv_dir,
            set_type=set_name_from_main,
            transform=transform
        )
        nb_classes = len(dataset.get_class_names())

    elif args.dataset_name == 'mimic':
        dataset = MimicDataset(
            csv_dir=args.csv_dir,           
            set_type=set_name_from_main,    
            image_root=args.image_dir,
            uncertain_to_one=args.chexpert_uncertain_to_one, 
            transform=transform
        )
        nb_classes = len(dataset.get_class_names())
    
    else:
        raise ValueError(f"Unknown dataset name: {args.dataset_name}. Supported: 'chexpert', 'chestxray14', 'mimic'.")

    return dataset, nb_classes