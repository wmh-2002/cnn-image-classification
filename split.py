import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split


def split_dataset(dataset_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Split a dataset into train, validation, and test sets.
    
    Args:
        dataset_dir (str): Path to the original dataset directory
        output_dir (str): Path to the output directory
        train_ratio (float): Ratio for training set (default 0.7)
        val_ratio (float): Ratio for validation set (default 0.15)
        test_ratio (float): Ratio for test set (default 0.15)
    """
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Create output directories
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    test_dir = os.path.join(output_dir, 'test')
    
    for dir_path in [train_dir, val_dir, test_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Get all class directories
    class_dirs = [d for d in os.listdir(dataset_dir) 
                  if os.path.isdir(os.path.join(dataset_dir, d))]
    
    print(f"Found {len(class_dirs)} classes: {class_dirs}")
    
    for class_name in class_dirs:
        class_path = os.path.join(dataset_dir, class_name)
        
        # Get all image files in the class directory
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(list(Path(class_path).glob(ext)))
        
        image_files = [f.name for f in image_files]  # Get just the filenames
        
        print(f"Class '{class_name}' has {len(image_files)} images")
        
        # Create class directories in train, val, and test
        for split_dir in [train_dir, val_dir, test_dir]:
            os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)
        
        # Split the data
        # First, split into train and temporary set (val + test)
        train_files, temp_files = train_test_split(
            image_files,
            test_size=(val_ratio + test_ratio),
            random_state=42
        )
        
        # Then split temporary set into validation and test
        val_proportion = val_ratio / (val_ratio + test_ratio)
        val_files, test_files = train_test_split(
            temp_files,
            test_size=(1 - val_proportion),
            random_state=42
        )
        
        print(f"  Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
        
        # Copy files to respective directories
        copy_files_to_split(image_files, train_files, class_path, os.path.join(train_dir, class_name))
        copy_files_to_split(image_files, val_files, class_path, os.path.join(val_dir, class_name))
        copy_files_to_split(image_files, test_files, class_path, os.path.join(test_dir, class_name))


def copy_files_to_split(all_files, selected_files, source_dir, dest_dir):
    """
    Copy selected files from source directory to destination directory.
    
    Args:
        all_files (list): List of all filenames in the source directory
        selected_files (list): List of filenames to copy
        source_dir (str): Path to source directory
        dest_dir (str): Path to destination directory
    """
    for filename in selected_files:
        src_path = os.path.join(source_dir, filename)
        dst_path = os.path.join(dest_dir, filename)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)


def print_dataset_stats(output_dir):
    """
    Print statistics about the split dataset.
    
    Args:
        output_dir (str): Path to the output directory
    """
    splits = ['train', 'val', 'test']
    
    print("\nDataset split statistics:")
    print("-" * 50)
    
    total_images = 0
    
    for split in splits:
        split_dir = os.path.join(output_dir, split)
        
        # Count images in each class
        class_counts = {}
        for class_name in os.listdir(split_dir):
            class_path = os.path.join(split_dir, class_name)
            if os.path.isdir(class_path):
                count = len([f for f in os.listdir(class_path) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp'))])
                class_counts[class_name] = count
                total_images += count
        
        print(f"{split.upper()} SET:")
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count} images")
        print(f"  Total {split}: {sum(class_counts.values())} images\n")


if __name__ == "__main__":
    # Define paths
    DATASET_DIR = "garbage_classification"  # Path to your original dataset
    OUTPUT_DIR = "dataset_split"            # Where to store the splits
    TRAIN_RATIO = 0.7                       # 70% for training
    VAL_RATIO = 0.15                        # 15% for validation
    TEST_RATIO = 0.15                       # 15% for testing
    
    print("Starting dataset split...")
    print(f"Input directory: {DATASET_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Split ratio - Train: {TRAIN_RATIO}, Val: {VAL_RATIO}, Test: {TEST_RATIO}")
    print()
    
    # Perform the split
    split_dataset(DATASET_DIR, OUTPUT_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)
    
    # Print final stats
    print_dataset_stats(OUTPUT_DIR)
    
    print(f"\nDataset split completed! Check the '{OUTPUT_DIR}' directory.")