# Image Deduper (CNN Powered)

A high-performance Python tool for finding both exact and near-duplicate images using Deep Learning (ResNet50) and GPU acceleration.

## Features
- **CNN Embeddings**: Uses a pretrained ResNet50 to extract visual features, allowing it to find duplicates that have been slightly resized, compressed, or color-adjusted.
- **GPU Acceleration**: Supports CUDA for lightning-fast embedding extraction on NVIDIA GPUs.
- **Fast MD5 Pass**: Quickly identifies byte-for-byte identical files before running the more intensive CNN analysis.
- **Smart Actions**: Automatically report, move, or delete duplicates while keeping the highest quality (largest) file.
- **Progress Tracking**: Real-time progress bars for scanning, embedding extraction, and similarity matching.

## Installation

Requires Python 3.x. Install the necessary dependencies:

```bash
pip install torch torchvision Pillow numpy scikit-learn tqdm
```

*Note: For GPU support, ensure you have the appropriate version of PyTorch installed for your CUDA version.*

## Usage

Basic scan (report only):
```bash
python cnn.py --dir ./path/to/images
```

Find near-duplicates with a specific similarity threshold and move them to a folder:
```bash
python cnn.py --dir ./images --threshold 0.95 --action move --out ./duplicates
```

Delete duplicates with a dry-run preview:
```bash
python cnn.py --dir ./images --threshold 0.98 --action delete --dry-run
```

### Options
- `--dir`: **(Required)** Directory to scan for images.
- `--threshold`: Cosine similarity threshold (0.0 to 1.0). Default is `0.97`. Higher means more similar.
- `--batch`: Batch size for CNN processing (default: `8`). Increase if you have more VRAM.
- `--action`: What to do with duplicates: `report` (default), `move`, or `delete`.
- `--out`: Destination directory when using `--action move`.
- `--dry-run`: Preview actions without actually moving or deleting any files.
- `--skip-exact`: Skip the initial fast MD5 exact-duplicate pass.

## How it Works
1. **Indexing**: Recursively finds all images in the target directory.
2. **Exact Match**: Computes MD5 hashes to immediately group byte-identical files.
3. **Feature Extraction**: Passes unique images through a ResNet50 model to generate 2048-dimensional "visual fingerprints".
4. **Similarity Clustering**: Uses cosine similarity and Union-Find to group images that look visually similar based on the `--threshold`.
5. **Deduplication**: In each group, the file with the largest size is kept, and others are marked as duplicates.
