# Combined dataset: images per class

Duplicates: perceptual hash (pHash, 64 bits), Hamming distance <= 4, compared across all sources; matches between different classes count as label conflicts only if 16x16 colour thumbnails also agree (mean difference <= 8 of 255). Classes were capped at 1300 images (seed 42), keeping each source's share.

| Class | TrashNet found | RealWaste found | Garbage-12 found | Total found | Duplicates removed | Label conflicts removed | Unreadable | After de-duplication | **Final** |
|---|---|---|---|---|---|---|---|---|---|
| cardboard | 403 | 461 | 891 | 1755 | 410 | 0 | 0 | 1345 | **1300** |
| glass | 501 | 420 | 2016 | 2937 | 531 | 4 | 0 | 2402 | **1300** |
| metal | 410 | 790 | 769 | 1969 | 419 | 2 | 0 | 1548 | **1300** |
| paper | 594 | 500 | 1050 | 2144 | 613 | 0 | 0 | 1531 | **1300** |
| plastic | 482 | 921 | 865 | 2268 | 486 | 4 | 0 | 1778 | **1300** |
| trash | 137 | 495 | 697 | 1329 | 27 | 1 | 0 | 1301 | **1300** |
| **total** | 2527 | 3587 | 6288 | 12402 | 2486 | 11 | 0 | 9905 | **7800** |

## Final images per class and source

| Class | TrashNet | RealWaste | Garbage-12 |
|---|---|---|---|
| cardboard | 388 | 445 | 467 |
| glass | 270 | 227 | 803 |
| metal | 342 | 662 | 296 |
| paper | 488 | 425 | 387 |
| plastic | 351 | 670 | 279 |
| trash | 137 | 494 | 669 |

## Sources and licences

| Source | Licence | Download size | Link |
|---|---|---|---|
| TrashNet (resized), Thung and Yang (2016) | MIT | 42.8 MB | https://github.com/garythung/trashnet |
| RealWaste, Single and Lim (2023) | CC BY 4.0 (DOI 10.24432/C5SS4G) | 688.5 MB | https://archive.ics.uci.edu/dataset/908/realwaste (mirror: https://huggingface.co/datasets/shahzaibvohra/realwaste) |
| Garbage Classification (12 classes), Hugging Face mirror | not stated by the mirror | 251.2 MB | https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes |

Left-out categories (not one of the six classes): RealWaste: Food Organics (411), Textile Trash (318), Vegetation (436); Garbage-12: battery (945), biological (985), clothes (5325), shoes (1977).
