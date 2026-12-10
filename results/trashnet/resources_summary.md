# Resource usage of the trashnet model

All numbers were measured on this computer: AMD Ryzen 5 5600 6-Core Processor (6 cores, 12 threads) with 15.9 GB of RAM, without a graphics card (GPU), running Windows 11, Python 3.12.10 and TensorFlow 2.21.0.

## The model

- The saved model file is **23.3 MB**.
- It has **2,265,670 parameters** (about 2.3 million) in total.
- In stage 1 of training only the new classification head is trained: **7,686** parameters (0.3% of the model).
- In stage 2 the top 54 layers of MobileNetV2 are unfrozen, so **1,847,302** parameters are trained (81.5% of the model).

## Using the model (classifying photos)

- Loading the model takes **0.7 seconds** and adds about **50 MB** of RAM. While classifying photos the whole program used at most **964 MB** of RAM (including Python and TensorFlow themselves).
- Classifying **one photo** takes **11.4 ms** on average (median 11.4 ms; 95% of the 200 runs finished within 12.9 ms). That is roughly 88 photos per second, one at a time - fast enough to feel instant in the web app.
- Reading and resizing the photo first adds about 1.8 ms, so from photo file to answer takes about 13 ms.
- In **batches of 32** the computer classifies about **85 photos per second** (11.8 ms per photo).
- While predicting, the program used on average 50% of the whole processor (about 6.0 cores' worth of work), with a peak of 80%.

## Training

- This model was trained before resource monitoring was added. Its training history records **24 minutes** of training (20 + 28 epochs) on CPU (local). RAM and CPU were not recorded for that run.
