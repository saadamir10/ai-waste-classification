# Resource usage of the combined model

All numbers were measured on this computer: AMD Ryzen 5 5600 6-Core Processor (6 cores, 12 threads) with 15.9 GB of RAM, without a graphics card (GPU), running Windows 11, Python 3.12.10 and TensorFlow 2.21.0.

## The model

- The saved model file is **23.3 MB**.
- It has **2,265,670 parameters** (about 2.3 million) in total.
- In stage 1 of training only the new classification head is trained: **7,686** parameters (0.3% of the model).
- In stage 2 the top 54 layers of MobileNetV2 are unfrozen, so **1,847,302** parameters are trained (81.5% of the model).

## Using the model (classifying photos)

- Loading the model takes **0.7 seconds** and adds about **44 MB** of RAM. While classifying photos the whole program used at most **961 MB** of RAM (including Python and TensorFlow themselves).
- Classifying **one photo** takes **12.0 ms** on average (median 12.1 ms; 95% of the 200 runs finished within 14.2 ms). That is roughly 83 photos per second, one at a time - fast enough to feel instant in the web app.
- Reading and resizing the photo first adds about 1.3 ms, so from photo file to answer takes about 13 ms.
- In **batches of 32** the computer classifies about **91 photos per second** (11.0 ms per photo).
- While predicting, the program used on average 62% of the whole processor (about 7.5 cores' worth of work), with a peak of 96%.

## Training

- Training on 5,460 images took **57.1 minutes** in total.
- An epoch took on average 82 s in stage 1 (frozen base) and 88 s in stage 2 (fine-tuning).
- The training program used at most **2.8 GB** of RAM (on average 2.7 GB).
- It kept the processor busy: on average 83% of all cores, peaking at 99%. No GPU was needed.
- See resources_training.png for RAM and CPU over time.
