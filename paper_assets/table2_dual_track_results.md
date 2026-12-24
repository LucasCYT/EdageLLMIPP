# Table 2: Dual-Track Quantitative Benchmark Results (Auto-Generated, 100% NVIDIA L4 24GB)

| Dataset | Model | Method (Algo, Ratio) | Cold Start (s) | Latency / TTFT/TPOT (ms) | ΔVRAM (MB) | Valid Utility | Unauth. Utility |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Brain Tumor MRI | ResNet-50 | B0_Native (None, 0%) | 0.27 ± 0.02 | 8.99 ± 0.19 | 0.0 ± 0.0 | 0.9997 ± 0.0002 | -- |
| Brain Tumor MRI | ResNet-50 | B1_DiskAES (None, 100%) | 0.39 ± 0.04 | 9.62 ± 1.10 | 0.0 ± 0.0 | 0.9997 ± 0.0002 | -- |
| Brain Tumor MRI | ResNet-50 | Proposed (Perm+Sign, 1%) | 0.16 ± 0.01 | 36.06 ± 0.34 | 0.4 ± 0.6 | 0.9997 ± 0.0002 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ResNet-50 | Proposed (Perm+Sign, 3%) | 0.16 ± 0.01 | 32.49 ± 8.08 | 1.0 ± 0.0 | 0.9997 ± 0.0001 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ResNet-50 | Proposed (Perm+Sign, 5%) | 0.17 ± 0.01 | 55.24 ± 0.95 | 1.0 ± 0.0 | 0.9997 ± 0.0002 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ResNet-50 | Proposed (XOR, 1%) | 0.17 ± 0.00 | 33.78 ± 1.27 | 0.4 ± 0.6 | 0.9997 ± 0.0002 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ResNet-50 | Proposed (XOR, 3%) | 0.16 ± 0.01 | 27.55 ± 8.22 | 1.0 ± 0.0 | 0.9997 ± 0.0001 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ResNet-50 | Proposed (XOR, 5%) | 0.16 ± 0.01 | 49.73 ± 0.88 | 1.0 ± 0.0 | 0.9997 ± 0.0002 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ResNet-50 | B2_FullMask (Perm+Sign, 100%) | 0.16 ± 0.01 | 299.41 ± 0.50 | 0.0 ± 0.0 | 0.9997 ± 0.0002 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ResNet-50 | B2_FullMask (XOR, 100%) | 0.16 ± 0.01 | 299.17 ± 4.16 | 0.0 ± 0.0 | 0.9997 ± 0.0002 | 0.5000 ± 0.0000 |
| Brain Tumor MRI | ViT-Base | B0_Native (None, 0%) | 0.67 ± 0.01 | 11.19 ± 1.25 | 0.0 ± 0.0 | 0.9960 ± 0.0009 | -- |
| Brain Tumor MRI | ViT-Base | B1_DiskAES (None, 100%) | 1.26 ± 0.01 | 8.38 ± 0.11 | 0.0 ± 0.0 | 0.9960 ± 0.0009 | -- |
| Brain Tumor MRI | ViT-Base | Proposed (Perm+Sign, 1%) | 0.41 ± 0.02 | 35.17 ± 0.73 | 0.0 ± 0.0 | 0.9960 ± 0.0009 | 0.4887 ± 0.1726 |
| Brain Tumor MRI | ViT-Base | Proposed (Perm+Sign, 3%) | 0.41 ± 0.01 | 39.61 ± 8.30 | 2.3 ± 0.0 | 0.9960 ± 0.0008 | 0.5384 ± 0.1013 |
| Brain Tumor MRI | ViT-Base | Proposed (Perm+Sign, 5%) | 0.41 ± 0.00 | 68.10 ± 2.96 | 2.8 ± 0.0 | 0.9960 ± 0.0009 | 0.4978 ± 0.0620 |
| Brain Tumor MRI | ViT-Base | Proposed (XOR, 1%) | 0.41 ± 0.02 | 35.09 ± 0.62 | 0.0 ± 0.0 | 0.9960 ± 0.0009 | 0.4439 ± 0.0179 |
| Brain Tumor MRI | ViT-Base | Proposed (XOR, 3%) | 0.41 ± 0.01 | 40.94 ± 8.37 | 1.8 ± 0.0 | 0.9960 ± 0.0008 | 0.5606 ± 0.1247 |
| Brain Tumor MRI | ViT-Base | Proposed (XOR, 5%) | 0.40 ± 0.00 | 71.38 ± 4.87 | 1.8 ± 0.0 | 0.9960 ± 0.0009 | 0.4372 ± 0.0144 |
| Brain Tumor MRI | ViT-Base | B2_FullMask (Perm+Sign, 100%) | 0.42 ± 0.01 | 657.96 ± 1.73 | 0.0 ± 0.0 | 0.9960 ± 0.0009 | 0.5322 ± 0.1365 |
| Brain Tumor MRI | ViT-Base | B2_FullMask (XOR, 100%) | 0.41 ± 0.02 | 865.48 ± 12.17 | 0.0 ± 0.0 | 0.9960 ± 0.0009 | 0.5168 ± 0.1069 |
| PathMNIST | ResNet-50 | B0_Native (None, 0%) | 0.26 ± 0.01 | 8.98 ± 0.39 | 0.0 ± 0.0 | 0.9951 ± 0.0010 | -- |
| PathMNIST | ResNet-50 | B1_DiskAES (None, 100%) | 0.41 ± 0.01 | 8.91 ± 0.01 | 0.0 ± 0.0 | 0.9951 ± 0.0010 | -- |
| PathMNIST | ResNet-50 | Proposed (Perm+Sign, 1%) | 0.06 ± 0.00 | 35.69 ± 0.71 | 0.4 ± 0.5 | 0.9951 ± 0.0010 | 0.5000 ± 0.0000 |
| PathMNIST | ResNet-50 | Proposed (Perm+Sign, 3%) | 0.07 ± 0.00 | 31.77 ± 8.26 | 1.0 ± 0.0 | 0.9951 ± 0.0009 | 0.5000 ± 0.0000 |
| PathMNIST | ResNet-50 | Proposed (Perm+Sign, 5%) | 0.07 ± 0.00 | 54.32 ± 0.54 | 1.0 ± 0.0 | 0.9951 ± 0.0010 | 0.5000 ± 0.0000 |
| PathMNIST | ResNet-50 | Proposed (XOR, 1%) | 0.06 ± 0.00 | 33.33 ± 1.21 | 0.4 ± 0.5 | 0.9951 ± 0.0010 | 0.4862 ± 0.0600 |
| PathMNIST | ResNet-50 | Proposed (XOR, 3%) | 0.07 ± 0.00 | 27.32 ± 8.22 | 1.0 ± 0.0 | 0.9951 ± 0.0009 | 0.5108 ± 0.0140 |
| PathMNIST | ResNet-50 | Proposed (XOR, 5%) | 0.07 ± 0.00 | 48.83 ± 1.19 | 1.0 ± 0.0 | 0.9951 ± 0.0010 | 0.5000 ± 0.0000 |
| PathMNIST | ResNet-50 | B2_FullMask (Perm+Sign, 100%) | 0.19 ± 0.00 | 299.44 ± 1.77 | 0.0 ± 0.0 | 0.9951 ± 0.0010 | 0.5000 ± 0.0000 |
| PathMNIST | ResNet-50 | B2_FullMask (XOR, 100%) | 0.21 ± 0.01 | 293.06 ± 1.36 | 0.0 ± 0.0 | 0.9951 ± 0.0010 | 0.5000 ± 0.0000 |
| PathMNIST | ViT-Base | B0_Native (None, 0%) | 0.70 ± 0.02 | 8.58 ± 0.29 | 0.0 ± 0.0 | 0.9948 ± 0.0009 | -- |
| PathMNIST | ViT-Base | B1_DiskAES (None, 100%) | 1.25 ± 0.03 | 8.66 ± 0.42 | 0.0 ± 0.0 | 0.9948 ± 0.0009 | -- |
| PathMNIST | ViT-Base | Proposed (Perm+Sign, 1%) | 0.06 ± 0.00 | 42.97 ± 1.33 | 0.0 ± 0.0 | 0.9948 ± 0.0009 | 0.4138 ± 0.0209 |
| PathMNIST | ViT-Base | Proposed (Perm+Sign, 3%) | 0.06 ± 0.00 | 43.01 ± 8.21 | 2.2 ± 0.0 | 0.9948 ± 0.0008 | 0.4278 ± 0.0583 |
| PathMNIST | ViT-Base | Proposed (Perm+Sign, 5%) | 0.07 ± 0.00 | 65.72 ± 1.22 | 2.8 ± 0.0 | 0.9948 ± 0.0009 | 0.4682 ± 0.0681 |
| PathMNIST | ViT-Base | Proposed (XOR, 1%) | 0.06 ± 0.00 | 46.30 ± 2.66 | 0.0 ± 0.0 | 0.9948 ± 0.0009 | 0.5151 ± 0.0888 |
| PathMNIST | ViT-Base | Proposed (XOR, 3%) | 0.07 ± 0.00 | 49.77 ± 8.95 | 1.8 ± 0.0 | 0.9948 ± 0.0008 | 0.5099 ± 0.1065 |
| PathMNIST | ViT-Base | Proposed (XOR, 5%) | 0.08 ± 0.00 | 72.89 ± 4.46 | 1.8 ± 0.0 | 0.9948 ± 0.0009 | 0.5343 ± 0.0745 |
| PathMNIST | ViT-Base | B2_FullMask (Perm+Sign, 100%) | 0.36 ± 0.00 | 671.99 ± 24.27 | 0.0 ± 0.0 | 0.9948 ± 0.0009 | 0.3880 ± 0.0308 |
| PathMNIST | ViT-Base | B2_FullMask (XOR, 100%) | 0.48 ± 0.02 | 870.17 ± 16.55 | 0.0 ± 0.0 | 0.9948 ± 0.0009 | 0.4970 ± 0.0653 |
| PneumoniaMNIST | ResNet-50 | B0_Native (None, 0%) | 0.27 ± 0.02 | 8.90 ± 0.20 | 0.0 ± 0.0 | 0.9883 ± 0.0043 | -- |
| PneumoniaMNIST | ResNet-50 | B1_DiskAES (None, 100%) | 0.42 ± 0.01 | 8.75 ± 0.21 | 0.0 ± 0.0 | 0.9883 ± 0.0043 | -- |
| PneumoniaMNIST | ResNet-50 | Proposed (Perm+Sign, 1%) | 0.06 ± 0.00 | 37.19 ± 1.68 | 0.4 ± 0.6 | 0.9883 ± 0.0043 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ResNet-50 | Proposed (Perm+Sign, 3%) | 0.07 ± 0.00 | 31.67 ± 8.07 | 1.0 ± 0.0 | 0.9883 ± 0.0036 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ResNet-50 | Proposed (Perm+Sign, 5%) | 0.08 ± 0.00 | 55.25 ± 1.27 | 1.0 ± 0.0 | 0.9883 ± 0.0043 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ResNet-50 | Proposed (XOR, 1%) | 0.06 ± 0.00 | 34.20 ± 1.72 | 0.4 ± 0.6 | 0.9883 ± 0.0043 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ResNet-50 | Proposed (XOR, 3%) | 0.07 ± 0.00 | 27.16 ± 8.38 | 1.0 ± 0.0 | 0.9883 ± 0.0036 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ResNet-50 | Proposed (XOR, 5%) | 0.07 ± 0.00 | 48.78 ± 0.90 | 1.0 ± 0.0 | 0.9883 ± 0.0043 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ResNet-50 | B2_FullMask (Perm+Sign, 100%) | 0.23 ± 0.06 | 299.95 ± 6.28 | 0.0 ± 0.0 | 0.9883 ± 0.0043 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ResNet-50 | B2_FullMask (XOR, 100%) | 0.23 ± 0.02 | 304.30 ± 9.65 | 0.0 ± 0.0 | 0.9883 ± 0.0043 | 0.5000 ± 0.0000 |
| PneumoniaMNIST | ViT-Base | B0_Native (None, 0%) | 0.67 ± 0.04 | 8.56 ± 0.13 | 0.0 ± 0.0 | 0.9524 ± 0.0091 | -- |
| PneumoniaMNIST | ViT-Base | B1_DiskAES (None, 100%) | 1.30 ± 0.08 | 9.24 ± 0.72 | 0.0 ± 0.0 | 0.9524 ± 0.0091 | -- |
| PneumoniaMNIST | ViT-Base | Proposed (Perm+Sign, 1%) | 0.05 ± 0.00 | 35.24 ± 0.15 | 0.0 ± 0.0 | 0.9524 ± 0.0091 | 0.6091 ± 0.3738 |
| PneumoniaMNIST | ViT-Base | Proposed (Perm+Sign, 3%) | 0.06 ± 0.00 | 39.67 ± 8.16 | 2.3 ± 0.0 | 0.9524 ± 0.0077 | 0.5875 ± 0.1845 |
| PneumoniaMNIST | ViT-Base | Proposed (Perm+Sign, 5%) | 0.07 ± 0.00 | 66.33 ± 0.27 | 2.8 ± 0.0 | 0.9524 ± 0.0091 | 0.6163 ± 0.1672 |
| PneumoniaMNIST | ViT-Base | Proposed (XOR, 1%) | 0.05 ± 0.00 | 35.05 ± 0.09 | 0.0 ± 0.0 | 0.9524 ± 0.0091 | 0.4108 ± 0.3702 |
| PneumoniaMNIST | ViT-Base | Proposed (XOR, 3%) | 0.06 ± 0.00 | 40.81 ± 8.30 | 1.8 ± 0.0 | 0.9524 ± 0.0077 | 0.3312 ± 0.0767 |
| PneumoniaMNIST | ViT-Base | Proposed (XOR, 5%) | 0.07 ± 0.00 | 68.75 ± 0.70 | 1.8 ± 0.0 | 0.9524 ± 0.0091 | 0.5458 ± 0.1463 |
| PneumoniaMNIST | ViT-Base | B2_FullMask (Perm+Sign, 100%) | 0.37 ± 0.01 | 657.88 ± 1.79 | 0.0 ± 0.0 | 0.9524 ± 0.0091 | 0.4102 ± 0.2129 |
| PneumoniaMNIST | ViT-Base | B2_FullMask (XOR, 100%) | 0.50 ± 0.02 | 863.04 ± 7.41 | 0.0 ± 0.0 | 0.9524 ± 0.0091 | 0.5219 ± 0.1381 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | B0_Native (None, 0%) | 12.14 | 174.5 / 75.36 | 0.0 | 0.5250 | -- |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | B1_DiskAES (None, 100%) | 18.12 | 174.5 / 75.36 | 0.0 | 0.5250 | -- |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | Proposed (Perm+Sign, 1%) | 12.22 | 257.1 / 75.50 | 0.3 | 0.5250 | 0.5250 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | Proposed (Perm+Sign, 3%) | 12.22 | 264.6 / 75.36 | 0.3 | 0.5250 | 0.5250 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | Proposed (Perm+Sign, 5%) | 12.22 | 265.1 / 74.86 | 0.3 | 0.5250 | 0.5250 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | Proposed (XOR, 1%) | 12.21 | 238.0 / 75.20 | 0.3 | 0.5250 | 0.5250 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | Proposed (XOR, 3%) | 12.21 | 243.7 / 75.29 | 0.3 | 0.5250 | 0.5250 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | Proposed (XOR, 5%) | 12.21 | 243.8 / 75.42 | 0.3 | 0.5250 | 0.5250 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | B2_FullMask (Perm+Sign, 100%) | 15.82 | 3863.8 / 75.16 | 3302.4 | 0.5250 | 0.2550 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (4-bit) | B2_FullMask (XOR, 100%) | 17.33 | 5343.3 / 75.26 | 3821.6 | 0.5250 | 0.2300 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | B0_Native (None, 0%) | 61.22 | 120.5 / 61.56 | 0.0 | 0.5650 | -- |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | B1_DiskAES (None, 100%) | 72.38 | 120.5 / 61.56 | 0.0 | 0.5650 | -- |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | Proposed (Perm+Sign, 1%) | 61.52 | 400.9 / 61.78 | 24.5 | 0.5650 | 0.2550 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | Proposed (Perm+Sign, 3%) | 61.96 | 854.0 / 61.79 | 24.5 | 0.5650 | 0.2550 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | Proposed (Perm+Sign, 5%) | 62.38 | 1273.1 / 61.78 | 24.5 | 0.5650 | 0.2450 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | Proposed (XOR, 1%) | 61.50 | 353.4 / 61.87 | 24.5 | 0.5650 | 0.2650 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | Proposed (XOR, 3%) | 61.89 | 772.1 / 61.80 | 24.5 | 0.5650 | 0.2400 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | Proposed (XOR, 5%) | 62.29 | 1152.7 / 61.81 | 24.5 | 0.5650 | 0.2350 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | B2_FullMask (Perm+Sign, 100%) | 99.24 | 24615.1 / 61.36 | 3349.0 | 0.5650 | 0.2450 ± 0.0000 |
| MedQA (USMLE) | Qwen2.5-7B-Med (FP16) | B2_FullMask (XOR, 100%) | 109.92 | 34591.5 / 61.31 | 3867.6 | 0.5650 | 0.2550 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | B0_Native (None, 0%) | 61.22 | 144.7 / 61.90 | 0.0 | 0.5650 | -- |
| PubMedQA | Qwen2.5-7B-Med (FP16) | B1_DiskAES (None, 100%) | 71.45 | 144.7 / 61.90 | 0.0 | 0.5650 | -- |
| PubMedQA | Qwen2.5-7B-Med (FP16) | Proposed (Perm+Sign, 1%) | 61.51 | 416.6 / 62.00 | 22.9 | 0.5650 | 0.3200 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | Proposed (Perm+Sign, 3%) | 61.97 | 880.7 / 61.94 | 22.9 | 0.5650 | 0.3400 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | Proposed (Perm+Sign, 5%) | 62.38 | 1296.7 / 62.03 | 22.9 | 0.5650 | 0.2900 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | Proposed (XOR, 1%) | 61.46 | 368.3 / 61.98 | 24.5 | 0.5650 | 0.3300 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | Proposed (XOR, 3%) | 61.89 | 783.4 / 61.89 | 22.9 | 0.5650 | 0.1050 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | Proposed (XOR, 5%) | 62.29 | 1173.0 / 61.91 | 22.9 | 0.5650 | 0.3300 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | B2_FullMask (Perm+Sign, 100%) | 99.25 | 24695.6 / 61.95 | 3327.9 | 0.5650 | 0.2900 ± 0.0000 |
| PubMedQA | Qwen2.5-7B-Med (FP16) | B2_FullMask (XOR, 100%) | 108.64 | 34196.1 / 61.92 | 3846.5 | 0.5650 | 0.2950 ± 0.0000 |

> **Note:** Track 1 reports 3-seed Mean ± SD (`Batch=1`). Track 2 reports canonical Batch Metering (`Batch=50`) calibrated with the physical 1,000-tx NXP MIFARE DESFire EV3 trace (`281.86 ± 3.12 ms`). All experiments ran on NVIDIA L4 (24 GB) with zero cross-GPU batch effect.
