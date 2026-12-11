# Small project on ResNet18 model and Chinese character classification

## 1. Goal
  - Train a ResNet18 model to classify the target characters below
  - Target accuracy: 95%

```
| idx | UTF    | char |
| --- | ------ | ---- |
| 0   | U+6A5F | 機    |
| 1   | U+5668 | 器    |
| 2   | U+5B78 | 學    |
| 3   | U+7FD2 | 習    |
| 4   | U+900F | 透    |
| 5   | U+904E | 過    |
| 6   | U+6578 | 數    |
| 7   | U+64DA | 據    |
| 8   | U+5C0B | 尋    |
| 9   | U+627E | 找    |
| 10  | U+898F | 規    |
| 11  | U+5F8B | 律    |
```
## 2. Acknowledgments
- This work have used some images from the "Traditional Chinese Handwriting Dataset" (TCHD),
which was developed by the __AI . FREE Team__ from the [STUST EECS_Chinese MNIST(總集)]. Check it out by clicking the link [here!](https://github.com/AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset) Great work indeed!
- Some codes are adapted from assignment examples

## 3. Structure of work (please refer to the Jupyter Notebook)
### 1. Data source
  - Main set
    - A total of 632 character images were extracted from the TCHD (training, validation and test set) (see acknowledgements section above)
    - Electronic writing
  - Two extra sets of 48 handwritten characters were used for test and demonstration
    - Pen and papaer
  - ### Split
    - To counter the slight imbalance in the dataset from STUST, a random split is employed on the , with an even distribution across targets.
``` 
__TCHD__
Total available images: 632 images

Random split as below:
Training set:           480 images  (40 images for each target character)
Validation set:         60  images  (5)
Test set:               60  images  (5)
Not used:               32  images

__Extra__ pen and peper sets
Test set 1:             48  images  (4)
Test set 2:             48  images  (4)
```

### 2. Dataset creation
  - Dataset class declared with transform
  - Transforms employed:
```
Main set transforms:
    1. Resize to 224x224
      (train only)
        2. Additional RandomRotation (within 15 degrees)
    3. Datatype to float32 + scale
    4. Normalisation using training mean and std

Extra sets:
    1. Resize to 224x224
      (With otsu and morphT)
        2. To grey scale (1 channel)
        3. Otsu 
        4. MorphT
        5. To RGB (3 channels)
    5. Datatype to float32 + scale
    6. Normalisation using training mean and std
```

### 3. Model declaration
  - ResNet18
    - 224x224 input
    - 12 output heads
  - ### Loss function and Hyper Parameters:
```
loss_fn = nn.CrossEntropyLoss()

epochs = 20
batch_size = 32

optimizer = torch.optim.Adam(
  model.parameters(),
  lr=1e-4,
  weight_decay=1e-2,
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=epochs,
)
```

### 4 Training
  - Patience set to 5
    - model would stop training if performance has not improved for 6 consective epochs
  - ### Final batch validation and test results:

### 5. Evaluation and Visualisation
  - Metrices used:
    1. Accuracy
    2. Loss
    3. F1 score
  - Final batch validation and test results:
```
Validation Error: 
 Accuracy: 100.0%, Avg loss: 0.005695 
F1 per class:
['1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00']

Test Error: 
 Accuracy: 100.0%, Avg loss: 0.005158 
F1 per class:
['1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00', '1.00']
```
![Training results](./src/output.png)

### 6. Saving the model
  - model and weights to onnx and onnx.data
  - weights to pt

### 7. Extra test sets
  - see ```./extra_chars_1``` and ```./extra_chars_2```
  - This model trained on electronic writing will not directly transferred to real world writing
  - Same task, different domains (P(Xs) != P(Xt))
  
### 7.1 Direct feed
  - Bad results, ~ random guess

```
Test Error: 
 Accuracy: 8.3%, Avg loss: 6.901490 
F1 per class:
['0.00', '0.00', '0.00', '0.00', '0.15', '0.00', '0.00', '0.00', '0.00', '0.00', '0.00', '0.00']

Test Error: 
 Accuracy: 8.3%, Avg loss: 7.117808 
F1 per class:
['0.00', '0.00', '0.00', '0.00', '0.15', '0.00', '0.00', '0.00', '0.00', '0.00', '0.00', '0.00']
```

### 7.2.1 and 7.2.2, proccessed with otsu and morphT (open & close)
  - Great leap from pure guessing
  - Require more differentiating tests, e.g., morphT only
  - Difference between open and close requires statistical analysis, but dont think they would demonstrate any statistical significance

  - otsu + open (mean of twenty times), extra set 1 and 2 

```
Mean loss: 1.5936548978090286,
Mean acc: 0.5625,
Mean f1: 
[[0.8  0.   0.67 0.   0.73 0.   0.8  0.4  1.   0.44 0.   0.73]]


Mean loss: 4.208270770311356,
Mean acc: 0.25,
Mean f1: 
[[0.   0.   0.4  0.   0.44 0.   0.   0.   0.73 0.22 0.   0.29]]
```
  - otsu + close (mean of twenty times), extra set 1 and 2 

```
Mean loss: 1.5705385088920594,
Mean acc: 0.5833333333333335,
Mean f1: 
[[0.8  0.   0.67 0.   0.67 0.   0.8  0.86 1.   0.38 0.   0.73]]


Mean loss: 4.112103879451752,
Mean acc: 0.25,
Mean f1: 
[[0.   0.   0.4  0.   0.44 0.   0.   0.   0.8  0.21 0.   0.33]]
```


## The end
  - It was quite a fun project lol.


## Appendix
### A. Change Log
```
2026-12-11
  - Change: README.md
  - Change: In-line explanation comments


2026-12-09
  - Change: README.md


2026-12-08
  - Fix:    silent fallback between custom Dataset class and torch.TensorDataset
  - Change: full dataset now uses custom Dataset class

  - Fix:    (Critical) var calling main test set during extra test 1
  - Fix:    (Critical) in valid_file() and no_file() check

  - Change: Cleaned evaluation code logic
  - Change: Changed the matplot graph
  - Change: Added another hand written test set: extra test 2
  - Change: Added Otsu and MorphT for the extra test sets
  - Change: Modified test_all_samples() and transforms calling logic


2026-12-06  
  - Base
``` 
