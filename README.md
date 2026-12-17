# CodeAlpha Handwritten Character Recognition

A Convolutional Neural Network (CNN) that recognizes handwritten digits (0 to 9) from images. Built for the **CodeAlpha Machine Learning Internship (Task 3)**.

## Objective
Given a 28 x 28 grayscale image of a handwritten digit, predict which digit it is, using image processing and deep learning.

## Dataset
**MNIST**, the standard benchmark for handwritten digit recognition.
- 60,000 training images and 10,000 test images
- 10 classes (digits 0 to 9)
- Each image is 28 x 28 pixels, grayscale
- Downloaded automatically by Keras (`tensorflow.keras.datasets.mnist`), so it is not stored in this repository

## Approach
1. **Preprocessing:** pixel values are scaled from 0-255 to 0-1 and images are reshaped to 28 x 28 x 1.
2. **Data augmentation:** small random rotation, zoom, and shift are applied during training only, so the model copes with messier handwriting.
3. **Model:** a CNN with two convolutional blocks, each with two Conv2D layers (3x3 filters), Batch Normalization, Max Pooling, and Dropout (32 then 64 filters). The output goes through Flatten, a Dense layer of 128 units with Dropout, and a 10-class softmax.
4. **Training:** Adam optimizer, sparse categorical cross-entropy loss, batch size 128, up to 15 epochs. Early stopping and learning-rate reduction on plateau are used, with 10% of the training data held out for validation.
5. **Evaluation:** accuracy, per-digit precision, recall, and F1-score, a confusion matrix, and a review of misclassified images on the 10,000 test images.

## Results
| Metric | Value |
|---|---|
| Test accuracy | **[XX.XX]%** |
| Macro-average F1-score | **[0.XXX]** |
| Random-guess baseline (10 classes) | 10% |

Per-digit performance (from the classification report):

| Digit | Precision | Recall | F1-score |
|---|---|---|---|
| 0 | [ ] | [ ] | [ ] |
| 1 | [ ] | [ ] | [ ] |
| 2 | [ ] | [ ] | [ ] |
| 3 | [ ] | [ ] | [ ] |
| 4 | [ ] | [ ] | [ ] |
| 5 | [ ] | [ ] | [ ] |
| 6 | [ ] | [ ] | [ ] |
| 7 | [ ] | [ ] | [ ] |
| 8 | [ ] | [ ] | [ ] |
| 9 | [ ] | [ ] | [ ] |

### Confusion matrix
![Confusion matrix](confusion_matrix.png)

### Training curves
![Training curves](training_curves.png)

### Sample predictions (green = correct, red = wrong)
![Sample predictions](sample_predictions.png)

### Misclassified examples
![Misclassified examples](misclassified.png)

## Key Insights
- The model reaches **[XX.XX]%** test accuracy, and the training and validation curves stay close together, so it generalizes well instead of memorizing.
- The easiest digits are **[digit]** and **[digit]**. The hardest are **[digit]** and **[digit]**.
- Most mistakes happen between **[digit A]** and **[digit B]** (check the confusion matrix). Some of the misclassified images are ambiguous even to a human reader.
- Augmentation and Dropout helped the model handle varied handwriting styles.

## Project Structure
```
CodeAlpha_HandwrittenRecognition/
├── handwritten_recognition.py   # full pipeline: load, train, evaluate, plot
├── confusion_matrix.png
├── training_curves.png
├── sample_predictions.png
├── misclassified.png
├── mnist_cnn.keras              # trained model
├── requirements.txt
└── README.md
```

## How to Run
1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Run the script (an internet connection is needed the first time to download MNIST):
   ```
   python handwritten_recognition.py
   ```

Training runs on CPU in roughly 5 to 15 minutes. The script saves the plots and the trained model.

## Use the Trained Model
```python
from tensorflow.keras.models import load_model
model = load_model("mnist_cnn.keras")
# image: numpy array of shape (1, 28, 28, 1), values scaled to 0-1
prediction = model.predict(image).argmax()
```

## Requirements
```
numpy
matplotlib
seaborn
scikit-learn
tensorflow
```
Python 3.12 is recommended for TensorFlow compatibility.

## Future Improvements
- Train on **EMNIST** to recognize handwritten letters as well as digits
- Extend to full words and sentences with a **CRNN** (CNN + recurrent layers + CTC loss)
- Build a Streamlit or Tkinter app where the user draws a digit and sees the prediction live
- Try a deeper architecture or an ensemble of CNNs

## Author
**[Your Name]**, Machine Learning Intern at [CodeAlpha](https://www.codealpha.tech)
[LinkedIn profile link]
