# Pneumonia Classification CNN

Customized CNN-based pneumonia classification
using chest X-ray images.

Developed by Talat Daylan.

## Dataset

400 chest X-ray images:

- Training: 280 images
- Validation: 60 images
- Testing: 60 images

## Model

- Customized CNN
- Input size: 128 x 128
- Grayscale images
- Adam optimizer
- Binary cross-entropy
- Dropout and data augmentation

## Performance Results

- Accuracy: 81.67%
- Precision: 78.79%
- Recall: 86.67%
- Specificity: 76.67%
- F1-score: 82.54%

## Run Locally

pip install -r requirements.txt

streamlit run app.py

## Medical Disclaimer

For academic and research purposes only.
Not a medical diagnostic tool.
