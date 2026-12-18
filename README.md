# Age-Gender-Detection
Age and Gender Detection using Python, OpenCV DNN, and Pretrained CNN Models. Includes face detection, age-group and gender prediction, image processing, and webcam-based detection.
# Age and Gender Detection using OpenCV and Deep Learning

An end-to-end computer vision project that detects faces and predicts their age group and gender using Python, OpenCV DNN, and pretrained Caffe CNN models.

The project uses the UTKFace-derived `age_gender.csv` dataset for data analysis and model evaluation. It also supports age and gender prediction from static images and live webcam input.

## Project Objectives

- Explore and clean facial image data.
- Analyze age, gender, and ethnicity distributions.
- Detect faces using OpenCV DNN.
- Predict gender and age groups using pretrained CNN models.
- Evaluate prediction performance.
- Examine performance differences across ethnicity groups.

## Technologies Used

- Python
- OpenCV
- OpenCV DNN
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Caffe pretrained CNN models

## Dataset

**Dataset:** Age, Gender and Ethnicity (Face Data) CSV, derived from UTKFace.

**Source:** https://www.kaggle.com/datasets/nipunarora8/age-gender-and-ethnicity-face-data-csv

The dataset contains the following columns:

| Column | Description |
|---|---|
| age | Age of the person |
| gender | Gender label (0 = Male, 1 = Female) |
| ethnicity | Ethnicity category |
| img_name | Image filename |
| pixels | 2,304 grayscale pixel values representing a 48×48 image |

The dataset is not included in the GitHub repository because of its large file size. Place `age_gender.csv` or `age_gender.csv.zip` in the project root or the `data/` directory.

## Project Workflow

### 1. Data Cleaning and Preparation
- Checked and handled missing values.
- Converted numerical columns to appropriate data types.
- Removed duplicate pixel records.
- Validated image pixel counts.
- Checked valid gender and ethnicity labels.
- Examined age outliers without automatically removing valid senior-age records.
- Created readable gender, ethnicity, and age-group labels.

A cleaning audit log is saved in `outputs/cleaning_audit_log.csv`.

### 2. Exploratory Data Analysis
Analyzed:
- Age distribution
- Gender distribution
- Ethnicity distribution
- Age distribution by gender
- Sample facial images

### 3. Face Detection
Used OpenCV DNN face detection with a Haar Cascade fallback when the DNN face detector files are unavailable.

### 4. Age and Gender Prediction
Used pretrained Caffe CNN models:
- Gender CNN for Male/Female classification.
- Age CNN for predicting one of eight age groups.

The predicted age groups are:
`(0-2)`, `(4-6)`, `(8-12)`, `(15-20)`, `(25-32)`, `(38-43)`, `(48-53)`, `(60-100)`.

### 5. Model Evaluation
Evaluated the pretrained models on a sample of 500 dataset images.

Evaluation metrics include:
- Gender accuracy
- Exact age-bucket accuracy
- Age accuracy within one adjacent bucket
- Age midpoint Mean Absolute Error (MAE)
- Confusion matrix
- Accuracy by ethnicity group

## Evaluation Results

Results from the current evaluation run:

| Metric | Result |
|---|---:|
| Evaluation samples | 500 |
| Gender accuracy | 78.2% |
| Exact age-bucket accuracy | 36.2% |
| Age accuracy within ±1 bucket | 76.0% |
| Age midpoint MAE | 11.6 years |

These results reflect evaluation on upscaled 48×48 grayscale images, not performance on all real-world face images.

## Key Observations

- Gender prediction achieved 78.2% accuracy on the evaluation sample.
- Exact age-group prediction was more difficult than gender prediction.
- Allowing predictions within one adjacent age group increased age accuracy to 76.0%.
- Performance differences were observed across ethnicity groups.
- The pretrained models were originally trained on higher-resolution color portraits, creating a domain gap when evaluated on low-resolution grayscale images.

See `outputs/insights_summary.md` for the generated findings and `outputs/subgroup_accuracy_by_ethnicity.csv` for subgroup results.

## Running the Project

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd age_gender_detection_project
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the Dataset

Place `age_gender.csv` or `age_gender.csv.zip` in either:
- The project root directory, or
- The `data/` directory.

### 4. Verify Model Files

The `models/` directory should contain:

- `age_deploy.prototxt`
- `age_net.caffemodel`
- `gender_deploy.prototxt`
- `gender_net.caffemodel`
- `opencv_face_detector.pbtxt`
- `opencv_face_detector_uint8.pb`

If model files are missing, consult the download instructions in `download_models.py`. This script checks for the files and prints download sources; it does not download them automatically.

### 5. Run the Jupyter Notebook

```bash
jupyter notebook age_gender_detection.ipynb
```

Run all cells to perform data cleaning, EDA, prediction, evaluation, and visualization.

### 6. Run Detection on an Image

```bash
python age_gender_app.py --input path/to/photo.jpg --output outputs/annotated_result.jpg
```

### 7. Run Live Webcam Detection

```bash
python age_gender_app.py
```

Press `q` to close the webcam window.

## Project Structure

```text
age_gender_detection_project/
│
├── age_gender_detection.ipynb
├── age_gender_app.py
├── download_models.py
├── requirements.txt
├── .gitignore
│
├── data/
│   └── age_gender.csv.zip
│
├── models/
│   ├── age_deploy.prototxt
│   ├── age_net.caffemodel
│   ├── gender_deploy.prototxt
│   ├── gender_net.caffemodel
│   ├── opencv_face_detector.pbtxt
│   └── opencv_face_detector_uint8.pb
│
└── outputs/
    ├── charts/
    │   ├── eda_distributions.png
    │   ├── evaluation_dashboard.png
    │   ├── prediction_samples.png
    │   └── sample_faces_grid.png
    ├── cleaning_audit_log.csv
    ├── evaluation_predictions.csv
    ├── subgroup_accuracy_by_ethnicity.csv
    └── insights_summary.md
```

## Limitations and Ethical Considerations

##Charts :

<img width="1931" height="1367" alt="eda_distributions" src="https://github.com/user-attachments/assets/5294fd11-f653-49db-8f15-248cb61a34dc" />
<img width="1928" height="1521" alt="evaluation_dashboard" src="https://github.com/user-attachments/assets/c8b35327-185b-4ffa-a849-bb0a02aeeb86" />
<img width="1711" height="1326" alt="prediction_samples" src="https://github.com/user-attachments/assets/c3fb996c-bd6e-434f-9c12-379893a4bdd6" />
<img width="1572" height="1326" alt="sample_faces_grid" src="https://github.com/user-attachments/assets/86394ff7-7231-45c5-ad08-ad274843d06b" />


- Age predictions are estimates, not exact ages.
- The pretrained models may perform differently on images with different lighting, resolution, pose, and image quality.
- Performance can vary across demographic groups.
- The models should not be used for high-stakes decisions, identity verification, or consequential judgments about individuals.
- Predicted gender is a model classification and does not establish a person's gender identity.

## Conclusion

This project demonstrates a computer vision pipeline combining face detection, pretrained deep learning models, image processing, and model evaluation. It also highlights the importance of dataset quality, domain differences, and demographic performance analysis when working with facial attribute prediction.
