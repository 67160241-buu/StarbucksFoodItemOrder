# Starbucks Food Item Order Prediction

ML Deployment Project — Applied AI (AAI) | Burapha University
Instructor: Krisana Chinnasarn

## Problem Statement

ทำนายว่าลูกค้า Starbucks จะสั่งอาหารควบคู่กับเครื่องดื่มหรือไม่ (has_food_item)

Task: Binary Classification — 1 = สั่งอาหาร, 0 = ไม่สั่ง
Business Value: ช่วยวางแผน upsell และเตรียม inventory อาหารได้ตรงจุด

## Dataset

- จำนวน: 100,000 orders x 20 features
- Features ที่ใช้: 14 ตัว
- Missing values: 0
- Class ratio: 68.4% (No food) / 31.6% (Has food)

## Model Results

| Model              | CV F1 | Test F1 | AUC   |
|--------------------|-------|---------|-------|
| Logistic Regression| 0.650 | 0.665   | 0.872 |
| Random Forest      | 0.292 | 0.287   | 0.810 |
| Gradient Boosting  | 0.664 | 0.675   | 0.892 |
| GB Tuned (Best)    | 0.678 | 0.680   | 0.895 |

Tuning: RandomizedSearchCV (n_iter=20, 3-fold CV)

## Project Structure

```
app.py                                   # Streamlit web app
starbucks_ml_project.ipynb               # Notebook (EDA + modeling)
train_model.py                           # Script สำหรับ train โมเดลบนเครื่องตัวเอง
model.pkl                                # Trained model
starbucks_customer_ordering_patterns.csv # Dataset
requirements.txt
README.md
```

## How to Run

### Local
```bash
pip install -r requirements.txt
python train_model.py   # สร้าง model.pkl ใหม่บนเครื่องตัวเอง
streamlit run app.py
```

### Streamlit Cloud
1. Push ทุกไฟล์ขึ้น GitHub (รวม model.pkl และ .csv)
2. ไปที่ share.streamlit.io
3. Connect repo > Main file: app.py > Deploy

## Key Findings

- total_spend และ cart_size เป็น feature สำคัญที่สุด (importance 43% และ 35%)
- Gradient Boosting ดีที่สุด — AUC 0.895 บ่งชี้ว่าแยก class ได้ดีมาก
- ใช้ F1 + AUC แทน Accuracy เพราะ class imbalance 68:32

## Bonus Features

- เปรียบเทียบ 3 โมเดล + วิเคราะห์ว่าทำไม GB ดีกว่า
- Hyperparameter tuning (RandomizedSearchCV)
- Interactive feature importance ใน Streamlit app
