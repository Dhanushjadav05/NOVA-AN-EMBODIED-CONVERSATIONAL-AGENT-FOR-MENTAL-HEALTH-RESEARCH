# Facial Expression & Behavior ML Pipeline: Scientific Report

## 1. Executive Summary
- **Research Goal:** Automated facial expression, action unit, and behavioral feature extraction for depression risk estimation in multimodal mental health research.
- **Dataset:** DAIC-WOZ Clinical Depression Database (AVEC 2017 Challenge - Complete 189 Participant Cohort).
- **Target Variable:** PHQ-8 Binary Depression (`PHQ-8 >= 10`, DSM-5 aligned moderate-to-severe depression).
- **Best Model Architecture:** LogisticRegression
- **Validation Balanced Accuracy:** 63.9%
- **Validation F1-Score:** 0.538
- **Validation ROC-AUC:** 0.681

## 2. Participant Cohort and Splits
| Partition | Total Participants | Control (PHQ < 10) | Depressed (PHQ >= 10) |
| :--- | :--- | :--- | :--- |
| **Training Set** | 107 | 77 | 30 |
| **Development Set** | 35 | 23 | 12 |
| **Official Test Set** | 47 | 33 | 14 |
| **Total Cohort** | 189 | - | - |

> [!NOTE]
> All participant splits strictly honor the official AVEC 2017 partition to eliminate any possibility of participant or temporal leakage between training, validation, and testing.

## 3. Extracted Facial Behavioral Features
1. **Facial Action Units (FACS):**
   - Positive affect: AU12 (Lip corner puller / smile), AU06 (Cheek raiser / Duchenne smile).
   - Negative affect & distress: AU15 (Lip corner depressor / frown), AU04 (Brow lowerer / furrow).
   - Emotional expressivity: Overall AU variance, velocity std, and flat affect index.
2. **Head Kinematics & Posture:**
   - Downward head tilt angle (`Rx` pitch).
   - Head velocity and psychomotor stillness ratio.
3. **Oculomotor & Gaze Dynamics:**
   - Downward gaze direction ratio (`gaze_y`).
   - Gaze aversion from conversational center.
   - Spontaneous blink rate per minute (AU45).

## 4. Held-Out Development Split Performance (N=35)
- **Accuracy:** 65.7%
- **Balanced Accuracy:** 63.9%
- **Sensitivity / Recall:** 58.3%
- **Specificity:** 69.6%
- **Precision:** 50.0%
- **F1-Score:** 0.538
- **ROC-AUC:** 0.681

### Validation Confusion Matrix
- True Negatives: 16
- False Positives: 7
- False Negatives: 5
- True Positives: 7

## 5. Official Held-Out Test Split Performance (N=47)
- **Test Accuracy:** 59.6%
- **Test Balanced Accuracy:** 52.7%
- **Test Sensitivity / Recall:** 35.7%
- **Test Specificity:** 69.7%
- **Test Precision:** 33.3%
- **Test F1-Score:** 0.345
- **Test ROC-AUC:** 0.589
- **Confusion Matrix (TN / FP / FN / TP):** 23 / 10 / 9 / 5

## 6. Scientific Limitations & Ethical Validity
1. **Target Specificity:** This model is trained specifically on PHQ-8 self-report depression scores. Predictions reflect potential depressive symptom severity and **must not** be conflated with PTSD, generalized anxiety disorder, or other psychological distress conditions without independent clinical validation.
2. **Avatar Integration:** The feature extractor module outputs standard ARKit blendshape names (`browDown`, `mouthSmile`, `jawOpen`, `eyeBlink`) for direct compatibility with Unity SkinnedMeshRenderer avatars.
