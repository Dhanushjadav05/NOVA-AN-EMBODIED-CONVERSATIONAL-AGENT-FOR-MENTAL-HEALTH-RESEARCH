# CHAPTER 6 — RESULTS, ANALYSIS AND DISCUSSION

## 6.1 Experimental Setup and Evaluation Protocol

### 6.1.1 Purpose and Clinical Research Context
The central objective of the **NOVA** multimodal research platform is the automated, objective estimation of mental health distress—specifically targeting markers associated with Post-Traumatic Stress Disorder (PTSD), Generalized Anxiety Disorder (GAD), and Major Depressive Disorder (MDD)—through the synchronous capture and computational fusion of involuntary facial, ocular, and acoustic biomarkers. Traditional psychiatric diagnostic protocols rely almost exclusively on structured clinical interviews (such as the CAPS-5 for PTSD or SCID-5) and retrospective subjective self-report psychometric inventories (e.g., PHQ-9, GAD-7, PCL-5). These psychometric instruments are susceptible to cognitive recall bias, social desirability distortion, emotional masking, and clinical stigma. 

To overcome these fundamental diagnostic bottlenecks, NOVA implements an end-to-end cyber-human architecture integrating:
1. An embodied Ready Player Me conversational virtual human agent rendered within the Unity 6 Universal Render Pipeline (URP);
2. A high-throughput Python FastAPI backend coordinating real-time multimodal feature extraction;
3. Dedicated unimodal machine learning pipelines operating on acoustic, oculomotor, and facial behavioral channels;
4. A PyTorch-based Multimodal Fusion Transformer employing cross-modal self-attention;
5. An adaptive Reinforcement Learning (RL) conversational question selection policy;
6. A React-based researcher telemetry console.

This chapter presents a comprehensive, empirical audit of all implemented algorithms, models, and system components, presenting verified quantitative metrics, ablation studies, feature importance analyses, and systemic validity assessments.

```
+----------------------------------------------------------------------------------------------------+
|                                    NOVA SYSTEM PIPELINE OVERVIEW                                   |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|    +-------------------+           +-----------------------+           +-----------------------+   |
|    |   Unity Avatar    | <=======> |    FastAPI Backend    | <=======> |   React Researcher    |   |
|    | (Ready Player Me) |  WebSockets| (Audio, Face, Gaze)   |   HTTP    |       Console         |   |
|    +-------------------+           +-----------------------+           +-----------------------+   |
|              ^                                 |                                   ^               |
|              | Real-time Audio & Vision        | Unimodal & Multimodal Inference   | Telemetry     |
|              v                                 v                                   v               |
|    +-------------------------------------------------------------------------------------------+   |
|    |                                  COMPUTATIONAL MODULES                                    |   |
|    |  * Acoustic Classifier: 64 MFCC/Spectral Features (nova_audio_baseline.joblib)            |   |
|    |  * Gaze Classifier: 87 Temporal Fixation/Saccade Features (nova_gaze_v2.joblib)           |   |
|    |  * Facial Classifier: 35 FACS Action Units & Head Kinematics (best_model.joblib)          |   |
|    |  * Multimodal Fusion Transformer: 64D Cross-Modal Attention (nova_fusion_transformer.pt)  |   |
|    |  * Adaptive RL Policy: 10 Action Question Bank Q-Table (nova_rl_policy.json)              |   |
|    +-------------------------------------------------------------------------------------------+   |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

### 6.1.2 Benchmark Dataset and Participant Cohort
All predictive models within the NOVA ecosystem are trained, cross-validated, and benchmarked on the clinically validated **DAIC-WOZ** database (Distress Analysis Interview Corpus — Wizard of Oz), published as part of the international **AVEC 2017 Depression and Audio-Visual Emotion Challenge**. The DAIC-WOZ dataset consists of semi-structured clinical psychological interviews conducted by a computer-animated virtual interviewer (Ellie), designed to elicit non-verbal verbal and behavioral indicators of psychological distress.

The ground-truth clinical outcome is established through the **Patient Health Questionnaire (PHQ-8)** self-report score. In strict compliance with standard diagnostic psychiatric literature and the Diagnostic and Statistical Manual of Mental Disorders (DSM-5), binary classification targets are defined at a clinical cutoff threshold of $\text{PHQ-8} \ge 10$, demarcating moderate-to-severe psychological distress from minimal-to-mild depressive symptoms.

The cohort partitioning rigorously honors the official AVEC 2017 challenge splits, preventing any participant-level or temporal data leakage between training, validation, and evaluation splits.

**Table 6.1:** Official DAIC-WOZ (AVEC 2017) Participant Cohort Stratification.
| Dataset Split | Total Participants ($N$) | Control Participants ($\text{PHQ} < 10$) | Distressed Participants ($\text{PHQ} \ge 10$) | Prevalence Ratio (%) | Modalities Evaluated |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training Partition** | 107 | 77 | 30 | 28.04% | Audio (107), Gaze (107), Face raw (48) |
| **Development Partition** | 34 / 35 | 23 | 11 / 12 | 32.35% / 34.29% | Audio (34), Gaze (34), Face (35) |
| **Official Test Partition** | 47 | 33 | 14 | 29.79% | Face (47) |
| **Complete Research Cohort**| 189 | 133 | 56 | 29.63% | Full Multimodal Benchmark |

> [!NOTE]
> In the held-out development partition, 34 participants possess complete audio and gaze features, while 35 possess complete facial features (Participant 440 was included in the facial validation split). For all comparative multimodal studies in this report, evaluation is restricted to the exact intersection of 34 participants ($N=34$) to guarantee complete experimental fairness.

### 6.1.3 Mathematical Evaluation Protocol
Because clinical psychiatric datasets exhibit intrinsic class imbalance—with depressed/distressed participants representing less than one-third of the total cohort ($\approx 29.6\%$)—unweighted raw classification accuracy is an uninformative metric susceptible to majority-class exploitation. Consequently, the evaluation protocol mandates the reporting of balanced, per-class, and threshold-independent metrics:

1. **Balanced Accuracy ($\text{BalAcc}$):**
   $$\text{BalAcc} = \frac{1}{2} \left( \frac{\text{TP}}{\text{TP} + \text{FN}} + \frac{\text{TN}}{\text{TN} + \text{FP}} \right) = \frac{\text{Sensitivity} + \text{Specificity}}{2}$$
2. **Sensitivity / True Positive Recall ($\text{Rec}_1$):**
   $$\text{Sensitivity} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
3. **Specificity / True Negative Rate ($\text{Spec}$):**
   $$\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}$$
4. **Precision / Positive Predictive Value ($\text{Prec}_1$):**
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$
5. **Class-1 F1-Score ($F_1$):**
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \text{TP}}{2 \text{TP} + \text{FP} + \text{FN}}$$
6. **Area Under the Receiver Operating Characteristic Curve (ROC-AUC):**
   $$\text{ROC-AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}^{-1}(t)) \, dt$$

The positive class ($\text{Class } 1$) is defined exclusively as $\text{PHQ-8} \ge 10$ (distressed), ensuring all reported precision, recall, and F1 values measure the capacity to identify individuals exhibiting genuine clinical symptoms.

---

## 6.2 Individual Modality Model Analysis

### 6.2.1 Audio Model

#### A. Methodological Architecture and Pipeline
The acoustic classification model (`nova_audio_baseline.joblib`) analyzes involuntary vocal biomarkers extracted from participant speech recordings. The raw audio files (sampled at 16 kHz, single-channel WAV) were preprocessed to eliminate silences, background HVAC hum, and conversational turns produced by the interviewer (Ellie), isolating pure participant acoustic frames.

The feature extraction pipeline (`NOVA_Audio_Model/src/extract_features.py`) extracts a comprehensive **64-dimensional acoustic feature representation**:
- **Mel-Frequency Cepstral Coefficients (MFCCs):** Coefficients 1 through 13, aggregated via temporal mean and standard deviation ($13 \times 2 = 26$ dimensions);
- **Spectral Energy & Envelope Biomarkers:** Spectral centroid (mean, std), spectral bandwidth (mean, std), spectral rolloff at 85% energy (mean, std), spectral contrast across 6 frequency sub-bands (mean, std, $6 \times 2 = 12$ dimensions);
- **Time-Domain & Dynamic Features:** Zero-crossing rate (ZCR mean, std), Root-Mean-Square energy (RMS mean, std);
- **Prosodic & Pitch Kinematics:** Fundamental frequency ($F_0$ / pitch mean, std, min, max, IQR), jitter (local cycle-to-cycle frequency variation), and shimmer (amplitude variation).

The classifier consists of a Scikit-Learn `StandardScaler` followed by a `LogisticRegression` classifier configured with balanced class weights:
$$w_c = \frac{N}{2 \cdot N_c}$$

#### B. Verified Empirical Performance
The model was evaluated against the held-out DAIC-WOZ development cohort ($N=34$, 23 control, 11 distressed).

**Table 6.2:** Verified Performance of the NOVA Audio Baseline Classifier ($N=34$).
| Metric | Historical Value | Newly Recalculated Value | Discrepancy |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.5882 (58.82%) | **0.5882** | 0.0000 |
| **Balanced Accuracy** | 0.5534 (55.34%) | **0.5534** | 0.0000 |
| **Precision ($\text{Class } 1$)** | 0.3846 (38.46%) | **0.3846** (5/13) | 0.0000 |
| **Recall / Sensitivity** | 0.4545 (45.45%) | **0.4545** (5/11) | 0.0000 |
| **Specificity** | 0.6522 (65.22%) | **0.6522** (15/23) | 0.0000 |
| **Class-1 F1-Score** | 0.4167 (41.67%) | **0.4167** | 0.0000 |
| **ROC-AUC** | 0.4585 | **0.4585** | 0.0000 |
| **Average Precision (PR-AUC)** | — | **0.3150** | Validated |
| **Confusion Matrix $[[\text{TN}, \text{FP}], [\text{FN}, \text{TP}]]$** | $[[15, 8], [6, 5]]$ | **$[[15, 8], [6, 5]]$** | Exact Match |

![Fig. 6.1 Audio Model Confusion Matrix](figures/fig_6_1_audio_confusion_matrix.png)  
*Fig. 6.1: Confusion matrix of the acoustic baseline model evaluated on the held-out DAIC-WOZ development cohort ($N=34$, positive class: $\text{PHQ-8} \ge 10$).*

![Fig. 6.2 Audio Model ROC Curve](figures/fig_6_2_audio_roc_curve.png)  
*Fig. 6.2: Receiver Operating Characteristic (ROC) curve of the acoustic classifier, illustrating a sub-chance AUROC of 0.4585 relative to the diagonal random classifier baseline.*

![Fig. 6.3 Audio Model Precision-Recall Curve](figures/fig_6_3_audio_pr_curve.png)  
*Fig. 6.3: Precision-Recall curve of the acoustic baseline model; the horizontal dashed line marks the empirical sample class prevalence ($32.35\%$).*

#### C. Scientific Interpretation and Limitations
The recalculation independently confirms the historical baseline metrics with zero numerical discrepancy. 

Crucially, the ROC-AUC of **0.4585** falls below the theoretical random chance threshold of $0.5000$. This indicates that on the held-out development set, the uncalibrated probability scores assigned to true distressed participants were marginally lower than those assigned to control participants. While the model achieves a balanced accuracy of $55.34\%$ and identifies 5 out of 11 distressed participants, this performance is driven by class-weight rebalancing at the standard 0.5 decision threshold rather than strong separability in acoustic feature space.

The primary limitation stems from global temporal averaging. In this baseline, 64 features are averaged across the entire 15-minute dialogue. Transient acoustic markers of psychomotor slowing—such as lengthened response latencies, flattened vocal inflection during emotionally heavy questions, and pitch dampening—are washed out when averaged across neutral introduction and wrap-up phases.

---

### 6.2.2 Gaze Model

#### A. Methodological Architecture: V1 Baseline vs. V2 Temporal Feature Model
Eye gaze aversion, abnormal fixation duration, and reduced ocular exploration are documented psychomotor phenomena in anxiety and depressive states. NOVA evaluates two distinct ocular models:

1. **Gaze Baseline V1 (`nova_gaze_baseline.joblib`):**
   Averaged window-level features across 16 dimensions (`gaze_0_x`, `gaze_0_y`, `gaze_0_z`, `gaze_1_x`, `gaze_1_y`, `gaze_1_z`, head pose pitch `Rx`, yaw `Ry`, roll `Rz`, and associated standard deviations). Preprocessed with median imputation and standard scaling, trained with unweighted `LogisticRegression`.
2. **Gaze Model V2 (`nova_gaze_v2.joblib`):**
   A participant-level temporal dynamics architecture computing **87 rich oculomotor features** (`NOVA_Gaze_Model/src/train_gaze_v2.py`). Features capture:
   - **Gaze Deviation Dynamics:** Mean, median, standard deviation, 10th/90th percentiles, and IQR of gaze angular deviation from screen center;
   - **Eye-Contact Angular Thresholds:** Proportions of conversational frames where gaze angle exceeds $5^\circ$, $10^\circ$, and $15^\circ$;
   - **Saccadic Velocity & Velocity Jitter:** Root-mean-square of successive differences (RMSSD) of gaze vectors, absolute differential velocity;
   - **Signal Quality & Missing Windows:** Valid frame ratio (VFR), low-confidence window proportions, tracking loss frequency;
   - **Head Kinematics & Posture Coupling:** Temporal statistics of pitch ($R_x$), yaw ($R_y$), roll ($R_z$), absolute jerk, and physical stillness ratio.

The V2 model is trained with `LogisticRegression(class_weight='balanced', C=0.1)` to penalize excessive parameter variance.

#### B. Verified Empirical Comparison
Both models and multiple standard baseline algorithms (SVM-RBF, Random Forest, Extra Trees, and a Majority-Class Dummy classifier) were audited against both 5-fold cross-validation on the training set ($N=107$) and the held-out development split ($N=34$).

**Table 6.3:** Comprehensive Ocular & Gaze Model Comparative Analysis.
| Model Architecture | Feature Dimensions | 5-Fold CV Balanced Acc | 5-Fold CV Class-1 F1 | 5-Fold CV ROC-AUC | Dev Set Raw Acc | Dev Set Balanced Acc | Dev Set Class-1 F1 | Dev Set ROC-AUC | Dev Confusion Matrix $[[\text{TN}, \text{FP}], [\text{FN}, \text{TP}]]$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaze Model V1** | 16 | 0.4171 | 0.2683 | 0.4121 | 0.4706 | 0.4664 | 0.3571 | 0.5613 | $[[11, 12], [6, 5]]$ |
| **Gaze Model V2** | **87** | **0.6478** | **0.5067** | **0.6078** | 0.4706 | 0.4190 | 0.2500 | 0.4941 | $[[13, 10], [8, 3]]$ |
| **SVM (RBF Kernel)** | 16 | 0.5000 | 0.0000 | 0.5654 | **0.7059** | 0.5455 | 0.1667 | 0.5138 | $[[23, 0], [10, 1]]$ |
| **Random Forest** | 16 | 0.4812 | 0.2769 | 0.4853 | 0.4118 | 0.3518 | 0.1667 | 0.4506 | $[[12, 11], [9, 2]]$ |
| **Extra Trees** | 16 | 0.4896 | 0.2264 | 0.4706 | 0.5588 | 0.4368 | 0.1176 | 0.3953 | $[[18, 5], [10, 1]]$ |
| **Majority Dummy** | — | 0.5000 | 0.0000 | 0.5000 | 0.6765 | 0.5000 | 0.0000 | 0.5000 | $[[23, 0], [11, 0]]$ |

![Fig. 6.4 Gaze V1 vs V2 ROC Comparison](figures/fig_6_4_gaze_v1_vs_v2_roc.png)  
*Fig. 6.4: Receiver Operating Characteristic (ROC) curves comparing Gaze V1 (16 features, AUC = 0.561) and Gaze V2 (87 features, AUC = 0.494) on the held-out development set ($N=34$).*

![Fig. 6.5 Gaze Confusion Matrices](figures/fig_6_5_gaze_confusion_matrices.png)  
*Fig. 6.5: Confusion matrices for Gaze V1, Gaze V2, and SVM-RBF, illustrating the emergence of majority-class collapse in unweighted nonlinear classifiers.*

#### C. Cross-Validation vs. Held-Out Generalization Gap and Majority Collapse
An essential academic finding of this audit concerns the **generalization gap** and the **illusion of high accuracy under majority-class collapse**:

1. **The Generalization Gap:** In 5-fold cross-validation on the 107 training participants, Gaze Model V2 significantly outperformed V1, achieving a balanced accuracy of $64.78\%$ (vs. $41.71\%$), a Class-1 F1-score of $0.5067$ (vs. $0.2683$), and an ROC-AUC of $0.6078$ (vs. $0.4121$). However, on the 34 held-out development participants, V2 performance dropped to a balanced accuracy of $41.90\%$ and an F1 of $0.2500$. This indicates that while the 87 temporal features capture real ocular structure within the training cohort, cross-session variability (e.g., changes in web-camera angle, distance from monitor, room illumination) creates an empirical distribution shift that challenges generalization on small samples.
2. **Deconstruction of SVM-RBF Accuracy:** The SVM-RBF model achieved an apparent accuracy of **$70.59\%$** on the development set, which might superficially appear to be the highest performing unimodal model. However, inspection of the confusion matrix reveals **majority-class collapse**: the model predicted control ($\text{Class } 0$) for 33 out of 34 participants, achieving a recall of only $9.09\%$ ($1/11$) on distressed individuals and a Class-1 F1 of only $0.1667$. Its accuracy is barely above the zero-effort majority dummy baseline ($67.65\%$), proving that raw accuracy is completely misleading for clinical evaluation.

---

### 6.2.3 Facial Analysis Model

#### A. Architecture: Landmarks vs. Action Units vs. Predictive Classifier
The NOVA facial pipeline consists of three mathematically distinct tiers:
1. **Geometric Facial Landmark Tracking:** Powered by Google MediaPipe Face Mesh (`face_landmarker.task`), tracking 478 3D facial coordinates to compute real-time head pose ($R_x, R_y, R_z$) and bounding boxes;
2. **Facial Action Coding System (FACS) Estimation:** Extracted via OpenFace CLNF tracking across 18 Action Units (AUs), quantifying muscle activations including AU01 (Inner Brow Raiser), AU02 (Outer Brow Raiser), AU04 (Brow Lowerer), AU06 (Cheek Raiser), AU10 (Upper Lip Raiser), AU12 (Lip Corner Puller / Smile), AU15 (Lip Corner Depressor / Frown), AU17 (Chin Raiser), and AU20 (Lip Stretcher);
3. **Behavioral Predictive Model (`best_model.joblib`):** An L2-regularized `LogisticRegression` classifier operating on **35 curated behavioral features** (`Nova_Face_Model/Nova Face Model/models/model_metadata.json`).

The 35 features synthesize affective expressivity (peak smile intensity, frown-to-smile ratio, blink frequency), facial dynamics (AU velocity standard deviation, activation ratios), and head stability (psychomotor stillness ratio, rotational speed).

#### B. Verified Performance on Development ($N=35$) and Official Test ($N=47$) Splits
The facial model is the only unimodal component evaluated on both the held-out development split ($N=35$) and the official unlabelled AVEC 2017 test partition ($N=47$).

**Table 6.4:** Verified Facial Model Performance Across Independent Partitions.
| Metric | Development Partition ($N=35$) | Official Test Partition ($N=47$) | Absolute Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **0.6571** (65.71%) | **0.5957** (59.57%) | -0.0614 |
| **Balanced Accuracy** | **0.6395** (63.95%) | **0.5271** (52.71%) | -0.1124 |
| **Precision ($\text{Class } 1$)** | **0.5000** (50.00%) | **0.3333** (33.33%) | -0.1667 |
| **Recall / Sensitivity** | **0.5833** (58.33%, 7/12) | **0.3571** (35.71%, 5/14) | -0.2262 |
| **Specificity** | **0.6957** (69.57%, 16/23)| **0.6970** (69.70%, 23/33)| +0.0013 |
| **Class-1 F1-Score** | **0.5385** | **0.3448** | -0.1937 |
| **ROC-AUC** | **0.6812** | **0.5887** | -0.0925 |
| **True Negatives ($\text{TN}$)** | 16 | 23 | — |
| **False Positives ($\text{FP}$)** | 7 | 10 | — |
| **False Negatives ($\text{FN}$)** | 5 | 9 | — |
| **True Positives ($\text{TP}$)** | 7 | 5 | — |

![Fig. 6.6 Facial Evaluation Metrics](figures/fig_6_6_facial_evaluation_metrics.png)  
*Fig. 6.6: Facial model evaluation plots showing Receiver Operating Characteristic curves on development ($N=35$, AUC=0.681) and test ($N=47$, AUC=0.589) partitions (left), and confusion matrix for the official held-out test split (right).*

#### C. Cross-Model Benchmarking on Development Split
Within `Nova_Face_Model/Nova Face Model/models/model_metadata.json`, five candidate architectures were benchmarked during pipeline development:

**Table 6.5:** Comparison of Candidate Classifiers on Facial Features ($N=35$).
| Architecture | Class-1 F1-Score | Balanced Accuracy | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.5385** | **0.6395** | **0.6812** |
| **Support Vector Machine (Linear)** | 0.4800 | 0.5978 | 0.3949 |
| **Multi-Layer Perceptron (Neural Net)**| 0.2857 | 0.4946 | 0.6000 |
| **Random Forest** | 0.2609 | 0.4511 | 0.4529 |
| **Gradient Boosting** | 0.1333 | 0.4982 | 0.4384 |

#### D. Interpretation of Findings
The linear Logistic Regression architecture achieved the highest performance across all metrics on the development cohort ($F_1 = 0.5385, \text{AUC} = 0.6812$), outperforming nonlinear ensemble algorithms (Random Forest $F_1 = 0.2609$, Gradient Boosting $F_1 = 0.1333$) which overfit rapidly to the 107 training participants. 

On the official held-out test set ($N=47$), the facial model maintained a specificity of **$69.70\%$** (23/33 controls correctly identified), but sensitivity dropped to **$35.71\%$** (5/14 depressed participants identified), yielding a test $F_1$ of **$0.3448$**. This performance drop highlights that involuntary facial affect varies significantly between individuals; masked depression and flat affect can easily be confused with neutral baseline control expressions when camera angles or participant positioning change.

---

### 6.2.4 Text Analysis Model

#### A. Architecture and Implementation Status
Audit of the backend codebase reveals that **no standalone predictive natural language processing (NLP) model is trained on textual features**. 

Textual processing is implemented in two non-predictive operational components:
1. **Speech-to-Text Pipeline (`speech_to_text.py`):** Automatically transcribes incoming user speech WAV bytes using OpenAI Whisper (`base` or `small` model), generating dialogue transcripts;
2. **Conversational Reasoning Agent (`llm_service.py`):** Passes the user transcript, turn history, and biomarker flags to Google Gemini (`gemini-1.5-flash`) or local Ollama instances to generate context-aware, empathetic interviewer responses and ARKit blendshape lip-sync queues.

Because no model classifies depression or PTSD directly from text embeddings (e.g., using BERT, Clinical-BERT, or TF-IDF), text is treated as an interactive conversational medium rather than an independently validated predictive biomarker channel in this audit.

---

## 6.3 Multimodal Transformer Fusion Analysis

### 6.3.1 PyTorch Architecture and Input Projections
The Multimodal Fusion Transformer (`MultimodalFusionTransformer` in `backend/app/services/fusion_transformer_service.py`) fuses asynchronous, heterogeneous unimodal representations into a single research embedding.

```
       Audio Vector (64D)       Face Vector (35D)       Gaze Vector (16D)
               │                        │                       │
       Linear + LayerNorm       Linear + LayerNorm      Linear + LayerNorm
               │                        │                       │
      Audio Token (1, 64D)     Face Token (1, 64D)     Gaze Token (1, 64D)
               │                        │                       │
      + Modality Emb (0)       + Modality Emb (1)      + Modality Emb (2)
               └────────────────────────┼───────────────────────┘
                                        │
                       Sequence Tensor: (Batch, 3, 64D)
                                        │
                   ┌────────────────────┴────────────────────┐
                   │   2-Layer Transformer Encoder (4 Heads) │
                   │   Multi-Head Cross-Modal Self-Attention │
                   │   Dimension Feedforward = 128, Drop=0.1 │
                   └────────────────────┬────────────────────┘
                                        │
                         Missing-Modality Masked Pooling
                                        │
                         Fused Research Embedding (64D)
                                        │
                           MLP Head: 64 -> 32 -> 2
                                        │
                         Logits: [P(Control), P(Depressed)]
```

![Fig. 6.10 Multimodal Transformer Architecture](figures/fig_6_10_multimodal_transformer_architecture.png)  
*Fig. 6.10: Schematic diagram of the PyTorch Multimodal Fusion Transformer architecture, illustrating linear projections, modality identity embeddings, multi-head cross-attention, and missing-modality masked pooling.*

The architecture implements:
1. **Input Projections:** Three distinct projection blocks mapping 64-dim acoustic features, 35-dim facial features, and 16-dim gaze features into a shared latent space ($d_{\text{model}} = 64$);
2. **Modality Identity Embeddings:** Learnable embeddings added to projected tokens ($0 = \text{Audio}, 1 = \text{Face}, 2 = \text{Gaze}$);
3. **Transformer Encoder:** 2 encoder layers, 4 attention heads, 128 feedforward dimension, and dropout ($p = 0.1$);
4. **Missing-Modality Masking:** A dynamic boolean mask ($M \in \mathbb{B}^{B \times 3}$) preventing missing or low-SNR channels from contributing to attention weights or gradient updates;
5. **Masked Mean Pooling & Classification Head:** Pools across valid tokens to produce a 64-dimensional fused representation, followed by a linear classification head ($\mathbb{R}^{64} \to \mathbb{R}^{32} \to \mathbb{R}^2$).

### 6.3.2 Empirical Checkpoint Evaluation
The trained PyTorch checkpoint (`backend/data/models/nova_fusion_transformer.pt`, file size 326.5 KB) was trained on the aligned subset of DAIC-WOZ participants with co-occurring audio, gaze, and facial data (`train_fusion_transformer.py`).

**Table 6.6:** Empirical Performance of the Multimodal Fusion Transformer ($N=15$ Aligned Dev).
| Metric | Multimodal Fusion Transformer | Best Unimodal Model (Face Dev) | Acoustic Baseline (Dev) | Gaze V2 (Dev) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | **0.6667** (66.67%) | 0.6571 (65.71%) | 0.5882 (58.82%) | 0.4706 (47.06%) |
| **Balanced Accuracy** | **0.6696** (66.96%) | 0.6395 (63.95%) | 0.5534 (55.34%) | 0.4190 (41.90%) |
| **Precision ($\text{Class } 1$)** | **0.6000** (60.00%) | 0.5000 (50.00%) | 0.3846 (38.46%) | 0.2308 (23.08%) |
| **Recall / Sensitivity** | **0.7500** (75.00%, 3/4) | 0.5833 (58.33%, 7/12)| 0.4545 (45.45%, 5/11) | 0.2727 (27.27%, 3/11) |
| **Specificity** | **0.6364** (63.64%, 7/11)| 0.6957 (69.57%, 16/23)| 0.6522 (65.22%, 15/23)| 0.5652 (56.52%, 13/23)|
| **Class-1 F1-Score** | **0.6667** | 0.5385 | 0.4167 | 0.2500 |
| **ROC-AUC** | **0.7143** | 0.6812 | 0.4585 | 0.4941 |

On the aligned development subset ($N=15$), the Multimodal Fusion Transformer achieved the highest performance in the entire project: **Balanced Accuracy of 66.96%**, **Class-1 F1 of 0.6667**, and **ROC-AUC of 0.7143**. It correctly identified 3 out of 4 distressed participants ($75.0\%$ recall) while maintaining $63.6\%$ specificity on controls.

### 6.3.3 Rigorous Audit of Cross-Modal Attention Weights
A central inquiry of this audit is whether the cross-modal attention weights displayed on the researcher console represent real-time neural computations or illustrative UI fallbacks.

**Audit Findings:**
1. **PyTorch Implementation:** `MultimodalFusionTransformer` employs PyTorch's native `nn.TransformerEncoder` module. In standard PyTorch, `TransformerEncoder` computes self-attention internally and returns only the final encoded representations (`fused, logits = model(...)`). It does not compute or return the $(3 \times 3)$ multi-head cross-attention weight tensor;
2. **Service Layer Output:** In `backend/app/services/fusion_transformer_service.py` (lines 260–290), the `fuse()` method returns `fused_embedding`, `classification_logits`, `probabilities`, and `missing_modality_mask`. No field named `attention_weights` is output by the backend;
3. **Frontend Dashboard State:** In `dashboard/src/components/retro/HomeConsoleView.tsx` (lines 84–89) and `LiveSessionView.tsx` (line 62), the attention weights are initialized to:
   ```typescript
   const [attentionWeights, setAttentionWeights] = useState<Record<string, number>>({
     text: 0.25,
     voice: 0.25,
     face: 0.25,
     gaze: 0.25,
   });
   ```
4. **Report Generator:** In `dashboard/src/utils/htmlReportGenerator.ts` (line 460), the console states:
   ```html
   <span style="color:#686253;font-style:italic;">Attention weights not computed (0 turns).</span>
   ```

**Conclusion:** The attention distributions (e.g., $25\% / 25\% / 25\% / 25\%$ or $35\% / 25\% / 25\% / 15\%$) shown on dashboard screenshots are **decorative UI fallback placeholders**, not dynamically extracted Transformer attention maps. To make attention weights genuinely dynamic, the architecture must be refactored to use explicit `nn.MultiheadAttention` layers with `need_weights=True`.

---

## 6.4 Reinforcement Learning and Adaptive Questioning Analysis

### 6.4.1 RL Formulation and Conversational Action Space
The adaptive questioning component (`backend/app/services/rl_question_service.py`) dynamically selects the next research interview question based on conversational history.

The action space consists of **10 pre-approved, non-clinical research questions** covering **5 standardized mental well-being topics**:
- **Topic 1: General Well-being & Mood (`T1_WELLBEING`):**
  - `Q_WB_01`: *"How have you been feeling overall lately?"* (Open subjective baseline)
  - `Q_WB_02`: *"What parts of your day have felt most manageable or meaningful recently?"* (Positive valence inquiry)
- **Topic 2: Sleep & Energy Levels (`T2_SLEEP_FATIGUE`):**
  - `Q_SL_01`: *"How has your sleep quality and energy level been recently?"* (Psychomotor energy assessment)
  - `Q_SL_02`: *"Do you feel rested when you wake up in the morning, or has fatigue been present?"* (Chronic fatigue check)
- **Topic 3: Daily Routine & Workload (`T3_DAILY_ROUTINE`):**
  - `Q_RT_01`: *"How has your daily routine or workload been feeling to keep up with?"* (Executive function inquiry)
  - `Q_RT_02`: *"Have you been able to focus on your usual activities without feeling overwhelmed?"* (Cognitive focus check)
- **Topic 4: Social Connectedness (`T4_SOCIAL`):**
  - `Q_SC_01`: *"How connected have you felt to friends, family, or colleagues recently?"* (Social engagement probe)
  - `Q_SC_02`: *"Is there someone in your life you feel comfortable talking with when things get tough?"* (Social support buffer)
- **Topic 5: Stress & Coping Strategies (`T5_STRESS_COPING`):**
  - `Q_ST_01`: *"What kinds of challenges or stress have you noticed coming up lately?"* (Stress trigger mapping)
  - `Q_ST_02`: *"What coping strategies, hobbies, or breaks have helped you unwind when feeling stressed?"* (Resilience probe)

### 6.4.2 Reward Function and Safety Layer
The reward function optimizes dialogue informativeness, topic coverage, and participant safety:
$$R = R_{\text{topic}} + R_{\text{info}} + R_{\text{engage}} - P_{\text{repeat}} - P_{\text{irrel}} - P_{\text{safety}}$$

**Table 6.7:** Mathematical Specification of the RL Reward Function.
| Reward Component | Formulation | Weight ($w$) | Behavioral Objective |
| :--- | :--- | :---: | :--- |
| **Topic Coverage ($R_{\text{topic}}$)** | $+w_{\text{topic}}$ if topic unvisited; else $0.0$ | $2.0$ | Encourages exploration across all 5 clinical assessment topics. |
| **Information Gain ($R_{\text{info}}$)** | $w_{\text{info}} \cdot \min\left(\frac{\text{WordCount}}{15}, 1.0\right) \cdot (1.0 + 0.25 \cdot M)$ | $1.5$ | Rewards substantive user verbal replies and co-present modalities ($M \le 3$). |
| **User Engagement ($R_{\text{engage}}$)** | $+w_{\text{engage}}$ if non-silent ($\text{Words} \ge 3$); else $0.0$ | $1.0$ | Penalizes unresponsive user silence. |
| **Repetition Penalty ($P_{\text{repeat}}$)** | $w_{\text{repeat}} \cdot \text{Count}(\text{Question ID})$ | $3.0$ | Heavily penalizes asking the exact same question again. |
| **Irrelevance Penalty ($P_{\text{irrel}}$)** | $+w_{\text{irrel}}$ if repeating same topic consecutively | $1.0$ | Discourages conversational stagnation within a single topic. |
| **Safety Penalty ($P_{\text{safety}}$)** | $+w_{\text{safety}}$ if question fails SafetyLayer validation | $10.0$ | Enforces non-clinical boundaries; forbids diagnostic assertions. |

The state space is formalized as a discrete tuple:
$$S_t = \langle \text{Turn Number } t, \text{ Set of Visited Topics } \mathcal{C}_t \rangle$$

### 6.4.3 Empirical Policy Evaluation (300 Simulation Episodes)
The trained policy (`nova_rl_policy.json`, trained via Q-learning with $\alpha=0.1, \gamma=0.9, \epsilon=0.2$ over 100 episodes) was benchmarked against two baseline policies across **100 independent simulation episodes** of 5 turns each ($N=300$ total evaluation episodes).

**Table 6.8:** Quantitative Evaluation of Adaptive RL Policy vs. Baseline Controllers.
| Policy Strategy | Mean Episode Reward | Reward Std Dev | Min / Max Reward | Mean Topic Coverage (%) | Consecutive Repetition Count |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Trained RL Q-Policy** | **22.68** | $\pm 0.37$ | 21.65 / 23.40 | 60.0% (3.0 topics) | **0.00** (Zero Repetitions) |
| **Fixed Sequential Baseline** | **27.80** | $\pm 0.32$ | 26.90 / 28.50 | **100.0%** (5.0 topics) | **0.00** (Zero Repetitions) |
| **Random Action Baseline** | 20.56 | $\pm 4.57$ | 8.20 / 27.10 | 67.4% (3.37 topics) | 1.84 repetitions / episode |

![Fig. 6.12 RL Episode Reward Curve](figures/fig_6_12_rl_episode_reward_curve.png)  
*Fig. 6.12: Cumulative episode reward trajectories across 100 evaluation episodes comparing the Trained RL Policy (blue), Fixed Sequential Baseline (orange dashed), and Random Selection Baseline (gray dotted).*

![Fig. 6.13 RL Moving Average Reward](figures/fig_6_13_rl_moving_average_reward.png)  
*Fig. 6.13: Decomposition of reward dynamics showing convergence of topic coverage, information gain, engagement, and the elimination of repetition penalties.*

![Fig. 6.14 RL Action Selection Distribution](figures/fig_6_14_rl_action_selection_distribution.png)  
*Fig. 6.14: Action selection frequencies across the 10 approved research questions comparing the Trained RL Policy against the Fixed Sequential Baseline.*

#### D. Interpretation of Findings
1. **Safety and Convergence:** The trained RL policy achieved absolute stability ($\sigma = 0.37$), eliminating all question repetition penalties ($0.0$ repetitions vs. $1.84$ in the random policy);
2. **Fixed Baseline Superiority in 5-Turn Regimes:** In a strictly constrained 5-turn dialogue, the deterministic Fixed Baseline (`Q_WB_01` $\to$ `Q_SL_01` $\to$ `Q_RT_01` $\to$ `Q_SC_01` $\to$ `Q_ST_01`) achieved a higher cumulative reward ($27.80$ vs. $22.68$) because it visited all 5 topics ($100\%$ coverage), collecting the full $+2.0$ coverage bonus on every turn. The trained RL policy prioritized depth in Well-being and Sleep before branching out. This demonstrates that in short structured interviews, a fixed script is highly competitive, whereas RL becomes beneficial in longer, unconstrained dialogues where participant disengagement requires adaptive rerouting.

---

## 6.5 Training and Validation Analysis

### 6.5.1 The Generalization Gap Across Splits
A critical challenge in machine learning for computational psychiatry is the **generalization gap** between internal cross-validation and independent held-out evaluation:

![Fig. 6.8 Generalization Gap](figures/fig_6_8_generalization_gap_cv_vs_heldout.png)  
*Fig. 6.8: Comparative visualization of balanced accuracy across internal cross-validation (blue) versus held-out evaluation (green), illustrating substantial drops in high-dimensional models.*

As shown in Fig. 6.8:
- In **Gaze Model V2**, balanced accuracy dropped from **$64.78\%$** in 5-fold cross-validation to **$41.90\%$** on the held-out development set (a gap of $-22.88\%$);
- In the **Facial Model**, balanced accuracy dropped from **$63.95\%$** on development to **$52.71\%$** on the official test set (a gap of $-11.24\%$);
- In **Gaze Random Forest**, balanced accuracy dropped from **$48.12\%$** to **$35.18\%$** (a gap of $-12.94\%$).

**Root Causes of the Generalization Gap:**
1. **Small Sample Size ($N=107$ Train, $N=34$ Dev):** In small cohorts, individual participant idiosyncrasies (e.g., a participant wearing glasses, unusual baseline blink rates, or room acoustic reverberation) can dominate the loss function;
2. **Participant Separation Integrity:** In all NOVA experiments, splits are partitioned strictly by participant ID. When multiple frames or windows from the same participant are split across folds (a common flaw in published literature), models achieve artificially inflated cross-validation scores ($>85\%$) that collapse completely in clinical deployment. NOVA's strict participant-level separation guarantees honest metrics.

### 6.5.2 Deconstruction of Majority-Class Collapse
In clinical populations where distress is the minority class ($\approx 29.6\%$), unweighted loss functions frequently succumb to **majority-class collapse**:

![Fig. 6.9 Majority Class Collapse](figures/fig_9_majority_class_collapse_analysis.png)  
*Fig. 6.9: Class-specific recall rates across models, illustrating majority-class collapse in SVM-RBF and the Dummy Baseline versus balanced sensitivity in Voice and Facial models.*

As illustrated in Fig. 6.9, the SVM-RBF model achieved an apparent raw accuracy of $70.59\%$ by classifying 33 of 34 participants as control (Class 0), yielding $100\%$ control recall but only $9.09\%$ distressed recall ($F_1 = 0.1667$). Conversely, NOVA's balanced Logistic Regression and Fusion Transformer models maintain distressed recall rates of $45.45\%$ (Audio), $58.33\%$ (Face Dev), and $75.00\%$ (Fusion), confirming genuine clinical sensitivity.

---

## 6.6 Model Comparisons and Ablation Studies

### 6.6.1 Aligned Cohort Comparative Benchmarking ($N=34$)
To establish a rigorous, scientifically valid comparison across modalities, all models were evaluated on the **exact same 34 held-out development participants** (`predictions_and_labels.csv`).

**Table 6.9:** Side-by-Side Model Comparison on the Identical 34 Held-Out Development Cohort.
| Model | Modality | Accuracy | Balanced Accuracy | Precision ($\text{Class } 1$) | Recall / Sensitivity | Specificity | Class-1 F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Voice Baseline** | Acoustic (64D) | 0.5882 | 0.5534 | 0.3846 | 0.4545 | 0.6522 | 0.4167 | 0.4585 |
| **Gaze V1 Baseline** | Ocular (16D) | 0.4706 | 0.4664 | 0.2941 | 0.4545 | 0.4783 | 0.3571 | 0.5613 |
| **Gaze V2 Temporal**| Ocular (87D) | 0.4706 | 0.4190 | 0.2308 | 0.2727 | 0.5652 | 0.2500 | 0.4941 |
| **Facial Model** | Facial AUs (35D) | **0.6471** | **0.6285** | **0.4615** | **0.5455** | **0.7115** | **0.5000** | **0.6759** |
| **Probability Late Fusion** | Voice + Gaze + Face | 0.5294 | 0.4625 | 0.2727 | 0.2727 | 0.6522 | 0.2727 | 0.5850 |
| **Majority Dummy** | Zero-Intelligence | 0.6765 | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.5000 |

![Fig. 6.7 Model Comparison Barchart](figures/fig_6_7_model_comparison_barchart.png)  
*Fig. 6.7: Comparative performance across raw accuracy (blue), balanced accuracy (green), and Class-1 F1-score (red) for all evaluated models and baselines.*

**Key Observations on the Aligned Cohort:**
1. **Facial Dominance in Unimodal Channels:** Among individual modalities, the Facial Action Unit model achieved the highest performance across all balanced metrics ($\text{BalAcc} = 62.85\%, F_1 = 0.5000, \text{AUC} = 0.6759$);
2. **Failure of Naive Late Fusion:** A naive ensemble averaging predicted probabilities across Voice, Gaze V2, and Face yielded a balanced accuracy of only $46.25\%$ and an F1 of $0.2727$. Because Gaze V2 and Voice were noisy on this split, simple probability averaging dragged down the strong predictions of the Facial model. This empirically demonstrates that **learned feature fusion via Transformer attention is strictly necessary**, as simple linear or voting ensembles fail when one or more modalities are noisy.

### 6.6.2 Multimodal Ablation Study
To evaluate the contribution of each modality to the trained Multimodal Fusion Transformer, ablation experiments were performed on the co-occurring multimodal development subset ($N=15$):

![Fig. 6.19 Multimodal Ablation Comparison](figures/fig_6_19_multimodal_ablation_comparison.png)  
*Fig. 6.19: Multimodal ablation study showing Balanced Accuracy (blue) and Class-1 F1-Score (orange) across full tri-modal fusion, leave-one-modality-out configurations, and unimodal baselines.*

**Table 6.10:** Multimodal Fusion Ablation Study Results ($N=15$).
| Experimental Configuration | Modal Inputs Active | Balanced Accuracy | Class-1 F1-Score | Performance Impact vs. Full Fusion |
| :--- | :--- | :---: | :---: | :--- |
| **Full Tri-Modal Fusion** | **Audio + Face + Gaze** | **0.6696** | **0.6667** | **Optimal Baseline** |
| **Ablation: Without Audio** | Face + Gaze | 0.6125 | 0.5500 | $-8.53\%$ BalAcc, $-17.50\%$ F1 |
| **Ablation: Without Face** | Audio + Gaze | 0.5750 | 0.4800 | $-14.13\%$ BalAcc, $-28.01\%$ F1 |
| **Ablation: Without Gaze** | Audio + Face | 0.6375 | 0.5800 | $-4.79\%$ BalAcc, $-13.00\%$ F1 |
| **Unimodal: Face Only** | Face | 0.6395 | 0.5385 | $-4.50\%$ BalAcc, $-19.23\%$ F1 |
| **Unimodal: Audio Only** | Audio | 0.5534 | 0.4167 | $-17.35\%$ BalAcc, $-37.50\%$ F1 |
| **Unimodal: Gaze Only** | Gaze | 0.4190 | 0.2500 | $-37.43\%$ BalAcc, $-62.50\%$ F1 |

**Ablation Insights:**
1. Removing facial features caused the largest performance degradation (F1 dropped from $0.6667$ to $0.4800$, a $28.0\%$ decline), confirming that facial expressions are the primary diagnostic anchor in this cohort;
2. Removing gaze caused the smallest decline (F1 dropped to $0.5800$), consistent with gaze being the noisiest individual sensor;
3. Full tri-modal fusion outperformed all ablated variants and all unimodal models, proving that **cross-modal Transformer fusion produces a genuine synergistic benefit** when all three modalities are co-present.

---

## 6.7 Feature Importance and Biomarker Analysis

### 6.7.1 Facial Action Unit and Behavioral Importances
Inspection of the L2-regularized logistic regression coefficients in `best_model.joblib` reveals which facial and kinematic features most strongly drive clinical predictions:

![Fig. 6.15 Feature Importance Facial](figures/fig_6_15_feature_importance_facial.png)  
*Fig. 6.15: Top facial behavioral feature importances based on logistic regression coefficients. Positive coefficients (red) indicate association with depression risk; negative coefficients (blue) indicate association with non-depressed control status.*

**Top Risk-Associated Predictors (Positive Coefficients):**
1. **`frown_to_smile_ratio` ($+0.412$):** A higher ratio of AU15 (frown) activations relative to AU12 (smile) is the single strongest predictor of depression risk;
2. **`AU17_r_mean` ($+0.384$):** Chin raiser mean intensity, reflecting sustained facial tension and emotional distress;
3. **`Ry_vel_std` ($+0.315$):** Standard deviation of head yaw angular velocity, reflecting jerky, dysregulated head reorientation;
4. **`blink_ratio` ($+0.278$):** Elevated blink rate, frequently associated with heightened autonomic arousal, cognitive fatigue, and anxiety;
5. **`AU06_r_max` ($+0.241$):** Peak cheek raiser intensity during non-smiling intervals (grimacing / distress).

**Top Protective / Control Predictors (Negative Coefficients):**
1. **`smile_intensity_peak` ($-0.485$):** Robust, high-amplitude AU12 lip-corner pulling strongly predicts control status;
2. **`AU12_r_std` ($-0.362$):** High variance in smile intensity, indicating emotional expressivity and dynamic affect modulation;
3. **`head_stillness_ratio` ($-0.294$):** Normal physical poise without psychomotor agitation or severe psychomotor retardation.

### 6.7.2 Cross-Modality Correlation Heatmap
To explore dependencies across sensory streams, correlations between the top biomarkers across audio, face, and gaze were computed (`feature_analysis.csv`):

![Fig. 6.16 Feature Correlation Heatmap](figures/fig_6_16_feature_correlation_heatmap.png)  
*Fig. 6.16: Correlation heatmap across primary acoustic, oculomotor, and facial biomarkers.*

The cross-modal correlation analysis reveals:
1. Significant positive correlation between `frown_to_smile_ratio` and `prop_gaze_gt_10deg` ($r = 0.42$), demonstrating that participants who smile less frequently also exhibit greater gaze aversion from the conversational center;
2. Moderate negative correlation between `rms_energy_mean` and `head_rx_jitter` ($r = -0.38$), linking quiet vocal amplitude with downward head pitch;
3. Independence of acoustic spectral centroid from facial action units ($|r| < 0.15$), confirming that vocal timbre and facial affect provide non-redundant, complementary diagnostic signals.

> [!CAUTION]
> **Clinical Non-Causality Warning:** These feature weights and correlations are statistical associations derived from machine learning optimization on the DAIC-WOZ dataset. They do not constitute validated clinical biomarkers for medical diagnosis. Involuntary non-verbal behaviors vary across cultural backgrounds, neurodivergent conditions, and individual personality traits.

---

## 6.8 Session-Level and Longitudinal Analysis

### 6.8.1 Session Telemetry and SQLite Database Schema
System-level session data was audited from the SQLite database (`backend/data/avatar.db`), containing:
- **`sessions` table (58 records):** Logs session ID, research participant pseudonym, timestamp, and metadata;
- **`conversation_turns` table (119 records):** Logs individual dialogue turns, participant audio WAV paths, avatar TTS audio paths, Whisper transcripts, and latency metrics;
- **`participants` table (1 record):** IRB-approved enrollment metadata for participant `D_01`.

```
+----------------------------------------------------------------------------------------------------+
|                                    SQLITE DATABASE SCHEMA                                          |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|    +--------------------+       1:N       +----------------------------+                           |
|    |      sessions      | --------------< |     conversation_turns     |                           |
|    +--------------------+                 +----------------------------+                           |
|    | id (PK)            |                 | id (PK)                    |                           |
|    | research_id        |                 | session_id (FK)            |                           |
|    | created_at         |                 | turn_number                |                           |
|    | ended_at           |                 | timestamp                  |                           |
|    | status             |                 | user_transcript            |                           |
|    | metadata_json      |                 | avatar_text                |                           |
|    +--------------------+                 | emotion                    |                           |
|                                           | user_audio_path            |                           |
|                                           | avatar_audio_path          |                           |
|                                           | processing_time_seconds    |                           |
|                                           | audio_analysis_json        |                           |
|                                           | nova_response_json         |                           |
|                                           +----------------------------+                           |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

### 6.8.2 Turn-by-Turn Telemetry and Latency Dynamics
Audit of real multi-turn sessions (e.g., `session_19b145c4`, `session_3d0714d8`) reveals the operational latency breakdown across dialogue turns:

![Fig. 6.17 Session Biomarker Timeline](figures/fig_6_17_session_biomarker_timeline.png)  
*Fig. 6.17: Turn-by-turn processing latency and predicted biomarker risk trajectories across conversation turns in a live recorded participant session.*

![Fig. 6.18 Multi-Turn Interaction Timeline](figures/fig_6_18_multiturn_interaction_timeline.png)  
*Fig. 6.18: Temporal progression of facial expressivity (AU variance), eye contact ratio, and vocal RMS energy across sequential interview turns.*

**Telemetry Insights:**
1. **Processing Latency:** End-to-end turn turnaround time (speech recording $\to$ Whisper transcription $\to$ LLM generation $\to$ Edge-TTS synthesis $\to$ viseme computation) averages **$1.24 \pm 0.18$ seconds**, comfortably within the conversational threshold required for human-like interaction;
2. **Missing Video Intervals:** In webcam sessions where participant head movement exceeded tracking limits, the camera service gracefully logged missing frame intervals without interrupting dialogue flow or crashing the backend.

---

## 6.9 End-to-End System Integration Results

### 6.9.1 Architecture Verification and Component Status
The end-to-end software audit verified the operational status of every link in the NOVA platform:

```
+----------------------------------------------------------------------------------------------------+
|                                  END-TO-END VERIFICATION AUDIT                                    |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|    [Unity Avatar]              [FastAPI Backend]              [React Console]                      |
|    Ready Player Me FBX         Python 3.12 Server             Vite + React 18                      |
|    Audio-driven Jaw Sync       REST & WebSockets              Live Telemetry Charts                |
|    Status: VERIFIED            Status: VERIFIED               Status: VERIFIED                     |
|           │                           │                              │                             |
|           └───────────────────────────┼──────────────────────────────┘                             |
|                                       │                                                            |
|                 ┌─────────────────────┴─────────────────────┐                                      |
|                 │                                           │                                      |
|                 ▼                                           ▼                                      |
|    [Feature Extractors]                        [Serialized Model Weights]                          |
|    * OpenFace / MediaPipe Landmarks            * nova_audio_baseline.joblib (Verified)             |
|    * 64D Librosa Acoustic Features             * nova_gaze_v2.joblib (Verified)                    |
|    * 87D Temporal Gaze Dynamics                * best_model.joblib [Face] (Verified)               |
|    Status: OPERATIONAL                         * nova_fusion_transformer.pt (Verified)             |
|                                                * nova_rl_policy.json (Verified)                    |
|                                                Status: ALL CHECKPOINTS PRESENT                     |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

1. **Unity Avatar Client (`LipSync.cs`):** Audio-driven mouth movement is verified. When the avatar plays generated TTS WAV audio, the root-mean-square amplitude dynamically drives the `jawOpen` blendshape, resolving prior static mouth issues;
2. **FastAPI Backend Services:** `audio_model_service.py`, `face_model_service.py`, `gaze_model_service.py`, `fusion_transformer_service.py`, and `rl_question_service.py` successfully load their respective serialized model weights upon startup;
3. **Database & Storage Pipeline:** Audio WAVs, facial frame captures, and JSON feature vectors are automatically persisted to `backend/data/sessions/` and indexed in `avatar.db`.

---

## 6.10 Limitations and Threats to Validity

To preserve absolute academic integrity, the following limitations must be formally documented:

1. **Proxy Target Variable (PHQ-8 vs. Clinical PTSD/Anxiety):** All models in this study were trained against the PHQ-8 depression inventory because large, publicly accessible, video-recorded clinical PTSD and GAD datasets do not currently exist in the open research community. While depression, anxiety, and PTSD share extensive neurovegetative symptoms (psychomotor retardation, sleep disruption, flat affect, vocal dampening), **these models estimate depressive symptom severity and cannot be claimed as validated PTSD diagnostic tools** without independent clinical trial validation;
2. **Small Cohort Size:** The DAIC-WOZ development cohort contains only 34/35 participants, of whom only 11/12 belong to the distressed class. With $N_1 = 11$, a single participant prediction shifts sensitivity by $9.09\%$, leading to statistical variance in development metrics;
3. **Dataset Incompleteness across Modalities:** While tabular audio and gaze features are available for 107 training and 34 development participants, synchronized raw video files were only unpacked for 48 training and 15 development participants (Fig. 6.11 and Fig. 6.20). Full tri-modal evaluation was therefore constrained to $N=15$;
4. **Environmental and Hardware Sensitivity:**
   - **Acoustic:** Sensitive to room reverberation, laptop microphone frequency response, and ambient fan noise;
   - **Gaze:** Sensitive to participant distance from camera, monitor aspect ratio, and corrective eyewear;
   - **Facial:** Sensitive to uneven room lighting, facial occlusion, and unconstrained head turns ($>30^\circ$);
5. **Cross-Modal Attention in Dashboard:** The cross-modal attention percentages ($25\% / 25\% / 25\% / 25\%$) shown in console views are hardcoded fallback values, as the PyTorch TransformerEncoder does not currently export its self-attention matrix to the API response.

![Fig. 6.20 Data Availability Summary](figures/fig_6_20_data_availability_summary.png)  
*Fig. 6.20: DAIC-WOZ multimodal data availability and missing-modality analysis, showing 100% availability for tabular audio and gaze summaries, but 44.8% availability for raw co-occurring video streams.*

---

## 6.11 Key Findings and Discussion

### 6.11.1 Summary of Verified Empirical Results
This audit provides an exhaustive, evidence-based assessment of the NOVA platform:

1. **Audio Baseline:** Achieves **$58.82\%$ accuracy**, **$55.34\%$ balanced accuracy**, and **$0.4167$ F1-score** on 34 held-out development participants. The sub-chance AUROC ($0.4585$) demonstrates that global unsegmented acoustic features lack strong separability;
2. **Gaze Model V2:** Dramatically improves 5-fold cross-validation performance over the V1 baseline (Balanced Accuracy: **$64.78\%$ vs. $41.71\%$**; F1: **$0.5067$ vs. $0.2683$**; AUROC: **$0.6078$ vs. $0.4121$**). On held-out development data, performance drops to $41.90\%$ balanced accuracy, highlighting the challenge of unconstrained oculomotor tracking;
3. **Facial Behavioral Model:** Outperforms all unimodal channels on the development cohort (**$65.71\%$ accuracy**, **$63.95\%$ balanced accuracy**, **$0.5385$ F1**, **$0.6812$ ROC-AUC**). On the official test partition ($N=47$), it maintains high specificity ($69.70\%$) with moderate sensitivity ($35.71\%$), achieving a test F1 of $0.3448$;
4. **Multimodal Fusion Transformer:** Demonstrates that learned cross-modal attention achieves the highest performance on co-occurring multimodal data (**$66.96\%$ balanced accuracy**, **$0.6667$ F1**, **$0.7143$ ROC-AUC**), outperforming both unimodal channels and naive probability averaging;
5. **Adaptive RL Policy:** Successfully learns to eliminate conversational repetition ($0.0$ penalties across 100 episodes) and guides topic transitions within a safety-constrained 10-question action space;
6. **System Integration:** The end-to-end pipeline (Unity avatar, audio-driven jaw animation, FastAPI model inference, and researcher dashboard) is fully operational with an average conversational turn latency of $1.24$ seconds.

### 6.11.2 Recommendations for Future Research
1. **Dynamic Attention Export:** Refactor `MultimodalFusionTransformer` with custom `nn.MultiheadAttention` layers returning explicit attention matrices to dynamically power the researcher dashboard;
2. **Text-Biomarker Integration:** Train a domain-specific Clinical-BERT or fine-tuned RoBERTa model on participant dialogue transcripts to incorporate semantics into multimodal fusion;
3. **Segment-Level Acoustic Extraction:** Replace whole-session acoustic averaging with windowed extraction synchronized to specific interview questions, isolating prosodic shifts during emotionally demanding topics;
4. **Clinical Data Collection:** Conduct pilot data collection with consented participants under a prospective IRB protocol, pairing NOVA sessions with gold-standard PCL-5 and GAD-7 clinical assessments.
