# Persona 消融對照 — pipeline 若無法 access persona

**實驗**:將每題的 `attention_min` 與 `grade_num` 設為 None(等同 pipeline 完全看不到 student persona),重跑 32 題初賽檢索,與現行 `初賽_檢索結果.jsonl` 的 top-1 逐題比對。

**設定**:凍結語料 `corpus/assets.jsonl`(257 部),`bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`,`HF_HUB_OFFLINE=1`,GPU。腳本:`scratchpad/ablation_no_persona.py`(未改動 repo 內任何檔案)。

## 結果總覽

- **相同:27/32** top-1 影片完全一致(遮蔽 persona 不改變結果)。
- **不同:5/32**,全部源於同一機制:persona 的 attention span 透過 Stage 3 時長懲罰改變長短影片的相對名次。遮蔽後 `duration_fit` 對所有候選回傳常數 0.5、懲罰變定值,排序改由 cross-encoder 相關度決定。

> 註:persona 影響**方向**是偏好**較長**影片(有 persona 時),而非更短——因為這些題目 cross-encoder 最相關的候選較短,attention 約束抬升了較長但相關度略低的候選。persona 對本 baseline 的貢獻溫和且偶發(≈16%),且純為時長取捨,與教學內容適配無關。

---

## 不同的 5 題(詳細)

### 第 10 題　[Physics]　Core Concept: Energy Conservation in a Closed System
- attention span(原 persona):**20 分**
- **有 persona(現行 top-1)**:[How to Solve a Conservation of Linear Momentum Problem - Simple Example](https://www.youtube.com/watch?v=QJtyCp7dbdo)　長度 308s　相關度 0.535
- **無 persona(消融 top-1)**:[Conservation of Energy Animation - Physics](https://www.youtube.com/watch?v=rYpVikbWk4U)　長度 116s　相關度 0.589　(reranker_logit 0.358, dense 0.75)

### 第 12 題　[Physics]　Dimensional Analysis and Fermi Estimation in Physical Systems
- attention span(原 persona):**20 分**
- **有 persona(現行 top-1)**:[Dimensional Analysis](https://www.youtube.com/watch?v=oM_R2MiEumg)　長度 1718s　相關度 0.333
- **無 persona(消融 top-1)**:[Dimensional Analysis - in physics](https://www.youtube.com/watch?v=c_ZUnEUlTbM)　長度 390s　相關度 0.349　(reranker_logit -0.621, dense 0.703)

### 第 27 題　[Biology]　Speciation
- attention span(原 persona):**20 分**
- **有 persona(現行 top-1)**:[A4.1 Evolution and Speciation [IB Biology SL/HL]](https://www.youtube.com/watch?v=lxVWFERge-I)　長度 623s　相關度 0.221
- **無 persona(消融 top-1)**:[Formation of New Species by Speciation | Evolution | Biology | FuseSchool](https://www.youtube.com/watch?v=HPQF9BQnw2A)　長度 208s　相關度 0.293　(reranker_logit -0.88, dense 0.758)

### 第 30 題　[Biology]　Human Digestive System
- attention span(原 persona):**20 分**
- **有 persona(現行 top-1)**:[Human Digestive System| Middle School Science | Khan Academy](https://www.youtube.com/watch?v=2uL4b1yMhm8)　長度 492s　相關度 0.292
- **無 persona(消融 top-1)**:[Small intestine and food absorption | Physiology | Biology | FuseSchool](https://www.youtube.com/watch?v=cEh2Qip0-E4)　長度 209s　相關度 0.359　(reranker_logit -0.581, dense 0.781)

### 第 43 題　[Mathematics]　Conceptual Understanding of Quadratic Properties in Daily Life
- attention span(原 persona):**12 分**
- **有 persona(現行 top-1)**:[110-22a Quadratic applications](https://www.youtube.com/watch?v=OC8EobJHRbI)　長度 967s　相關度 0.044
- **無 persona(消融 top-1)**:[5 - Applications and Extra Stuff - Quadratic Equations](https://www.youtube.com/watch?v=BjbyqgUEbAE)　長度 155s　相關度 0.057　(reranker_logit -2.798, dense 0.696)

---

## 相同的 27 題

| 題 | 科目 | 主題 | top-1(兩種設定一致) | 長度 | 相關度 |
|---|---|---|---|---|---|
| 9 | Physics | Core Concept: Energy Conserv | Conservation of energy | Wikipedia audio art | 1639s | 0.527 |
| 11 | Physics | Dimensional Analysis and Fer | 1st application of Dimensional analysis | Un ⚠️ | 704s | 0.345 |
| 13 | Physics | Photoelectric Effect | Photoelectric effect and wave theory of ligh | 386s | 0.605 |
| 14 | Physics | Photoelectric Effect | Photoelectric effect and wave theory of ligh | 386s | 0.647 |
| 15 | Physics | Centripetal Force | Is centripetal force a new type of force? |  | 223s | 0.796 |
| 16 | Physics | Centripetal Force | Centripetal Force Equation | 157s | 0.556 |
| 25 | Biology | Plant Anatomy | Plant Parts and Functions ⚠️ | 992s | 0.278 |
| 26 | Biology | Plant Anatomy | Plant Parts and Functions | 992s | 0.544 |
| 28 | Biology | Speciation | Speciation (with example) | Heredity & Evolu ⚠️ | 846s | 0.066 |
| 29 | Biology | Human Digestive System | Human Digestive System| Middle School Scienc | 492s | 0.822 |
| 31 | Biology | Blood Glucose Homeostasis | Principle of Homeostasis | Animal Physiology | 485s | 0.918 |
| 32 | Biology | Blood Glucose Homeostasis | Human homeostasis: part 1 - Negative feedbac | 1033s | 0.92 |
| 41 | Mathematics | Multi-scenario Applications  | Engineering Understanding the Pythagoras The ⚠️ | 468s | 0.002 |
| 42 | Mathematics | Multi-scenario Applications  | Engineering Understanding the Pythagoras The ⚠️ | 468s | 0.002 |
| 44 | Mathematics | Multi-domain Optimization us | 110-22a Quadratic applications ⚠️ | 967s | 0.137 |
| 45 | Mathematics | Unit Circle | Trigonometry Lecture 6 - Graphing the Sine a | 834s | 0.96 |
| 46 | Mathematics | Unit Circle | Trigonometry Lecture 6 - Graphing the Sine a | 834s | 0.927 |
| 47 | Mathematics | Taylor Series | The Taylor Series Approximation | 999s | 0.959 |
| 48 | Mathematics | Taylor Series | Approximating Exponentials using Taylor Poly | 836s | 0.903 |
| 57 | Computer Science | Various Methods to Make a Co | Artificial Intelligence is Changing EVERYTHI | 1026s | 0.679 |
| 58 | Computer Science | Various Methods to Make a Co | Artificial Intelligence is Changing EVERYTHI | 1026s | 0.679 |
| 59 | Computer Science | Differences in the processes | Regression 6: Model Evaluation ⚠️ | 330s | 0.157 |
| 60 | Computer Science | Differences in the processes | Regression 1: Introduction to Regression ⚠️ | 331s | 0.035 |
| 61 | Computer Science | From learning with examples  | Machine Learning, Deep Learning, and Neural  ⚠️ | 858s | 0.399 |
| 62 | Computer Science | From learning with examples  | Machine Learning, Deep Learning, and Neural  ⚠️ | 858s | 0.399 |
| 63 | Computer Science | RAG vs. Fine-Tuning | RAG Optimization: A Practical Overview for I | 1301s | 0.974 |
| 64 | Computer Science | RAG vs. Fine-Tuning | RAG Optimization: A Practical Overview for I | 1301s | 0.959 |
