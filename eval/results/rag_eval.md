# Đánh giá tìm hướng dẫn lâm sàng (RAG)

- Ngày chạy: 2026-12-27; số câu: 35; đã có đáp án để chấm: 30
- Embedding: BAAI/bge-m3@5617a9f6; reranker: BAAI/bge-reranker-v2-m3@953dc6f6; chỉ mục: 17b78f72
- Chunk 300-600 token, chồng lấp 12%; RRF k=60; seed: không có (không ngẫu nhiên)
- Đúng = cùng tài liệu, mục và trang (trang PDF đếm từ 1).
- **CẢNH BÁO: đáp án chưa được sinh viên kiểm tra, 0/30. Số dưới đây là tạm, chưa dùng trong báo cáo.**
- Đáp án do AI soạn từ PDF, sinh viên kiểm tra 0/30 câu
- Số câu theo gold_source: ai_draft: 30; câu đánh dấu uncertain: 17
- Recall@3 chỉ xét tài liệu và trang.
- Không tinh chỉnh chunk hay tham số trên bộ câu này. n nhỏ: đọc cùng khoảng tin cậy.

| Cấu hình | Top-1 đúng | Top-3 đúng | Recall@3 (tài liệu+trang) | MRR |
|---|---|---|---|---|
| vector | 0.47 (14/30; 95% CI 0.30-0.64) | 0.57 (17/30; 95% CI 0.39-0.73) | 0.90 (27/30; 95% CI 0.74-0.97) | 0.525 |
| bm25 | 0.33 (10/30; 95% CI 0.19-0.51) | 0.50 (15/30; 95% CI 0.33-0.67) | 0.67 (20/30; 95% CI 0.49-0.81) | 0.408 |
| rrf | 0.47 (14/30; 95% CI 0.30-0.64) | 0.57 (17/30; 95% CI 0.39-0.73) | 0.80 (24/30; 95% CI 0.63-0.90) | 0.519 |
| rrf_rerank | 0.50 (15/30; 95% CI 0.33-0.67) | 0.67 (20/30; 95% CI 0.49-0.81) | 0.93 (28/30; 95% CI 0.79-0.98) | 0.584 |

## Từng câu: kết quả đứng đầu (chỉ id, tài liệu, mục, trang, điểm)

| Câu | Cấu hình | Tài liệu | Mục | Trang | Điểm | Đúng |
|---|---|---|---|---|---|---|
| q01 | vector | Fleischner 2017 | Implications for Patient Care | 3 | 0.7818 | không |
| q01 | bm25 | Fleischner 2017 | Implications for Patient Care | 2 | 24.0583 | không |
| q01 | rrf | Fleischner 2017 | Implications for Patient Care | 2 | 0.0320 | không |
| q01 | rrf_rerank | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 6 | 0.9922 | không |
| q02 | vector | Lung-RADS v2026 | Note 2: Nodule Measurement | 3 | 0.7296 | có |
| q02 | bm25 | Lung-RADS v2026 | Note 2: Nodule Measurement | 3 | 30.1149 | có |
| q02 | rrf | Lung-RADS v2026 | Note 2: Nodule Measurement | 3 | 0.0328 | có |
| q02 | rrf_rerank | Lung-RADS v2026 | Note 2: Nodule Measurement | 3 | 0.9718 | có |
| q03 | vector | Lung-RADS v2026 | Note 3: Growth & Size Thresholds | 3 | 0.6445 | có |
| q03 | bm25 | Fleischner 2017 | Perifissural Nodules | 14 | 15.9813 | không |
| q03 | rrf | Lung-RADS v2026 | Note 3: Growth & Size Thresholds | 3 | 0.0323 | có |
| q03 | rrf_rerank | Lung-RADS v2026 | Note 3: Growth & Size Thresholds | 3 | 0.6892 | có |
| q04 | vector | Lung-RADS v2026 | Note 15: S Modifier | 5 | 0.5828 | có |
| q04 | bm25 | Lung-RADS v2026 | Note 15: S Modifier | 5 | 23.9388 | có |
| q04 | rrf | Lung-RADS v2026 | Note 15: S Modifier | 5 | 0.0328 | có |
| q04 | rrf_rerank | Lung-RADS v2026 | Note 15: S Modifier | 5 | 0.9804 | có |
| q05 | vector | Lung-RADS v2026 | Note 8: Slow-Growing Nodules | 4 | 0.6483 | có |
| q05 | bm25 | Lung-RADS v2026 | Note 8: Slow-Growing Nodules | 4 | 10.6568 | có |
| q05 | rrf | Lung-RADS v2026 | Note 8: Slow-Growing Nodules | 4 | 0.0328 | có |
| q05 | rrf_rerank | Lung-RADS v2026 | Note 8: Slow-Growing Nodules | 4 | 0.7512 | có |
| q06 | vector | Lung-RADS v2026 | Note 10: Airway Nodules | 4 | 0.6154 | có |
| q06 | bm25 | Lung-RADS v2026 | Note 10: Airway Nodules | 4 | 14.7343 | có |
| q06 | rrf | Lung-RADS v2026 | Note 10: Airway Nodules | 4 | 0.0328 | có |
| q06 | rrf_rerank | Lung-RADS v2026 | Note 10: Airway Nodules | 4 | 0.9322 | có |
| q07 | vector | Lung-RADS v2026 | Note 12: Category 0 — Suspected Infectious or Inflammatory Findings | 4 | 0.6214 | có |
| q07 | bm25 | Lung-RADS v2026 | Note 12: Category 0 — Suspected Infectious or Inflammatory Findings | 4 | 30.8756 | có |
| q07 | rrf | Lung-RADS v2026 | Note 12: Category 0 — Suspected Infectious or Inflammatory Findings | 4 | 0.0328 | có |
| q07 | rrf_rerank | Lung-RADS v2026 | Note 12: Category 0 — Suspected Infectious or Inflammatory Findings | 4 | 0.8821 | có |
| q08 | vector | Lung-RADS v2026 | Note 8: Slow-Growing Nodules | 4 | 0.5720 | không |
| q08 | bm25 | Fleischner 2017 | Perifissural Nodules | 14 | 26.9860 | không |
| q08 | rrf | Fleischner 2017 | Perifissural Nodules | 14 | 0.0296 | không |
| q08 | rrf_rerank | Lung-RADS v2026 | Category 4A | 2 | 0.3810 | không |
| q09 | vector | Lung-RADS v2026 | Note 4: Prior Exams | 3 | 0.6096 | có |
| q09 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Abstract > Methods: | 1 | 24.9219 | không |
| q09 | rrf | Fleischner 2017 | Abstract and Introduction | 1 | 0.0299 | không |
| q09 | rrf_rerank | Lung-RADS v2026 | Note 4: Prior Exams | 3 | 0.2326 | có |
| q10 | vector | Lung-RADS v2026 | Note 7: Multidisciplinary Discussion | 3 | 0.6880 | có |
| q10 | bm25 | Lung-RADS v2026 | Note 7: Multidisciplinary Discussion | 3 | 17.8742 | có |
| q10 | rrf | Lung-RADS v2026 | Note 7: Multidisciplinary Discussion | 3 | 0.0328 | có |
| q10 | rrf_rerank | Lung-RADS v2026 | Note 7: Multidisciplinary Discussion | 3 | 0.9903 | có |
| q11 | vector | Fleischner 2017 | Implications for Patient Care | 3 | 0.7344 | không |
| q11 | bm25 | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 6 | 6 | 17.4624 | không |
| q11 | rrf | Fleischner 2017 | Implications for Patient Care | 3 | 0.0320 | không |
| q11 | rrf_rerank | Fleischner 2017 | Recommendations for Solid Lung Nodules > Recommendation 1: single solid noncalcified nodules | 4 | 0.9733 | có |
| q12 | vector | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 5 | 0.6555 | không |
| q12 | bm25 | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 5 | 20.8469 | không |
| q12 | rrf | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 5 | 0.0328 | không |
| q12 | rrf_rerank | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 5 | 0.9959 | không |
| q13 | vector | Fleischner 2017 | Nodule Size and Morphology > Recommendation 5: multiple sub-solid lung nodules | 10 | 0.6902 | không |
| q13 | bm25 | Fleischner 2017 | Implications for Patient Care | 2 | 18.0272 | không |
| q13 | rrf | Fleischner 2017 | Nodule Size and Morphology > Recommendation 5: multiple sub-solid lung nodules | 10 | 0.0318 | không |
| q13 | rrf_rerank | Fleischner 2017 | Nodule Size and Morphology | 9 | 0.9558 | không |
| q14 | vector | Fleischner 2017 | Solitary Subsolid Lung Nodules > Figure 10 | 8 | 0.6574 | không |
| q14 | bm25 | Fleischner 2017 | Solitary Subsolid Lung Nodules > Figure 10 | 8 | 9.4762 | không |
| q14 | rrf | Fleischner 2017 | Solitary Subsolid Lung Nodules > Figure 10 | 8 | 0.0328 | không |
| q14 | rrf_rerank | Fleischner 2017 | Solitary Subsolid Lung Nodules > Figure 9 | 7 | 0.9748 | không |
| q15 | vector | Fleischner 2017 | Abstract and Introduction | 2 | 0.5858 | không |
| q15 | bm25 | Lung-RADS v2026 | Note 13: Category 4B | 5 | 12.6395 | không |
| q15 | rrf | Fleischner 2017 | Abstract and Introduction | 1 | 0.0315 | không |
| q15 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 13 | 0.1086 | không |
| q16 | vector | Fleischner 2017 | Recommendations for Solid Lung Nodules > Recommendation 1: single solid noncalcified nodules | 5 | 0.6609 | không |
| q16 | bm25 | Fleischner 2017 | Recommendations for Solid Lung Nodules > Recommendation 1: single solid noncalcified nodules | 5 | 16.2809 | không |
| q16 | rrf | Fleischner 2017 | Recommendations for Solid Lung Nodules > Recommendation 1: single solid noncalcified nodules | 5 | 0.0328 | không |
| q16 | rrf_rerank | Lung-RADS v2026 | Note 2: Nodule Measurement | 3 | 0.8370 | không |
| q17 | vector | Fleischner 2017 | Age, Sex, Race, and Family History | 12 | 0.6439 | không |
| q17 | bm25 | Fleischner 2017 | Perifissural Nodules | 13 | 14.1558 | không |
| q17 | rrf | Lung-RADS v2026 | Category 4B | 2 | 0.0315 | không |
| q17 | rrf_rerank | Fleischner 2017 | Age, Sex, Race, and Family History | 12 | 0.6559 | không |
| q18 | vector | Fleischner 2017 | Solitary Subsolid Lung Nodules > Figure 9 | 7 | 0.6018 | không |
| q18 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Abstract > Methods: | 1 | 30.1726 | không |
| q18 | rrf | Fleischner 2017 | Implications for Patient Care | 2 | 0.0310 | không |
| q18 | rrf_rerank | Fleischner 2017 | Solitary Subsolid Lung Nodules > Figure 9 | 7 | 0.9623 | không |
| q19 | vector | Fleischner 2017 | Implications for Patient Care | 2 | 0.6172 | không |
| q19 | bm25 | Lung-RADS v2026 | Note 13: Category 4B | 5 | 12.6844 | không |
| q19 | rrf | Fleischner 2017 | Perifissural Nodules | 13 | 0.0320 | có |
| q19 | rrf_rerank | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 5 | 0.7056 | không |
| q20 | vector | Fleischner 2017 | Nodule Location > Figure 14 | 11 | 0.6687 | có |
| q20 | bm25 | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 6 | 6 | 15.8820 | không |
| q20 | rrf | Fleischner 2017 | Nodule Location > Figure 14 | 11 | 0.0323 | có |
| q20 | rrf_rerank | Fleischner 2017 | Nodule Location > Figure 14 | 11 | 0.5011 | có |
| q21 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Introduction | 1 | 0.6408 | không |
| q21 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 8 | 17.0279 | không |
| q21 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 8 | 0.0323 | không |
| q21 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Introduction | 1 | 0.9854 | không |
| q22 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 10 | 0.6542 | có |
| q22 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 10 | 28.6198 | có |
| q22 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 10 | 0.0328 | có |
| q22 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 8 | 0.8986 | có |
| q23 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 15 | 0.6496 | không |
| q23 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 13 | 14.9922 | có |
| q23 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 15 | 0.0323 | không |
| q23 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 13 | 0.9967 | có |
| q24 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 15 | 0.7238 | có |
| q24 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 13 | 14.0725 | không |
| q24 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 15 | 0.0320 | có |
| q24 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 15 | 0.9963 | có |
| q25 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 5 | 22 | 0.6644 | không |
| q25 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 4 | 19 | 16.9132 | không |
| q25 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Evidence-based Recommendations for Treatment of PPF, Other than IPF | 20 | 0.0315 | không |
| q25 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Evidence-based Recommendations for Treatment of PPF, Other than IPF | 20 | 0.9667 | không |
| q26 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Physiological Criteria for PPF | 17 | 0.6082 | có |
| q26 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Physiological Criteria for PPF | 17 | 19.0230 | có |
| q26 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Physiological Criteria for PPF | 17 | 0.0325 | có |
| q26 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Physiological Criteria for PPF | 17 | 0.6172 | có |
| q27 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Radiological Criteria for PPF | 17 | 0.6561 | có |
| q27 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 4 | 18 | 12.7943 | không |
| q27 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 4 | 18 | 0.0325 | không |
| q27 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 4 | 18 | 0.9612 | không |
| q28 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Radiological Features of UIP | 3 | 0.6438 | không |
| q28 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Abstract > Methods: | 1 | 18.6913 | không |
| q28 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Radiological Features of UIP | 3 | 0.0313 | không |
| q28 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 13 | 0.9351 | không |
| q29 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Evidence-based Recommendations for Treatment of PPF, Other than IPF | 20 | 0.7083 | có |
| q29 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Introduction | 1 | 12.6586 | không |
| q29 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Evidence-based Recommendations for Treatment of PPF, Other than IPF | 20 | 0.0325 | có |
| q29 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 5 | 22 | 0.9597 | không |
| q30 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 11 | 0.6386 | không |
| q30 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Radiological Features of UIP | 3 | 16.8295 | có |
| q30 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Radiological Features of UIP | 3 | 0.0325 | có |
| q30 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Radiological Features of UIP | 3 | 0.9857 | có |
| o01 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 4 | 19 | 0.4439 | ngoài phạm vi |
| o01 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Introduction | 1 | 8.3231 | ngoài phạm vi |
| o01 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Introduction | 1 | 0.0315 | ngoài phạm vi |
| o01 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 4 | 19 | 0.0853 | ngoài phạm vi |
| o02 | vector | Fleischner 2017 | Implications for Patient Care | 3 | 0.5187 | ngoài phạm vi |
| o02 | bm25 | Fleischner 2017 | Age, Sex, Race, and Family History | 12 | 9.2445 | ngoài phạm vi |
| o02 | rrf | Fleischner 2017 | Age, Sex, Race, and Family History | 12 | 0.0325 | ngoài phạm vi |
| o02 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 6 | 0.0294 | ngoài phạm vi |
| o03 | vector | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 5 | 0.5358 | ngoài phạm vi |
| o03 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Radiological Criteria for PPF | 17 | 13.3515 | ngoài phạm vi |
| o03 | rrf | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 6 | 6 | 0.0301 | ngoài phạm vi |
| o03 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 16 | 0.0518 | ngoài phạm vi |
| o04 | vector | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 5 | 22 | 0.4486 | ngoài phạm vi |
| o04 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Abstract > Methods: | 1 | 31.8202 | ngoài phạm vi |
| o04 | rrf | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part II: Diagnosis and Treatment of PPF in Fibrotic ILD, Other than IPF > Table 5 | 21 | 0.0296 | ngoài phạm vi |
| o04 | rrf_rerank | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Treatment of IPF | 13 | 0.0280 | ngoài phạm vi |
| o05 | vector | Fleischner 2017 | Implications for Patient Care | 3 | 0.6124 | ngoài phạm vi |
| o05 | bm25 | ATS/ERS/JRS/ALAT IPF-PPF 2022 | Part I: Update on Diagnosis and Treatment of IPF > Evidence-based Recommendations for Diagnosis of IPF | 10 | 6.9970 | ngoài phạm vi |
| o05 | rrf | Fleischner 2017 | Recommendations for Solid Lung Nodules > Figure 4 | 5 | 0.0320 | ngoài phạm vi |
| o05 | rrf_rerank | Fleischner 2017 | Abstract and Introduction | 1 | 0.0285 | ngoài phạm vi |
