# 類別與信心加權一致性學習：IMDb 與 Jigsaw 文字分類實驗

本期末專題探討文字分類中的類別不平衡問題，使用 BERT 搭配 LoRA 進行模型訓練，比較一般監督學習、類別加權與 R-Drop 等方法，並研究結合 Class Weight、Confidence Weight 與 Symmetric KL Divergence 的一致性正則化方法。

專題包含 IMDb 電影評論二元情緒分類，以及 Jigsaw 有害留言多標籤分類。透過不同資料比例、權重設計、消融與跨 seed 比較，觀察分類效果，並分析方法未改善時的可能原因。效果是否改善以實際測試結果為準。

## 實驗內容

| 項目 | IMDb | Jigsaw |
|---|---|---|
| 任務 | 電影評論正向／負向分類 | 六種有害留言標籤，可同時成立 |
| 模型 | BERT-base-uncased + LoRA | BERT-base-uncased + LoRA |
| 訓練資料 | 完整平衡池及 1:1、5:1、10:1 子集 | 10,000 筆 |
| 比較方法 | Standard、Class-weighted、Two-pass、R-Drop、Proposed 與消融 | Baseline、Two-pass、Class BCE、R-Drop、Sample、Label 與消融 |
| 多 seed | 10:1 主要比較使用 42、123、456 | 八種方法使用 42、123、456 |
| 指標 | Accuracy、Macro-F1、各類別 F1 | Macro-F1、Micro-F1、Mean ROC-AUC、逐標籤指標 |

二元分類與多標籤分類使用不同的監督損失與 KL 實作，兩部分指標各自解讀。

## 檔案與執行方式

- **IMDb**：[Notebook](imdb/IMDb_Experiments.ipynb)、[資料與執行說明](imdb/README.md)、[相依套件](imdb/requirements.txt)。保留原始輸出；部分儲存格會直接開始訓練或推論，執行前請閱讀說明。
- **Jigsaw**：[整理版 Notebook](Jigsaw_Final.ipynb)、[完整說明](Jigsaw_README.md)。根目錄 Python 程式與 requirements.txt 屬於 Jigsaw，整理版訓練與測試開關預設關閉。
- **結果**：Jigsaw CSV 放在 results/summary_3seeds/；IMDb CSV 放在 results/imdb/。各資料夾說明提供 Drive 下載位置。

建議兩部分使用各自的 Google Colab 執行階段，依各自說明安裝套件及修改 Google Drive 路徑。模型權重、原始資料與私人憑證未包含在本專案。本次新增 IMDb Notebook 保留原始程式與輸出，未重新進行 GPU 實驗。

## 分析與限制

本專題除了比較整體分類指標，也分析少數類別表現、移除 class/confidence weight 的消融、跨 seed 變動及誤判／漏判案例。IMDb 另檢查一致性損失強度、有效權重與驗證決策門檻。

Jigsaw 原始 Notebook 保存了 24/24 組模型檢查與正式測試完成訊息；IMDb Notebook 保存各條件的訓練、測試與診斷輸出。各實驗的實際完成範圍與數值以原始輸出及結果檔為準，未直接連線核對 Drive 實體檔案。

三個 seed 的標準差不代表統計顯著性證明。驗證集選參數或門檻後的分數不能當成獨立測試表現。資料及基礎模型依各自授權使用，專案尚未指定程式碼 LICENSE。
