# IMDb 二元情緒分類

IMDb_Experiments.ipynb 為提供的原始 Notebook，保留程式與輸出，未改動訓練邏輯。

## 資料與設定

使用 stanfordnlp/imdb 電影評論資料集。模型為 BERT-base-uncased + LoRA，分類為正向／負向。原始訓練集分為 22,500 筆訓練池與 2,500 筆驗證集，測試集為 25,000 筆。

| 訓練條件 | 正向 | 負向 | 合計 |
|---|---:|---:|---:|
| 完整平衡池 | 11,250 | 11,250 | 22,500 |
| 1:1 | 5,000 | 5,000 | 10,000 |
| 約 5:1 | 8,333 | 1,667 | 10,000 |
| 約 10:1 | 9,091 | 909 | 10,000 |

比較 Standard LoRA、Class-weighted CE、Two-pass、R-Drop、Proposed，以及移除類別／信心權重的消融與補強實驗。10:1 主要方法使用 seeds 42、123、456；不是每個條件都執行三個 seed。

訓練設定為 3 epochs、max_length=256、learning rate=1e-4、有效 batch size=32。個別方法的 microbatch、lambda 及排程依 Notebook 實驗表設定。主要評估指標為 Accuracy、Macro-F1、Negative-F1、Positive-F1，另有驗證 ROC-AUC、門檻診斷、權重診斷與錯誤分析。

## 使用方式

在 Google Colab 開啟 Notebook、選擇 GPU，確認第 1 節 PROJECT_PATH。原始預設為 /content/drive/MyDrive/MIS583/IMDb。

原始 Notebook 第 7 節會直接呼叫訓練，第 8 節會執行測試，第 9 節部分分析會載入模型。閱讀成果時檢視保存的輸出即可，請依需要選擇儲存格執行。原 Notebook 說明已有舊模型者可跳過 7.1–7.3，因為新舊資料夾命名不同，不能全部自動辨識。

本目錄 requirements.txt 依原始安裝與匯入列出相依套件，未固定版本，也未驗證最新套件相容性。根目錄 requirements.txt 屬於 Jigsaw，兩部分建議使用各自的 Colab 執行階段。本次未重新執行 GPU 訓練或測試。

## 結果下載位置

Google Drive：我的雲端硬碟/MIS583/IMDb/。可下載既有檔案到 results/imdb/：

- imdb_test_results.csv
- imdb_test_results_all_seeds.csv
- imdb_10to1_seed_mean_std.csv
- imdb_10to1_extra_test_results.csv
- imdb_10to1_val_diagnostics.csv
- imdb_10to1_val_error_summary.csv

以上雲端 CSV 與模型權重未隨本次新增 IMDb 檔案一併提供；實際存在與完成情況以 Drive 為準。

## 限制

Proposed 是否改善須依實際結果討論。驗證集調門檻後的分數僅作診斷，不能視為獨立測試結果。第 9.1 節在 seed 42 comparison CSV 缺少時使用程式中登錄的報告 Table 3 數值，需保留來源說明。原程式未固定基礎模型 revision 與完整套件版本，重現環境可能與原實驗不同。
