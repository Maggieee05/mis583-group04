# Jigsaw 多標籤有害留言分類

使用 BERT-LoRA，比較 baseline、two_pass、class_bce、rdrop、sample、label、label_no_conf、label_no_class 共八種方法。

## 實驗狀態

隨附的原始 Notebook 保存了 8 種方法 × 3 個 seed，共 24/24 組模型檢查及正式測試完成的輸出，也包含平均值、標準差與錯誤案例。這些是原始執行紀錄；本次打包未連線核對 Google Drive，也未重新進行訓練。

**結果 CSV 尚需從 Drive 下載後加入 `results/summary_3seeds/`。模型權重與原始資料不包含在此專案。**

## 檔案

- `Jigsaw_Final.ipynb`：整理後的 Colab 流程，訓練、調參、測試開關預設 False。
- `records/Jigsaw_Final_executed.ipynb`：原始 Notebook，保留原有輸出及除錯歷程，供檢視結果。請使用整理版執行。
- `train.py`、`losses.py`：訓練與損失函數。
- `run_experiments.py`：批次訓練、完成結果沿用與 dry-run。
- `evaluate.py`：載入既有模型，以固定的驗證集門檻進行測試。
- `summarize_results.py`：逐次、逐標籤及跨 seed 統計。
- `analyze_errors.py`：匯出誤判與漏判案例。
- `final_utils.py`：資料、指標與來源核對工具。
- `check_losses.py`、`check_final_tools.py`：損失函數及合成資料檢查。
- `requirements.txt`：Python 相依套件。

## 資料及共同設定

資料使用 Jigsaw Toxic Comment Classification Challenge 的 `train.csv`、`test.csv`、`test_labels.csv`。請自行由官方資料來源取得，放入 `data/`；沿用原模型時必須使用相同原始 CSV，程式會核對 SHA256。

六個標籤：toxic、severe_toxic、obscene、threat、insult、identity_hate。

- 訓練樣本：10,000；epochs：3。
- 訓練 seeds：42、123、456；資料切分 seed：42。
- max_length：256；microbatch：4；gradient accumulation：8；learning rate：0.0001。
- 本次選定設定為 lambda_max=1、gamma=1；不代表已搜尋到最佳參數。
- 固定基礎模型 commit 以各 run 的 `config.json` 中 `resolved_model_revision` 為準。

## 在 Colab 沿用既有結果

1. 開啟 `Jigsaw_Final.ipynb`，掛載自己的 Google Drive。
2. 檢查第 1 節 `ORIGINAL_ROOT`、`FINAL_ROOT`、`DATA_STORE`，以及第 14 節的 seed 42 模型路徑。這些預設對應原作者 Drive，其他人須自行修改。
3. 執行程式建立、套件安裝及檢查；若環境要求重啟，重啟後重新執行設定與程式建立。
4. 已有完整模型者保持訓練開關 False，執行第 14 節核對模型。
5. 需要正式測試時開啟第 15 節 RUN_TEST；已有符合檔案指紋的評估會沿用。
6. 第 16 節彙整測試結果，第 17 節匯出錯誤案例。

這份 Notebook 依賴既有 Drive 模型，並非在空白 Drive 上直接按全部執行即可重現的範例。首次訓練請使用下列命令列方式。

## 首次訓練與評估

建議在具相容 NVIDIA GPU 的 Python 環境執行。Colab 的 PyTorch 沿用預裝 GPU 版本。套件安裝與模型下載需要網路。

```bash
python -m pip install -r requirements.txt
python check_losses.py
python check_final_tools.py
```

先將下列 `YOUR_BASE_MODEL_COMMIT` 替換成固定的基礎模型 commit；重現原結果時請使用原模型 config 中記錄的 commit。

```bash
python run_experiments.py --data data --out-root runs --methods baseline two_pass class_bce rdrop sample label label_no_conf label_no_class --seeds 42 123 456 --revision YOUR_BASE_MODEL_COMMIT --max-train 10000 --epochs 3 --split-seed 42 --batch-size 4 --accumulation 8 --max-length 256 --lr 0.0001 --lambda-max 1 --gamma 1 --dry-run
```

確認計畫後移除 `--dry-run` 才會開始訓練。此命令不包含超參數搜尋。訓練不支援 epoch 中斷續訓；遇到未完成的同名 run 會停止，需保留紀錄後使用新的輸出位置。

參數選定後，對每個選定 run 執行：

```bash
python evaluate.py --run runs/YOUR_RUN_FOLDER --data data --split test --check-only
python evaluate.py --run runs/YOUR_RUN_FOLDER --data data --split test
python analyze_errors.py --run runs/YOUR_RUN_FOLDER --data data --split test --limit 5
```

僅彙整選定的 24 個 run，避免把調參或重複實驗放入同一張表。將下面範例的 `RUN_A RUN_B RUN_C` 換成所有選定 run 路徑：

```bash
python summarize_results.py --roots RUN_A RUN_B RUN_C --out results/summary_3seeds --epochs 3 --max-train 10000 --seeds 42 123 456
```

`presentation_3seeds.csv` 及 `test_3seeds.csv` 由 Notebook 第 16 節另外產生，單獨執行 summarize_results.py 不會產生這兩個檔案。

## 結果檔下載位置

Google Drive：`我的雲端硬碟/深度期末/Jigsaw_B/final_10k/summary_3seeds/`。

至少下載 `per_run.csv`、`per_label.csv`、`mean_std.csv`、`presentation_3seeds.csv`，放到本專案的 `results/summary_3seeds/`。若有 `test_3seeds.csv`、`cohorts.json` 也一併保留。

## 評估解讀

測試資料按 ID 合併，排除任一標籤為 -1 的列。門檻只在驗證集選定，測試時保持不變。驗證集調門檻後的 F1 使用了同一份驗證資料，不能視為獨立測試結果。三個 seed 的標準差使用樣本標準差；不等於統計顯著性證明。

推論時間包含 tokenization、資料傳輸與推論；訓練時間包含每輪驗證。錯誤案例按信心選出，不能用來估計隨機樣本的錯誤率。

## 驗證與授權

本次打包保留最新 Notebook 內嵌的 Python 程式，未改動訓練邏輯。整理版已做語法、開關及內嵌程式一致性檢查；未重新下載模型或進行 GPU 端到端測試。

尚未指定程式碼授權條款；如需開放他人使用，請由作者選定適用的 LICENSE。資料與基礎模型依各自授權條款使用。
