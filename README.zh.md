# 揮或放：揮棒決策模型與訓練網站

對每一球分別估計「揮」與「放」的預期得分，差距就是這個決定的價值。

## 開始使用

需要 Python 3.11 以上。在 VS Code 打開這個資料夾，開啟終端機，依序執行：

先用 `cd` 進到這個資料夾（輸入 `cd` 加一個空格，再把資料夾拖進終端機，按 Enter），然後建立環境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows 的第一行改用 `python`，第二行改用 `.venv\Scripts\activate`。接著依序執行：

```bash
python run.py demo
python run.py fetch
python run.py build
```

- `demo`：用模擬資料確認環境沒問題
- `fetch`：下載 2024–2026 Statcast，中斷可重跑
- `build`：用真實資料訓練、驗證、更新網站檔案

看網站：執行下面這行，再用瀏覽器打開 http://localhost:8000 。網站預設英文，右上角可切換中文。

```bash
python -m http.server --directory web
```

Mac 若出現 XGBoost 缺少 `libomp` 的錯誤，執行 `brew install libomp`。
想先快速試跑，可以加 `--seasons 2025 2026 --quick`。

`web/` 是純靜態網站，整個資料夾放上 Vercel 即可（Root Directory 選 `web`，不需要 build 指令）。

## 演算法

- **放的價值** = P(好球) × 多一個好球的價值 + P(壞球) × 多一個壞球的價值
- **揮的價值** = P(揮空) × 多一個好球的價值 + P(界外) × 界外後的價值 + P(界內) × 預期 xwOBA
- 所有價值都減去投球前該球數的平均 wOBA，再除以 1.2 換成得分。兩好球後的界外，球數不變。
- 三個 XGBoost 模型分別估計：被判好球、揮棒結果（三類）、界內球的 xwOBA。
- 特徵：進壘點（左打鏡射）、依打者身高校正的高度、球數、球速、位移、球種、左右對戰。

**打者調整**：聯盟模型不知道打者是誰。用三折交叉配適算出每位打者的殘差，再以經驗貝氏收縮：
`delta = S / (I + 1/τ²)`，S 是殘差總和，I 是資訊量，τ² 用動差法估計。樣本越少，越靠近聯盟平均。
先估打者整體，再估打者 × 球種群 × 好球帶內外。

**驗證**：用較早的季訓練、最新一季測試，不隨機切分。結果在 `output/report.md`。正式版再用全部資料重新訓練。

## 檔案

| 檔案 | 內容 |
|---|---|
| `run.py` | 指令入口與整個流程 |
| `swingdecision/fetch.py` | 下載 Statcast |
| `swingdecision/data.py` | 清理、特徵、球數價值、揮與放的公式 |
| `swingdecision/models.py` | XGBoost 模型與交叉配適。想換神經網路就改這裡 |
| `swingdecision/hitters.py` | 經驗貝氏打者調整 |
| `swingdecision/validate.py` | 驗證報告與排行 |
| `swingdecision/simulate.py` | 已知標準答案的模擬資料 |
| `swingdecision/export.py` | 壓成網站用的檔案 |
| `web/` | 網站 |

測試：`python -m pytest`

## 限制

1. **選擇偏誤**：揮棒結果只在打者決定揮的球上觀察得到，而打者通常挑看得清楚的球揮。模型可能高估「平常會放掉的球」揮下去的結果，好球帶外特別要小心。
2. **沒有壘包與出局數**：比較的是平均情境。滿壘或一三壘有人時，答案可能不同。
3. **球數價值不是純粹的因果效果**：打到 3-0 的打者本來就偏強，投手也偏不穩。
4. **好球帶在這三季變了兩次**：2025 年裁判評分變嚴，2026 年改用 ABS。所有資料已換算成 2026 年的定義，好球判決只從最新一季學。
5. **網站使用該球種的平均球速與位移**，沒有用每一球自己的數值。排行則使用每一球的實際數值。
6. **測驗的飛行軌跡是簡化版**，適合練好球帶判斷與球數策略，沒有證據顯示能直接提升場上的選球。
7. 觸身球、觸擊、故意四壞不列入。
