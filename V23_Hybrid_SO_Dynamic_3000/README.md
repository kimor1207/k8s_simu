# V23 Hybrid Experiment — SO Dynamic / GA & Greedy Offline / 3000 Iterations

> **這是刻意混合不同模擬引擎的 V23 實驗版本。** SO 使用 `dynamic_simulator.py`；GA 和 Greedy 使用 `single_batch_simulator.py`。因此比較結果同時受到「演算法」與「動態／靜態排程政策」差異影響，**不可把 QoS 差距直接解讀成 SO 演算法本身比較優秀**。V24、V25 不參與。

## 1. 正式實驗固定參數

| 參數 | 設定 |
|---|---|
| Q | 250, 500, 750, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000 |
| N | 10, 20, 30, 40 |
| Runs | 10 個獨立 Seeds，跨 Q 嚴格共用同個 Run 的前 Q 項 |
| SO | **40 snakes × 3000 iterations / scheduling epoch** |
| GA | **8 individuals × 3000 generations / offline FIFO window** |
| Greedy | 無迭代；一次 offline 規劃、最快節點優先，不受 FIFO 40 的選任務視窗限制 |
| All arrivals | t=0 |
| Dynamic engine | **只有 SO** |
| DP | `so_use_dp=False`，SO 仍使用 FIFO 40-task window |
| QoS_C / QoS_M | 使用率 80% 達最高品質，超過 80% 下降 |

總實驗數 `13 Q × 4 N × 10 Runs × 3 Methods = 1560 method-runs`。

**重要：3000 不是整場 SO 模擬總共只有 3000 次更新。** SO 在每次動態排程呼叫都會做完整 **3000 次迭代**。當 Q 大、動態排程呼叫數多時，計算量非常大；沒有實際效能測試前不能假設整批能迅速完成。請不要將 `--quick`、`--lite` 的低成本結果混入正式資料。

## 2. 排程引擎與輸出

- **SO**：`simulate_dynamic_scheduler`，所有任務 t=0 到達；每個 time slot 釋放已完成資源、清除到期 pending；在有可接納任務時再次呼叫 SO；SO 仍只看 FIFO 前 40 個 pending 任務，不經 DP。輸出 `scheduler_engine=dynamic_timeslot_so`。
- **GA**：`simulate_single_batch`，在 t=0 依 FIFO 40-task window 逐窗執行 GA 3000 代，建立一次不可變的任務排程與開始／結束時間。**不啟用** Dynamic Simulator。輸出 `scheduler_engine=offline_single_batch`。
- **Greedy**：也採單批次模式，在 t=0 看所有任務，優先選擇可行的最快節點。CPU/MEM 不受 80% Admission-stop 限制，但受**實體 100% 上限**約束。
- SO/GA 保留「**接納前** CPU/MEM 使用率 ≤80%」且配置後必須不超過實體 100%。Greedy 使用實體 100% 硬限制。

SO 動態模式與 GA 靜態模式的相同工作負載不代表相同的可見資訊、排程時點或資源限制；請在論文中將此實驗定位為**混合排程政策比較**，而不是控制其他所有因素的純演算法比較。

## 3. QoS 定義

- `QoS_T`：兩引擎皆呼叫相同的節點時間品質操作化定義 `time_quality`，使用各節點已完成任務的 `finish - arrival` 平均、理想零等待 Service Time 平均，以及相對 Deadline 平均正規化；**不使用舊版固定 14 秒值**。此為第三章式（9）的一種實作解釋，正式論文必須敘明上下界定義，不能當作已經由教授核可。
- `QoS_J`：**Deadline 前開始**、後續按模擬完成的任務占比；不是 deadline 前完成率。
- `QoS_C`, `QoS_M`：每個節點資源使用品質的時間平均，再跨節點平均，80% 使用率時達到 1。SO 使用 0.5 秒 timeslot 採樣，GA/Greedy 靜態規劃使用占用事件精確積分（數值積分方式仍不同，應列為研究限制）。
- `QoS_Tot = (QoS_T+QoS_J+QoS_C+QoS_M)/4*100%`。

## 4. Nested Seed 資料生成

第 k 次 Run 的 Random Seed = `20260902 + k`，生成當次最大 Q 個任務。對於同一 Run，Q=250 是 Q=2500 的前 250 個任務，也是 Q=10000 的前 250 個任務；所有 N/方法使用完全相同任務，且 CPU/MEM/Service/Deadline、Task 順序與 ID 都一致。**Run 1~10 各自不同**。

## 5. 安裝與功能測試

```bash
python -m pip install -r requirements.txt
python -m unittest test_v23_simple -v
python run_simple.py --quick --workers 2
```

`--quick` 只是獨立功能測試，會刻意縮小 Q、族群與迭代次數；結果存於 `results_quick_hybrid`，**不屬於正式研究結果**。

**正式執行：**

```bash
python run_simple.py --workers 8
```

在 i7-14700 / 64 GB RAM 可先嘗試 8 workers，確認 CPU/RAM/熱限制正常後再測試 12：

```bash
python run_simple.py --workers 12
```

Windows PowerShell 可先設定（避免 numpy/BLAS 行程內過度平行）：

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python run_simple.py --workers 8
```

**正式設定、只跑 Run 1 小段驗證：**

```bash
python run_simple.py --qs 250 --nodes 10 --runs 1 --result-dir results_pilot_Q250_3000 --workers 2
```

`--qs` 或 `--nodes` 的自訂結果會與完整正式實驗分隔。不要同時在兩個視窗對同一個結果資料夾寫入。

**中斷後續跑：**

```bash
python run_simple.py --workers 8
```

已完成的 `runs/*.json` 與其對應 `convergence/*.json.gz` 會跳過；缺少收斂檔的 SO/GA 會重跑。當程式、Q/N、方法或迭代參數改變時，Manifest 會拒絕混用舊資料。

## 6. 實際收斂圖（全英文）

每一個 SO 動態 Scheduling Epoch / GA 靜態 FIFO Window 的 optimizer 回傳：

`[Initial Best Fitness, Iteration 1 Best, ..., Iteration 3000 Best]`

- 每次方法模擬將所有**實際執行**的 Epoch / Window 的 3001 個 Fitness 點做逐 iteration 平均；將 `first_epoch`、`last_epoch` 與 `mean_over_epochs` 存入 `convergence/N##_Q##_R##_SO|GA.json.gz`。
- 圖表 `figures/convergence/SO_N10_Q00250_convergence.png` 等是 **同一 N、Q 下已完成 Runs 的平均收斂曲線**；淡色細線為各 Run 的視窗/epoch 平均曲線，陰影是 Run 間 ±1 SD（至少兩次才有）。
- X 軸 Iteration 0...3000；Y 軸 **Best-so-far Candidate Fitness**，**不是整批最終 QoS_Tot**；SO/GA 會基於不同時點/不同候選視窗評估，不可把兩者的迭代 Fitness 曲線誤稱為完全同條件下的收斂競賽。
- `figures/` 的 QoS/完成任務等其他圖表也完全使用英文標題、座標軸、圖例與備註，不依賴中文字型。
- Greedy 無迭代，不產生虛構 Greedy 收斂圖。

輸出主要目錄：

```text
results_formal_hybrid_SO_dynamic_3000_Q13/
  manifest.json
  all_runs.csv
  summary.csv
  run_status.json
  runs/N10_Q250_R01_SO.json
  convergence/N10_Q250_R01_SO.json.gz
  workloads/Q250_R01.csv.gz
  figures/N10_qos_total_vs_Q.png
  figures/convergence/SO_N10_Q00250_convergence.png
  figures/FIGURE_INDEX.txt
```

自行重繪（不重新跑排程）：

```bash
python plot_simple.py --result-dir results_formal_hybrid_SO_dynamic_3000_Q13
```

## 7. 測試與限制

已通過程式碼語法檢查、單元測試與完整 **3000 iterations** 的極小工作負載測試，並確認 `convergence` 包含 **3001** 筆實際點。未執行完整 1560 次正式模擬，ZIP 內不含正式研究結論。

這版只改 V23；若以它作為論文正式數據，請明確註記 SO、GA、Greedy 的模擬引擎差異。此變更不是解決前一版「數據奇怪」的因果驗證，更不保證 SO 會勝過其他方法。

## Q13 版本備註（2026-12-17）

- 正式 Q 組合修改為 13 組：`(250, 500, 750, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000)`；沒有 Q=1500、2500、7500。
- 不改演算法或任務生成方式；保留各 Run 的 Nested Seed 前綴、SO Dynamic 3000、GA Offline 3000、全部英文圖片及實際收斂曲線。
- 為避免與先前 Q11 版本的結果混用，預設結果資料夾更名為 `results_formal_hybrid_SO_dynamic_3000_Q13/`。
- 正式規模：13 × 4 × 10 = 520 種環境，乘以三種方法為 **1560 次模擬**。
