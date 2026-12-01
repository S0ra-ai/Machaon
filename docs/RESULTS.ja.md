# 実測結果

すべての実行はクリーンな clone から 1 コマンドで再現でき、データセットは記録されたハッシュを持ちます。以下が完全な記録です。

## R1 · GPT-2 124M · 事実を移す

```bash
HF_ENDPOINT=https://hf-mirror.com python examples/gpt2_rome.py
```

| | |
|---|---|
| モデル | `gpt2`（124.4M パラメータ、12 層） |
| 編集 | `transformer.h.8.mlp.c_proj.weight` |
| 手法 | 8 つの保護 key に対する零空間投影付き rank-one |
| value 求解 | **768 次元 value ベクトル**上の 250 Adam ステップ（モデル重みは不変） |
| 相対 delta | **0.0153** |
| 求解後 p(target) | 0.9968 |

| 指標 | 値 | gate | |
|---|---|---|---|
| `rewrite_acc` | 1.00 | ≥ 0.99 | pass |
| `paraphrase_acc` | **1.00**（6/6） | ≥ 0.50 | pass |
| `kl_p95` | 0.00061 | ≤ 0.50 | pass |
| `kl_max` | 0.00086 | ≤ 0.50 | pass |
| `ppl_ratio` | 1.0008 | ≤ 1.05 | pass |

6 つの言い換えはすべて base model が**もともと** " Paris" と答える prompt です。そうでなければこの数値は何も測っていません。

## R10 · Apple Silicon CPU vs MPS {#r10-apple-silicon-cpu-vs-mps}

同じチェックポイント、同じ事実、同じポリシーで、デバイスだけを変えます:

```bash
for device in cpu mps; do
  /usr/bin/time -l python3 -m machaon.cli teach \
    --model models/Qwen2.5-0.5B-Instruct \
    --say "The capital of Portugal is -> Lisbon" \
    --no-save --device "$device" --json > "teach-$device.json"
done
```

2026-12-01、Apple M5、macOS、Python 3.9、torch 2.8.0、
Qwen2.5-0.5B-Instruct（bf16）で測定。

| device | wall | edit phase | peak RSS | layer | rel. Δ | margin |
|---|---|---|---|---|---|---|
| CPU | 17.25 s | 14.84 s | 1.57 GiB | 19 | 0.0070 | 0.500 |
| MPS | **6.04 s** | **3.31 s** | **762 MiB** | 19 | 0.0105 | 0.500 |

両方とも target、margin、budget、panel、KL を通過します。MPS は end-to-end で
**2.9 倍**、編集フェーズで **4.5 倍**高速で、ピーク RSS は CPU の **47%** です。
選ばれる有効な delta は異なる（0.0070 vs 0.0105）ため、MPS は CPU とビット単位で
一致しません。一定なのは求解経路ではなく受け入れ契約です。

## R11 · Qwen2.5-0.5B · int4 検証 {#r11-qwen05b-int4}

```bash
machaon check --model models/Qwen2.5-0.5B-Instruct \
  --say "The capital of Spain is -> Lisbon" \
  --quantize int4 --device cpu --min-margin 0.25
```

2026-12-01、Apple M5、CPU、torch 2.8.0、optimum-quanto 0.2.7、
ninja 1.13.0 で測定。

| 指標 | 値 | ゲート | |
|---|---|---|---|
| `accuracy` | 0.000 | == 1.0 | 失敗 |
| `margin` | -1.633 | ≥ 0.25 | 失敗 |

int4 の読み込みは最後まで動きましたが、この 0.5B チェックポイントでは答えが
量子化後に残りませんでした。同じチェックポイントは bf16/float32 では Lisbon と
答えます。int4 はメモリ削減の道具であり、無料の精度ではありません。展開前に
量子化後のバイトで `machaon check` を実行してください。

## R2 · 2 モデル、公開ベンチマーク

同じプロトコル、同じ 8 編集、同じ評価器。Target injection：データセットから実体 token を選び、モデルがそれを出すよう編集し、元の質問と人手の言い換えを測ります。

| モデル | 層 | 平均 rel.Δ | rewrite | rephrase（513） | WikiText-2 | MMLU |
|---|---|---|---|---|---|---|
| GPT-2 124M | 8 / 12 | 0.0135 | 0.500 | 0.259 | 1.066 | 0.220 → 0.220（n=100） |
| Qwen2.5-0.5B | 20 / 24 | 0.0133 | 0.375 | 0.275 | 1.030 | 0.440 → 0.440（n=50） |

### 2 つの工学的発見

| 発見 | 測定 |
|---|---|
| macOS CPU の bf16 backward | 4.66 秒/step |
| 同モデル float32 backward | **0.18 秒/step** |
| Qwen 層 12、1 編集 | rel. Δ 0.150 |
| Qwen 層 20、同編集 | rel. Δ **0.0043** |

## R3 · Qwen2.5-1.5B

R2 と同プロトコル、100 ステップ求解、float32。

| 指標 | 値 |
|---|---|
| パラメータ | 1,543.7M（28 層） |
| 平均相対 delta | **0.0065** |
| rewrite | 0.500 |
| rephrase | 0.273（513） |
| WikiText-2 パープレキシティ | **1.005** |
| MMLU（n=50） | 0.400 → 0.400 |

ファイルレベル書き込み：338 tensor、2.9 GB、2.3 秒、1 tensor だけ変更、残りはバイト一致（`examples/file_edit.py`）。

## R4 · Qwen2.5-3B

同プロトコル、80 ステップ、float32、シャードチェックポイント（2 ファイル）。

| 指標 | 値 |
|---|---|
| パラメータ | 3,085.9M（36 層） |
| 平均相対 delta | **0.0052** |
| rewrite | 0.625 |
| rephrase | 0.230（457） |
| WikiText-2 パープレキシティ | **1.002** |
| MMLU（n=30） | 0.500 → 0.500 |

単一モデルコピーのピーク RSS 11.7 GB。単一モデル benchmark パスが 32 GB マシンに収まる理由です。

## R5 · 1.5B の長文

同じ編集、5 prompt の 80 token greedy 生成、未編集モデルで採点。

| 指標 | 値 |
|---|---|
| baseline 4-gram 反復 | 0.097 |
| 編集後 4-gram 反復 | 0.196 |
| 反復 delta | **+0.099**（gate ≤ 0.10） |
| NLL ratio | 0.938 |
| 空生成 | 0.0 |

3 ゲートすべて通過：反復 delta +0.099 対 0.10、NLL ratio 0.938、空生成なし。

## R6 · Qwen2.5-7B、int8 評価

| 指標 | 値 |
|---|---|
| パラメータ | 7,615.6M（28 層） |
| ロード | `optimum-quanto` で int8、`lm_head` は bf16 |
| 編集層 | 26 / 28、層 27 と一緒に密行列化 |
| 平均相対 delta | **0.0043** |
| rewrite | **1.000**（3/3） |
| rephrase | **0.929**（39/42） |
| WikiText-2 パープレキシティ | **1.007** |
| MMLU（n=8） | 0.375 → 0.375 |
| ピーク RSS | 10.2 GB |

局所ウィンドウが勾配パスを手頃にします：編集層以降を密行列化し、残りは int8。rel.Δ は 0.050 から 0.0043、パープレキシティは 1.260 から 1.007 に下がります。

## R7 · 3B solver スイープ

| 設定 | 後続ブロック | rel.Δ | rewrite | rephrase | WikiText-2 |
|---|---|---|---|---|---|
| 層 26、lr 0.02、80 ステップ | 10 | 0.0052 | 0.625 | 0.230 | 1.002 |
| 層 26、lr 0.05、30 ステップ | 10 | 0.0079 | 0.500 | 0.236 | 1.002 |
| 層 32、lr 0.05、30 ステップ | 4 | 0.0068 | 0.625 | 0.312 | 1.009 |
| 層 34、lr 0.05、30 ステップ | 2 | 0.0072 | 0.625 | 0.327 | 1.009 |

深さは汎化を助け、出力に近づくほど rephrase は 0.230 から 0.327 に上がります。

**同ターゲット数の 3B/7B 比較は容量の結論を修正します。** 7B と完全に同じ設定（3 ターゲット、各 15 言い換え、30 ステップ、lr 0.05）：

| モデル | rel.Δ | rewrite | rephrase | WikiText-2 |
|---|---|---|---|---|
| Qwen2.5-3B | 0.0082 | **1.000** | **0.857**（36/42） | 1.0068 |
| Qwen2.5-7B | 0.0043 | **1.000** | **0.929**（39/42） | 1.0070 |

0.625 は 8 ターゲットサンプルの値です。同サンプル数では 3B は rephrase で 7 点劣り、編集あたり約 2 倍の相対 delta を使います。

## R8 · Llama-3.1-8B

| 構成 | rel.Δ | rewrite | rephrase | WikiText-2 | ピーク |
|---|---|---|---|---|---|
| int8、層 31/32 | 0.0072 | 1.000 | 0.500 | 1.284 | 10.2 GB |
| int4、層 30/32 | 0.0138 | 0.500 | 0.500 | 1.031 | 8.6 GB |

各 2 編集。**int8** は 1 つの密ブロックで 10.2 GB、rewrite 1.000。**int4** は 2 つの密ブロックで 8.6 GB、パープレキシティ 1.031。

## R9 · 等予算 LoRA baseline {#r9-equal-budget-lora-baseline}

同じ層（20/24）、同じ 3 prompt、同じターゲット、同じ 30 ステップ。Qwen2.5-0.5B、float32。

| 手法 | rewrite | rephrase | WikiText-2 | MMLU（n=8） |
|---|---|---|---|---|
| rank-1、30 ステップ | 1.000 | 0.976 | **1.044** | 0.500 → 0.625 |
| LoRA rank 8、30 ステップ | 1.000 | **1.000** | **1.441** | 0.500 → **0.250** |

LoRA は表現力が高く、留保言い換えを 1.000 にします。一方 46,080 の無制約パラメータを使い、44% のパープレキシティと 25 点の MMLU 低下を招きます。rank-one 編集は保護 key に投影され予算で制限されるため、10 分の 1 の損傷でほぼ同じ有効性に達します。

## 工学記録

| 問題 | 修正 |
|---|---|
| `transformers.Conv1D` が `(in, out)` で保存し、数学層は `(out, in)` を仮定 | `HFModel.read/write` が方向を正規化 |
| GPT-2 tokenizer に pad token がない | `encode` が手動 padding と mask を返す |
| padded batch が pad 位置を採点 | logits と NLL が最後の**実** token を選ぶ |
| 言い換えが元事実を一度も予測しない | 言い換え集合を base model で先にフィルタ |
