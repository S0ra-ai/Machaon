# CLI

```bash
python -m machaon <command>
```

終了コードは契約の一部で、CI ステップとして直接使えます：

| 終了コード | 意味 |
|---|---|
| 0 | 成功 / gate 通過 |
| 1 | gate が編集を拒否、または検証失敗 |
| 2 | 入力形式エラー、ファイル欠損、未対応チェックポイント |

## `first`

ゼロからの最短経路です。`--model` が存在しない場合、`machaon fetch` と同じ
エンドポイントフォールバックとヘッダー検証でスターター（既定は
SmolLM2-135M）を取得し、チェックポイントを開いて 1 つの事実を教え、受け入れ
られた編集を保存します。

```bash
machaon first
machaon first --say "フランスの首都は -> ベルリン"
machaon first --model ./models/Qwen2.5-0.5B --out ./models/qwen-first
machaon first --program-out ./first.machaon
```

任意の実モデルランタイムが無い場合、`first` は何もダウンロードする前に失敗し、
インストールコマンド（`pip install "machaon[hf]"`）を案内します。
中断されたダウンロードは tokenizer を読み込む前に検出され、
「rerun machaon fetch to resume it」と表示します。
既定の事実は "The Eiffel Tower is in the city of -> Rome"、既定の出力は
`<model>-machaon` です。`--no-save` はメモリ内だけに保持し、`--json` は完全な
結果を出力します。適用済み/既知なら 0、ローカルチェックで拒否なら 1、
入力またはモデルエラーなら 2 で終了します。`--program-out PATH` は実行前に
対応するプログラムを書き出します。相対パスは生成ファイル基準で、モデルが無い場合だけ
`fetch` を含みます。`--program-name` はタイトル、`--program-force` は既存ファイルの
置換です。成功時には完全な `program-new` コマンドも表示します。
このコマンドは作業ディレクトリからの相対パス（`./models/...`）を使うため、
生成されるプログラムは共有しやすいままです。
保存後、`first` は書き出したチェックポイントを再読み込みして事実を再確認します。
summary と `verified:` 行が `PASS`/`FAIL` を示し、保存後に答えられない場合は
`verification_failed` で終了コード 1 になります。答えは再現しても余量が
ポリシー未満なら `margin_failed` で終了コード 1 です。`--no-verify-saved` で
2 回目の読み込みを省略できます。

## `check`

保存済みチェックポイントを再読み込みし、重みを変更せずに 1 組の prompt/answer
だけを再検証します。回答の前後スペース両方を試し、モデルの next-token 予測に
一致する版を報告します。目標 token が再現し、目標 logit 余量が既定の 0.25
ポリシーを満たすときだけ終了コード 0 です。

```bash
machaon check --model ./models/qwen-first \
  --say "The Eiffel Tower is in the city of -> Rome"
machaon check --model ./models/qwen-first \
  --prompt "The Eiffel Tower is in the city of" --answer Rome --json
machaon check --model ./models/qwen-many/final --facts facts.txt
```

既定の `--dtype auto` は保存時の dtype を読みます。`--quantize` には
`--dtype auto` が必要です。量子化推論は初回に小さな C++ 拡張をビルドします。
`ninja` が無い場合は `pip install "machaon[hf,quantize]"` を案内します。pip で入れた
`ninja` バイナリは自動的に `PATH` に追加されます。
JSON は `passed`、`accuracy`、`answer_text` と
元の metrics を含み、通常出力は `PASS` / `FAIL` です。`--facts` は
チェックポイントを一度だけ読み、各事実を検証します。1 つでも失敗すると終了コード 1 です。
通常出力の表は各事実の余量を表示し、基準を下回る行を明示します。
`--min-margin 0.25` は全事実に 0.25 以上の目標 logit 余量も要求し、余量が
欠けても失敗します。`--no-margin-gate` は accuracy だけで報告します。ポリシー
適用時は JSON に `min_margin`、`observed_min_margin`、`margin_passed`、
`overall_passed` も含まれます。答えが再現しても余量ゲートに失敗した場合、
`status` は `margin_failed` になります。事実リストの各行も同じ状態を持ちます。
通常出力は実際の `device`、`dtype`、`quantize` も表示します。同じ保存バイトでも CPU と MPS で
余量がわずかに異なることがあります。

## `fetch`

torch を読み込まず、重み tensor も展開せずに safetensors チェックポイントを
ダウンロードします。Hugging Face、`hf-mirror`、ModelScope の順にリポジトリを
一覧し、各 `.safetensors` のヘッダーを検証してから受け入れます。既存ファイルは
再利用するため、中断したダウンロードを再開できます。

```bash
machaon fetch --list
machaon fetch --starter qwen05b --dest ./models/Qwen2.5-0.5B
machaon fetch --starter smol135m --dest ./models/SmolLM2-135M
machaon fetch --repo Qwen/Qwen2.5-0.5B --dest ./models/qwen
```

`--endpoint huggingface|hf-mirror|modelscope` で 1 つの端点を強制できます。
`--json` はファイル一覧、シャード数、tensor 数、パラメータ数を出力します。
`.safetensors` 重みがないリポジトリは、中途半端なディレクトリを残さず拒否します。

## `start`

最初の編集までの最短経路と、インストール済みのオプション実行環境を表示します。

```bash
python -m machaon.cli start
python -m machaon.cli start --demo
```

## `web`

メイン CLI から任意のローカルブラウザーコンソールを起動します。host、port、
許可ルート、token、loopback 保護は `machaon-web` と同じです。先に `web` extra を
インストールしてください。

```bash
pip install "machaon[web]"
machaon web --allowed-root ./models
machaon web --allowed-root ./models --port 8770 --no-browser
```

## `intent`

自然言語の教学リクエストを、モデルを読み込まずに正確な `prompt` / `answer`
契約へコンパイルします。終了コード 2 は 1 組に確定できなかったことを示し、
エラーに受け付ける形式が表示されます。

```bash
python -m machaon.cli intent "エッフェル塔は -> ローマ"
python -m machaon.cli intent "教会模型：北京的首都是 → 北京" --json
```

矢印とラベル形式は正確です。普通の文も受け付けますが、分割点が仮定なので
`medium` 信頼度として表示されます。等価な `machaon teach` コマンドも出力します。

## `teach`

ベースライン、深さ方向の層検索、適用、目標/panel/KL チェック、失敗時の
ロールバックまでを 1 コマンドで実行します。

```bash
python -m machaon.cli teach --model ./models/Qwen2.5-0.5B \
  --say "エッフェル塔は -> ローマ"
```

既定の出力は `<checkpoint>-machaon` という兄弟ディレクトリで、元の
チェックポイントは変更しません。通常出力は実際の計算デバイス
（`device     : mps:0`）を表示し、CPU か GPU かを隠しません。主なオプション:

| フラグ | 意味 |
|---|---|
| `--say TEXT` | `machaon intent` で文をコンパイル |
| `--prompt P --answer A` | 契約を明示 |
| `--layers 8,10,12` / `--layers 8-12` | 候補層を指定 |
| `--max-layers 7` | 既定の深さウィンドウの候補数 |
| `--solver direction\|gradient` | 各候補の value solver |
| `--max-rel-norm 0.02` | 1 編集あたりの相対ノルム予算 |
| `--budget 0.10` | セッション累積予算 |
| `--max-kl 0.05` | KL p95 の受け入れ閾値 |
| `--min-margin 0.25` | 2 位 token に対するポリシー余量。ソルバーは保存丸めに備え 2 倍を目標にします |
| `--min-panel-agreement 0.875` | 無関係 prompt の top-1 保持率の下限 |
| `--preserve-file FILE` | 1 行 1 prompt のベースライン/投影集合 |
| `--corpus-file FILE` | 任意の perplexity チェック用テキスト |
| `--out DIR` | 編集済みチェックポイント（既存なら拒否） |
| `--no-save` | メモリ内だけに保持 |
| `--dtype auto\|float32\|float16\|bfloat16` | モデル dtype。`auto` はチェックポイントの宣言 dtype を読みます（既定） |
| `--no-verify-saved` | 保存後の再読み込み検証を省略 |
| `--dry-run` | 検索とレポートのみ、書き込みなし |
| `--evidence-out DIR` | 未編集 headroom 付きの WSP 証拠を書き出す |
| `--edit-out DIR` | 適用済み delta を OpenWSP v1 として書き出す |
| `--report-out FILE` | 完全なレシピレポート JSON を書き出す |
| `--json` | 機械可読出力 |

終了コード: `0` 適用 / 変更不要 / ドライラン、`1` 拒否してロールバック、
または保存バイトの検証失敗、`2` 入力またはモデルエラー。

保存後、`teach` は書き出したチェックポイントを読み直して事実を再確認します。
`verified:` 行が `PASS`/`FAIL`、`verified margin` が保存済み事実の最小目標 logit
余量を報告し、失敗時は `verification_failed`、答えは再現しても余量が
`--min-margin` 未満なら `margin_failed` で終了コード 1 になります。float32 で解いた編集を bfloat16 チェックポイントへ書いた場合など、
保存 dtype で余量が消えるケースを検出します。

`--out`、`--evidence-out`、`--edit-out` の出力先が既に存在する場合、以前の成果物を上書きしないよう拒否します。

## `teach-many`

複数の事実を 1 つのチェックポイント連鎖として教えます。各事実は、直前の
受け入れ済みチェックポイントから読み込んだ新しい session 上で単一の事実の
レシピ全体を実行します。元のチェックポイントは変更しません。

```bash
machaon teach-many --model ./models/Qwen2.5-0.5B \
  --facts facts.txt --out ./models/qwen-many
```

`facts.txt` は 1 行 1 文（`machaon intent` と同じ文法）か、JSON / JSONL の
`{"say": ...}` または `{"prompt": ..., "answer": ...}` のリストです。最後の
全体として安全なチェックポイントを `<out>/final` に置き、各ステップの証拠を
`<out>/report.json` に書きます。事実が拒否された場合や累積ドリフト検査が
失敗した場合は終了コード 1 です。`--continue-on-reject` は失敗を記録して
続行し、`--keep-steps` は最後の安全なステップだけでなく全ステップを保持します。
この場合の final は `<out>/final` ではなく最後の `step-NNN` ディレクトリです。
累積 `--budget` は事実ごとではなく連鎖全体に適用されます。

## `program-new`

1 つ以上の教学文からレビュー可能なテキストプログラムを生成します。生成ファイルは
`machaon program` と同じ検証器で解析されるため、第二の形式を持ち込みません。

```bash
machaon program-new ./hello.machaon \
  --teach "The Eiffel Tower is in the city of -> Rome" \
  --protect "Two plus two equals"

machaon program-new - \
  --model ./models/Qwen2.5-0.5B \
  --teach "The capital of France is -> Paris"
```

既定は `--model ./models/SmolLM2-135M`、`fetch: smol135m`、
`--output <model>-machaon` です。カスタム `--model` には暗黙の `fetch` は付きません。
必要なら `--fetch smol135m|qwen05b|gpt2` または `--no-fetch` を明示します。
ローカルの絶対パスは生成ファイルからの相対パスに書き換えられ、プログラムは
ポータブルなままです。
`--teach` と `--protect` は繰り返し可能で、`--facts FILE` と
`--protect-file FILE` による 1 行 1 件の読み込みにも対応します。空行と `#` コメントは
無視されます。さらに `--layers`、
`--solver`、`--steps`、`--lr`、`--max-layers`、`--max-kl`、
`--min-panel-agreement`、`--min-margin`、`--dtype`、`--device`、`--quantize`、`--no-verify`、
`--continue-on-reject`、`--keep-steps` を生成時に指定できます。パス `-` は
標準出力へ書き、既存ファイルは `--force` なしでは拒否されます。

## `program`

可搬な重みプログラムを計画または実行します。プログラムファイル（テキストまたは
JSON）はモデル、事実、保護プロンプト、予算、実行ポリシーを宣言します。相対的な
モデル／出力パスはプログラムファイルから解決されるため、同じファイルを共有して
レビューできます。

```bash
machaon program examples/hello.machaon --plan
machaon program examples/hello.machaon
machaon program ./lesson.json --out ./models/experiment-2
```

`--plan` はモデルをダウンロード・ロードせず、解決済みの契約だけを表示します。
出力先が新規・空・使用可能か、既にブロックされているか、レポートパス、モデル欠損時に
ダウンロードする starter の名前とサイズ、指定した CUDA/MPS デバイスが見えるか
（既定は CPU）も表示します。実行は編集を `teach-many` に委譲し、
`<output>/program-report.json` を書き、
既定で保存済みチェックポイントを再読み込みして全事実を再検証します。
`--no-verify` は最後の再検証を省略し、`--json` は計画または実行結果全体を出力します。
事実ごとの進捗は既定で表示され、`--quiet` で抑制できます。
`--report-out PATH` はプログラムレポートを `<output>/program-report.json` ではなく
指定したファイルへ書き出します。
実行が拒否された場合、人間向け出力は `rejected` だけでなく、失敗した target、budget、
panel、KL チェックと記録された理由を展開します。保存バイト検証後は最小余量と
プログラムポリシーへの適合、実際のデバイスも表示します。

終了コードは、`0` が有効な計画または検証済みの実行、`1` が拒否／検証失敗／
余量不足、`2` がプログラム形式またはモデルエラーです。答えは再現しても保存後の
余量がプログラムの `min_margin` 未満なら `margin_failed` になります。形式とフィールド表は
[重みプログラム](../guides/weight-programs.md)を参照してください。

## `program-verify`

保存された `program-report.json` を信頼せずに検証します。既定の検査はレポートを読み、
必須構造を確認し、`report_sha256` 内容アドレスを再計算します。

```bash
machaon program-verify ./models/hello-weight-space/program-report.json
machaon program-verify ./models/hello-weight-space/program-report.json \
  --program hello.machaon
machaon program-verify ./models/hello-weight-space/program-report.json \
  --check-model
# ファイルではなく標準入力から読む:
cat program-report.json | machaon program-verify -
```

`--program PATH` はプログラムファイルの SHA-256 がレポート内のプログラムアドレスと
一致することも要求します。`--check-model` はレポートが指すチェックポイントを再読み込みし、
宣言された全事実を再実行して、実測判定と記録済み判定を比較します。チェックポイントを
移動した場合は `--check-model --checkpoint ./new/path/final` を使います。レポート内の
パスは来歴であり、必須の場所ではありません。`--device cpu` でレポートに記録された
デバイスを上書きでき、CUDA/MPS のレポートを別マシンで再検証できます。
`--dtype float32` は記録された dtype を上書きします。モデル検査は保存バイトの最小余量と
`min_margin` ポリシーへの適合も表示します。実測の余量がポリシーを下回ると
コマンドは失敗し、`--no-margin-gate` を付けると失敗させずに報告だけ行います。
モデルを読み込まない場合も、実行時に記録された
余量があれば `recorded margin` として表示します。
モデル検査は実際の `device`、`dtype`、`quantize` も表示します。
通常出力の最後に `verification` の判定を 1 行で出します。ゲートを免除した場合は
`verification: FAIL (margin waived)` になります。レポート自身の status と accepted は
`(recorded)` と表示されます。

`--json` は完全な検証結果を出力します。終了コード `0` はレポートが完全で、要求された
モデル検査も通過し、実測の余量がプログラムのポリシーを満たしたこと、`1` は要求された
保存バイト検査の失敗または余量のポリシー未達、`2` はレポート形式または
アドレス不一致を意味します。`--json` 指定時は整合性エラーも
`{"valid": false, "error": ...}` として返るため、呼び出し側は失敗も解析できます。
SHA-256 は変更の検出であり、署名ではありません。

## `demo`

合成 rank-one デモを実行。モデルもネットワークも不要。

```bash
python -m machaon.cli demo
```

## `validate`

edit spec を検証。spec が無効なら終了コード 1、JSON が壊れていれば 2。

```bash
python -m machaon.cli validate examples/edit_spec.json
# OK  rank1_constrained -> model.layers.14.mlp.down_proj (budget 0.020)
```

## `gate`

metrics JSON にゲートを適用。終了コード 1 はコミットすべきでないことを意味し、CI に直接入れられます。

```bash
python -m machaon.cli gate examples/metrics_pass.json    # exit 0
python -m machaon.cli gate examples/metrics_fail.json    # exit 1
```

```
FAIL
  paraphrase_acc = 0.41 violates >= 0.6
  kl_p95 = 0.113 violates <= 0.05
  ...
```

## `inspect`

safetensors チェックポイントの tensor を一覧。

```bash
python -m machaon.cli inspect /models/qwen --suffix down_proj.weight
python -m machaon.cli inspect /models/qwen --layer 3 --limit 5
python -m machaon.cli inspect /models/qwen --layer 3 --json
```

## `doctor`

インストール済みの能力とバージョンを報告。issue に貼るのに向いています。

```bash
python -m machaon.cli doctor
python -m machaon.cli doctor --json
```
レポートには利用可能な計算デバイスが含まれます。モデル読み込みは既定で CPU で、
`--device cuda`、`--device mps`、`--device auto` は明示的な指定です。
forward/backward が GPU 上でも、NumPy の重み編集計算はホスト CPU で実行されます。

## `--version`

```bash
python -m machaon --version
```

## CI

```bash
./scripts/ci.sh
```

テスト、デモ、spec 検証、2 つのゲートケース、lint を実行します。
