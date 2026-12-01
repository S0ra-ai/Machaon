# MCP サーバー

Machaon は Model Context Protocol 経由でファイルレベル操作を公開します。agent はモデルをロードせずにチェックポイントを検査し、他人の編集を監査し、delta を適用し、結果をゲートできます。

```bash
pip install "machaon[mcp]"
python -m machaon.mcp_server
```

2 世代の SDK をサポート：`mcp` 1.x は `FastMCP`、2.x は `MCPServer` に改名。デコレータと `run(transport="stdio")` の表面は同じで、`create_server()` がインストール済みのものを選びます。

CI はサーバーをサブプロセスとして起動し、実際のクライアントでツールを呼びます（`scripts/mcp_smoke.py`）。トランスポートが壊れればビルドが失敗します。ローカル
チェックポイントがある場合、`scripts/mcp_model_smoke.py --model ./models/Qwen2.5-0.5B-Instruct`
で `open_model → teach → save_checkpoint → check_saved` の全体を実行できます。

## クライアント設定

Codex：

```bash
codex mcp add machaon -- python -m machaon.mcp_server
```

Claude Desktop（`claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "machaon": {
      "command": "python",
      "args": ["-m", "machaon.mcp_server"]
    }
  }
}
```

ファイルレベルサーバーは stdio で動き、モデル状態を持たないので再起動コストが低い。モデルレベルツールは明示的に開いた 1 つの `Session` を共有します。

## ファイルレベルツール

| ツール | 内容 |
|---|---|
| `describe_checkpoint(path)` | tensor 数、パラメータ数、dtype 構成、シャード数——ヘッダーのみ |
| `list_tensors(path, contains, suffix, layer, limit)` | 名前、形状、dtype。値は返さない |
| `audit_edit(base_path, edit_dir, max_rel_norm)` | OpenWSP v1 編集を base と照合し、ドリフトを再計算 |
| `apply_delta(base_path, tensor, delta_path, out_dir)` | 1 つの `.npy` delta を 1 tensor に適用し、新しいチェックポイントを書く |
| `gate(metrics)` | ゲートを適用。欠損指標は失敗 |
| `check_saved(model, sentence, prompt, answer, facts, min_margin, dtype, device, quantize)` | 保存済みチェックポイントを読み直し、共有 session なしで 1 つまたは複数の事実を評価。既定の `min_margin=0.25` は下回ると失敗 |
| `plan_program(path)` | モデルを読み込まず、プログラム解析とモデル/出力/ダウンロードの準備情報を返す |
| `run_program(path, verify, out, report_out)` | 出力/レポートの上書きを指定でき、保存バイトと全事実を検証しながら実行 |
| `verify_program_report(path, program_path, check_model, checkpoint, device, dtype)` | レポートの内容アドレス、任意のプログラムハッシュ、任意の保存バイト事実を検証。`device`/`dtype` は記録ランタイムを上書き。`verification_passed` は余量ポリシーを含み、モデル検証なしでは `null` |
| `parse_intent(sentence)` | 自然言語の教学リクエストを正確な契約へコンパイル |

Header/evidence ツールは `machaon.tools` の普通の関数に、`check_saved` は
`machaon.check` に委譲します。後者は重みを読み直しますが、共有 session は開かず
変更しません。既定の 0.25 余量ゲートは脆い保存回答を `overall_passed: false` にし、
`min_margin=0` を渡すと accuracy だけで報告します。`plan_program` は解析と副作用なしの準備検査のみで、CLI/Web の plan と
同じモデル、出力、レポートパス、starter ダウンロード情報を返します。`run_program` は
CLI/Web と同じ実行器と
保存バイト検証を使います。`verify_program_report` は破損・改変されたレポートに対して
例外を透過させず `{"valid": false, "error": ...}` を返します。サーバーは 29 個の
ツールを公開します。トランスポートは振る舞いを追加しません。

## モデルレベルツール

1 つのロード済み session で動きます。`open_model` が唯一の高コスト呼び出しです。

| ツール | 内容 |
|---|---|
| `open_model(path, dtype, device, quantize)` | モデルを session にロード。`dtype=auto` はチェックポイントに従う |
| `model_status()` | パラメータ、層数、編集済み tensor、予算使用 |
| `capture_baseline(neutral_prompts, corpus_texts)` | **編集前**に参照分布を記録 |
| `propose_edit(prompt, target, layer, solver, steps, max_rel_norm)` | 編集を解き、書き込まずにコストを報告 |
| `propose_batch(prompts, values, layer, preserve_prompts, max_rel_norm, clamp, ridge)` | 複数行を 1 つの保留 batch delta に解く |
| `propose_action(source, intent, layer, keys, values, preserve, max_rel_norm, timeout_seconds)` | 制約付き `def edit(W): ...` を保留 delta にコンパイル |
| `apply_edit()` | 保留中の提案を書き込み、予算を原子的に課金 |
| `evaluate(prompts, targets)` | 精度、KL、baseline 比のパープレキシティ |
| `teach(sentence, prompt, answer, layers, solver, max_rel_norm, min_margin, dry_run)` | 検索・適用・検証・ロールバックを一括実行 |
| `save_checkpoint(out_dir)` | 適用済み session の delta を新しいチェックポイントに保存 |
| `rollback()` | 編集済み tensor をすべて復元 |

想定ループは `machaon.session` と同じ：

```
open_model -> capture_baseline -> propose_edit -> apply_edit -> evaluate
                                                        |
                                                    rollback
```

`propose_edit` が書き込み前に相対 delta を返すのが要点です。agent は高すぎると判断して適用しない選択ができます。

## エラー形状

Session ツールは例外ではなく `{"error": "no model is open; call open_model first"}` を返すので、agent は汎用の `Error executing tool` ではなく理由を見られます。

## 設計境界

- **ファイルレベルはヘッダー優先。** 検査、監査、チェックポイント書き換えはモデルをメモリに載せません。
- **モデルレベルは明示的。** `open_model` が唯一の高コスト呼び出しで、`propose_edit` は `apply_edit` の前にコストを報告します。
- **編集位置は agent が決める。** 層選択は agent または `machaon.procedures.rome` の仕事で、サーバーはトランザクションと予算を強制します。
- **パスはプロセス権限を使う。** shell と同じ信頼境界で実行してください。詳細は [SECURITY.md](https://github.com/S0ra-ai/Machaon/blob/main/SECURITY.md)。
