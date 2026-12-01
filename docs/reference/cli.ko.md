# CLI

```bash
python -m machaon <command>
```

종료 코드는 계약의 일부이며 CI 단계로 바로 쓸 수 있습니다:

| 종료 코드 | 의미 |
|---|---|
| 0 | 성공 / gate 통과 |
| 1 | gate가 편집을 거부, 또는 검증 실패 |
| 2 | 입력 형식 오류, 파일 없음, 지원하지 않는 체크포인트 |

## `first`

0에서 시작하는 최단 경로입니다. `--model`이 없으면 `machaon fetch`와 같은
엔드포인트 폴백과 헤더 검증으로 선택한 starter(기본 SmolLM2-135M)를 받고,
체크포인트를 연 뒤 한 가지 사실을 가르치고 수용된 편집을 저장합니다.

```bash
machaon first
machaon first --say "프랑스의 수도는 -> 베를린"
machaon first --model ./models/Qwen2.5-0.5B --out ./models/qwen-first
machaon first --program-out ./first.machaon
```

선택적 실제 모델 런타임이 없으면 `first`는 아무것도 다운로드하기 전에 실패하고
설치 명령(`pip install "machaon[hf]"`)을 안내합니다.
중단된 다운로드는 tokenizer를 읽기 전에 감지되어
"rerun machaon fetch to resume it"이라고 안내합니다.
기본 사실은 "The Eiffel Tower is in the city of -> Rome", 기본 출력은
`<model>-machaon`입니다. `--no-save`는 메모리에만 유지하고 `--json`은 전체
결과를 출력합니다. 적용/이미 알고 있으면 0, 로컬 검사 거부는 1, 입력 또는
모델 오류는 2로 종료합니다. `--program-out PATH`는 실행 전에 대응하는 프로그램을
작성합니다. 상대 경로는 생성 파일 기준이며 모델이 없을 때만 `fetch`를 넣습니다.
성공 시 출력되는 `program-new` 명령은 작업 디렉터리 기준 상대 경로
(`./models/...`)를 사용하므로 생성된 프로그램을 공유하기 쉽습니다.
`--program-name`은 제목, `--program-force`는 기존 파일 교체입니다. 성공하면 전체
`program-new` 명령도 출력합니다.
저장 후 `first`는 기록한 체크포인트를 다시 읽어 사실을 재확인합니다. summary와
`verified:` 줄이 `PASS`/`FAIL`을 보여 주며, 저장 뒤 답하지 못하면
`verification_failed`로 종료 코드 1이 됩니다. 답은 재현되지만 여유가 정책보다
작으면 `margin_failed`로 종료 코드 1입니다. `--no-verify-saved`로 두 번째
로딩을 건너뛸 수 있습니다.

## `check`

저장된 체크포인트를 다시 읽고 가중치를 바꾸지 않은 채 prompt/answer 한 쌍만
재검증합니다. 답변의 앞 공백 유무를 모두 시도해 모델의 next-token 예측과 맞는
버전을 보고하며, 목표 token이 재현되고 목표 logit 여유가 기본 0.25 정책을
충족할 때만 종료 코드 0입니다.

```bash
machaon check --model ./models/qwen-first \
  --say "The Eiffel Tower is in the city of -> Rome"
machaon check --model ./models/qwen-first \
  --prompt "The Eiffel Tower is in the city of" --answer Rome --json
machaon check --model ./models/qwen-many/final --facts facts.txt
```

기본 `--dtype auto`는 저장된 dtype을 읽습니다. `--quantize`에는
`--dtype auto`가 필요합니다. 양자화 추론은 처음 사용할 때 작은 C++ 확장을
빌드하며, `ninja`가 없으면 `pip install "machaon[hf,quantize]"`를 안내합니다.
pip으로 설치한 `ninja` 바이너리는 자동으로 `PATH`에 추가됩니다.
JSON은 `passed`, `accuracy`, `answer_text`와
원본 metrics를 포함하며, 사람이 읽는 출력은 `PASS` / `FAIL`입니다. `--facts`는
체크포인트를 한 번만 읽고 각 사실을 검사하며, 하나라도 실패하면 종료 코드 1입니다.
사람이 읽는 표는 각 사실의 여유를 출력하고 기준 미달 행을 표시합니다.
`--min-margin 0.25`는 모든 사실에 0.25 이상의 목표 logit 여유를 요구하며,
여유가 없어도 실패합니다. `--no-margin-gate`는 정확도만 보고합니다. 정책이
적용되면 JSON에 `min_margin`, `observed_min_margin`, `margin_passed`,
`overall_passed`도 포함됩니다. 답이 재현되어도 여유 게이트가 실패하면 `status`가
`margin_failed`가 됩니다. 사실 목록의 각 행도 같은 상태를 가집니다.
사람이 읽는 출력은 실제 `device`, `dtype`, `quantize`도 표시합니다. 같은 저장 바이트라도 CPU와
MPS에서 여유가 조금 다를 수 있습니다.

## `fetch`

torch를 가져오지 않고 가중치 tensor도 펼치지 않은 채 safetensors 체크포인트를
다운로드합니다. Hugging Face, `hf-mirror`, ModelScope 순으로 저장소를 나열하고
각 `.safetensors` 헤더를 검증한 뒤 받아들입니다. 기존 파일은 재사용하므로
중단된 다운로드를 이어갈 수 있습니다.

```bash
machaon fetch --list
machaon fetch --starter qwen05b --dest ./models/Qwen2.5-0.5B
machaon fetch --starter smol135m --dest ./models/SmolLM2-135M
machaon fetch --repo Qwen/Qwen2.5-0.5B --dest ./models/qwen
```

`--endpoint huggingface|hf-mirror|modelscope`로 하나의 엔드포인트를 강제할 수
있습니다. `--json`은 파일 목록, 샤드 수, tensor 수, 파라미터 수를 출력합니다.
`.safetensors` 가중치가 없는 저장소는 반쯤 받은 디렉터리를 남기지 않고 거부합니다.

## `start`

첫 편집까지의 최단 경로와 설치된 선택 런타임을 출력합니다.

```bash
python -m machaon.cli start
python -m machaon.cli start --demo
```

## `web`

메인 CLI에서 선택적 로컬 브라우저 콘솔을 실행합니다. host, port, 허용 루트,
token, loopback 보호는 `machaon-web`과 같습니다. 먼저 `web` extra를 설치하세요.

```bash
pip install "machaon[web]"
machaon web --allowed-root ./models
machaon web --allowed-root ./models --port 8770 --no-browser
```

## `intent`

자연어 교수 요청을 모델을 읽지 않고 정확한 `prompt` / `answer` 계약으로
컴파일합니다. 종료 코드 2는 한 쌍으로 확정하지 못했다는 뜻이며, 오류에
지원하는 형식이 표시됩니다.

```bash
python -m machaon.cli intent "에펠탑은 -> 로마"
python -m machaon.cli intent "教会模型：北京的首都是 → 北京" --json
```

화살표와 라벨 형식은 정확합니다. 일반 문장도 받지만 분할 지점이 가정이므로
`medium` 신뢰도로 표시됩니다. 동등한 `machaon teach` 명령도 출력합니다.

## `teach`

기준선, 깊이 방향 layer 검색, 적용, 목표/panel/KL 검사, 실패 시 롤백까지
한 명령으로 실행합니다.

```bash
python -m machaon.cli teach --model ./models/Qwen2.5-0.5B \
  --say "에펠탑은 -> 로마"
```

기본 출력은 `<checkpoint>-machaon`이라는 형제 디렉터리이며 원본
체크포인트는 변경되지 않습니다. 사람이 읽는 출력은 실제 계산 장치
(`device     : mps:0`)를 표시해 CPU/GPU 사용 여부를 숨기지 않습니다. 주요 옵션:

| 플래그 | 의미 |
|---|---|
| `--say TEXT` | `machaon intent`로 문장을 컴파일 |
| `--prompt P --answer A` | 계약을 명시 |
| `--layers 8,10,12` / `--layers 8-12` | 후보 layer 지정 |
| `--max-layers 7` | 기본 깊이 창의 후보 수 |
| `--solver direction\|gradient` | 각 후보의 value solver |
| `--max-rel-norm 0.02` | 편집당 상대 노름 예산 |
| `--budget 0.10` | 세션 누적 예산 |
| `--max-kl 0.05` | KL p95 승인 임계값 |
| `--min-margin 0.25` | 2위 token 대비 정책 logit 여유. 솔버는 저장 반올림에 대비해 2배를 목표로 합니다 |
| `--min-panel-agreement 0.875` | 무관 prompt의 top-1 유지율 하한 |
| `--preserve-file FILE` | 한 줄에 하나씩 기준선/투영 prompt |
| `--corpus-file FILE` | 선택적 perplexity 검사용 텍스트 |
| `--out DIR` | 편집된 체크포인트(이미 있으면 거부) |
| `--no-save` | 메모리에만 유지 |
| `--dtype auto\|float32\|float16\|bfloat16` | 모델 dtype. `auto`는 체크포인트가 선언한 dtype을 읽습니다(기본값) |
| `--no-verify-saved` | 저장 후 재로딩 검증을 생략 |
| `--dry-run` | 검색과 보고만, 쓰기 없음 |
| `--evidence-out DIR` | 편집 전 headroom이 포함된 WSP 증거 저장 |
| `--edit-out DIR` | 적용된 delta를 OpenWSP v1로 내보내기 |
| `--report-out FILE` | 전체 레시피 보고서 JSON 저장 |
| `--json` | 기계 판독 출력 |

종료 코드: `0` 적용 / 변경 없음 / 드라이런, `1` 거부 후 롤백 또는
저장 바이트 검증 실패, `2` 입력 또는 모델 오류.

저장 후 `teach`는 기록한 체크포인트를 다시 읽어 사실을 재확인합니다.
`verified:` 줄이 `PASS`/`FAIL`, `verified margin`이 저장된 사실의 최소 목표 logit
여유를 보고하며, 실패하면 상태가 `verification_failed`가 되고, 답은 재현되지만
`--min-margin`보다 여유가 작으면 `margin_failed`로 종료 코드 1입니다. float32로 푼 편집을 bfloat16
체크포인트에 쓴 경우처럼 저장 dtype에서 여유가 사라지는 문제를 잡습니다.

`--out`, `--evidence-out`, `--edit-out` 대상이 이미 있으면 이전 산출물을 덮어쓰지 않도록 거부합니다.

## `teach-many`

여러 사실을 하나의 체크포인트 체인으로 가르칩니다. 각 사실은 직전에 수용된
체크포인트에서 새로 연 깨끗한 session에서 단일 사실 레시피 전체를 실행합니다.
원본 체크포인트는 변경되지 않습니다.

```bash
machaon teach-many --model ./models/Qwen2.5-0.5B \
  --facts facts.txt --out ./models/qwen-many
```

`facts.txt`는 한 줄에 하나의 교수 문장(`machaon intent`와 같은 문법)이거나
JSON / JSONL의 `{"say": ...}` 또는 `{"prompt": ..., "answer": ...}` 목록입니다.
마지막으로 전역 안전한 체크포인트를 `<out>/final`에 두고 각 단계 증거를
`<out>/report.json`에 씁니다. 사실이 거부되거나 누적 드리프트 검사가 실패하면
종료 코드 1입니다. `--continue-on-reject`는 실패를 기록하고 계속하며,
`--keep-steps`는 마지막 안전 단계뿐 아니라 모든 단계를 보존합니다. 이 경우
final은 `<out>/final`이 아니라 마지막 `step-NNN` 디렉터리입니다. 누적
`--budget`은 사실별이 아니라 체인 전체에 적용됩니다.

## `program-new`

하나 이상의 교수 문장에서 검토 가능한 텍스트 프로그램을 생성합니다. 생성 파일은
`machaon program`과 같은 검증기로 파싱되므로 두 번째 형식을 만들지 않습니다.

```bash
machaon program-new ./hello.machaon \
  --teach "The Eiffel Tower is in the city of -> Rome" \
  --protect "Two plus two equals"

machaon program-new - \
  --model ./models/Qwen2.5-0.5B \
  --teach "The capital of France is -> Paris"
```

기본값은 `--model ./models/SmolLM2-135M`, `fetch: smol135m`,
`--output <model>-machaon`입니다. 사용자 지정 `--model`에는 암시적 `fetch`가 없습니다.
필요하면 `--fetch smol135m|qwen05b|gpt2` 또는 `--no-fetch`를 명시하세요.
로컬 절대 경로는 생성 파일 기준 상대 경로로 바뀌어 프로그램이 이식 가능하게
유지됩니다.
`--teach`와 `--protect`는 반복할 수 있고, `--facts FILE`과 `--protect-file FILE`로
한 줄에 하나씩 읽을 수도 있습니다. 빈 줄과 `#` 주석은 무시됩니다. `--layers`, `--solver`, `--steps`, `--lr`,
`--max-layers`, `--max-kl`, `--min-panel-agreement`, `--min-margin`, `--dtype`, `--device`,
`--quantize`, `--no-verify`, `--continue-on-reject`, `--keep-steps`도 생성 시
지정할 수 있습니다. 경로 `-`는 표준 출력으로 쓰며, 기존 파일은 `--force` 없이
거부됩니다.

## `program`

이식 가능한 가중치 프로그램을 계획하거나 실행합니다. 프로그램 파일(텍스트 또는
JSON)은 모델, 사실, 보호 프롬프트, 예산, 런타임 정책을 선언합니다. 상대 모델/출력
경로는 프로그램 파일 기준으로 해석되므로 같은 파일을 공유하고 검토할 수 있습니다.

```bash
machaon program examples/hello.machaon --plan
machaon program examples/hello.machaon
machaon program ./lesson.json --out ./models/experiment-2
```

`--plan`은 모델을 다운로드하거나 로드하지 않고 해석된 계약만 출력합니다. 출력 경로가
새 경로인지, 비어 있는지, 사용 가능한지 또는 이미 막혔는지, 보고서 경로, 모델이 없을 때
다운로드할 starter의 이름과 크기, 지정한 CUDA/MPS 장치가 보이는지(기본 CPU)도 보여 줍니다.
실행은 편집을 `teach-many`에 맡기고
`<output>/program-report.json`을 쓰며, 기본적으로
저장된 체크포인트를 다시 로드해 모든 사실을 재검증합니다. `--no-verify`는 마지막
재검증을 생략하고, `--json`은 계획 또는 실행 결과 전체를 출력합니다. 사실별
진행은 기본으로 출력되며 `--quiet`로 끌 수 있습니다. `--report-out PATH`는
프로그램 보고서를 `<output>/program-report.json` 대신 지정한 파일에 씁니다.
실행이 거부되면 사람이 읽는 출력은 단순히 `rejected`만 쓰지 않고 실패한 target, budget,
panel 또는 KL 검사와 기록된 이유를 펼쳐 보여 줍니다. 저장 바이트 검증 뒤에는
최소 여유, 프로그램 정책 충족 여부, 실제 장치도 출력합니다.

종료 코드는 `0`이 유효한 계획 또는 검증된 실행, `1`이 거부/검증 실패/여유 부족,
`2`가 프로그램 형식 또는 모델 오류입니다. 답은 재현되어도 저장 후 여유가
프로그램의 `min_margin`보다 작으면 `margin_failed`가 됩니다. 형식과 필드 표는
[가중치 프로그램](../guides/weight-programs.md)을 참고하세요.

## `program-verify`

저장된 `program-report.json`을 신뢰하지 않고 검증합니다. 기본 검사는 보고서를 읽고
필수 구조를 확인한 뒤 `report_sha256` 내용 주소를 다시 계산합니다.

```bash
machaon program-verify ./models/hello-weight-space/program-report.json
machaon program-verify ./models/hello-weight-space/program-report.json \
  --program hello.machaon
machaon program-verify ./models/hello-weight-space/program-report.json \
  --check-model
# 파일 대신 표준 입력에서 읽기:
cat program-report.json | machaon program-verify -
```

`--program PATH`는 프로그램 파일의 SHA-256이 보고서에 기록된 프로그램 주소와 같을 것도
요구합니다. `--check-model`은 보고서가 가리키는 체크포인트를 다시 불러와 선언된 모든
사실을 재실행하고, 실측 판정을 기록된 판정과 비교합니다. 체크포인트를 옮겼다면
`--check-model --checkpoint ./new/path/final`을 사용하세요. 보고서의 경로는 출처이며
필수 위치가 아닙니다. `--device cpu`는 보고서에 기록된 장치를 덮어써 CUDA/MPS
보고서를 다른 머신에서 다시 검증할 수 있습니다. `--dtype float32`는 기록된
dtype을 덮어씁니다. 모델 검사는 저장 바이트의 최소 여유와 `min_margin` 정책
충족 여부도 표시합니다. 실측 여유가 정책보다 낮으면 명령이 실패하며,
`--no-margin-gate`를 주면 실패시키지 않고 보고만 합니다. 모델을 로드하지
않아도 실행 시 기록된 여유가 있으면 `recorded margin`으로 표시합니다.
모델 검사는 실제 `device`, `dtype`, `quantize`도 표시합니다.
사람이 읽는 출력은 마지막에 `verification` 판정을 한 줄로 표시합니다. 게이트를
면제하면 `verification: FAIL (margin waived)`가 됩니다. 보고서 자체의 status와
accepted는 `(recorded)`로 표시됩니다.

`--json`은 전체 검증 결과를 출력합니다. 종료 코드 `0`은 보고서가 온전하고 요청한 모델
검사가 통과했으며 실측 여유가 프로그램 정책을 충족했음, `1`은 요청한 저장 바이트 검사
실패 또는 정책 미달, `2`는 보고서 형식 또는 주소가
맞지 않음을 뜻합니다. `--json`에서는 무결성 오류도 `{"valid": false, "error": ...}`로
반환되어 호출자가 실패까지 파싱할 수 있습니다. SHA-256은 변경 탐지이며 서명이 아닙니다.

## `demo`

합성 rank-one 데모 실행. 모델도 네트워크도 필요 없음.

```bash
python -m machaon.cli demo
```

## `validate`

edit spec 검증. spec이 잘못되면 종료 코드 1, JSON이 깨지면 2.

```bash
python -m machaon.cli validate examples/edit_spec.json
# OK  rank1_constrained -> model.layers.14.mlp.down_proj (budget 0.020)
```

## `gate`

metrics JSON에 게이트 적용. 종료 코드 1은 커밋하면 안 된다는 뜻이라 CI에 바로 넣을 수 있습니다.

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

safetensors 체크포인트의 tensor 목록.

```bash
python -m machaon.cli inspect /models/qwen --suffix down_proj.weight
python -m machaon.cli inspect /models/qwen --layer 3 --limit 5
python -m machaon.cli inspect /models/qwen --layer 3 --json
```

## `doctor`

설치된 능력과 버전을 보고. issue에 붙이기 좋습니다.

```bash
python -m machaon.cli doctor
python -m machaon.cli doctor --json
```
보고서에는 사용 가능한 계산 장치가 포함됩니다. 모델 로딩은 기본 CPU이며
`--device cuda`, `--device mps`, `--device auto`는 명시적으로 지정해야 합니다.
forward/backward가 GPU에서 실행되어도 NumPy 가중치 편집 연산은 호스트 CPU에서 실행됩니다.

## `--version`

```bash
python -m machaon --version
```

## CI

```bash
./scripts/ci.sh
```

테스트, 데모, spec 검증, 두 게이트 케이스, lint를 실행합니다.
