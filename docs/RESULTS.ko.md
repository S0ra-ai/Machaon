# 실측 결과

모든 실행은 깨끗한 clone에서 한 명령으로 재현할 수 있고, 데이터셋은 기록된 해시를 가집니다. 아래가 전체 기록입니다.

## R1 · GPT-2 124M · 사실 이동

```bash
HF_ENDPOINT=https://hf-mirror.com python examples/gpt2_rome.py
```

| | |
|---|---|
| 모델 | `gpt2`(124.4M 파라미터, 12층) |
| 편집 | `transformer.h.8.mlp.c_proj.weight` |
| 방법 | 8개 보호 key에 대한 영공간 투영 rank-one |
| value 풀이 | **768차원 value 벡터** 위 250 Adam 스텝(모델 가중치 불변) |
| 상대 delta | **0.0153** |
| 풀이 후 p(target) | 0.9968 |

| 지표 | 값 | gate | |
|---|---|---|---|
| `rewrite_acc` | 1.00 | ≥ 0.99 | pass |
| `paraphrase_acc` | **1.00**(6/6) | ≥ 0.50 | pass |
| `kl_p95` | 0.00061 | ≤ 0.50 | pass |
| `kl_max` | 0.00086 | ≤ 0.50 | pass |
| `ppl_ratio` | 1.0008 | ≤ 1.05 | pass |

6개 바꿔쓰기는 모두 base model이 **원래** " Paris"라고 답하는 prompt입니다. 그렇지 않으면 이 숫자는 아무것도 측정하지 않습니다.

## R10 · Apple Silicon CPU vs MPS {#r10-apple-silicon-cpu-vs-mps}

같은 체크포인트, 같은 사실, 같은 정책에서 장치만 바꿉니다:

```bash
for device in cpu mps; do
  /usr/bin/time -l python3 -m machaon.cli teach \
    --model models/Qwen2.5-0.5B-Instruct \
    --say "The capital of Portugal is -> Lisbon" \
    --no-save --device "$device" --json > "teach-$device.json"
done
```

2026-12-01, Apple M5, macOS, Python 3.9, torch 2.8.0,
Qwen2.5-0.5B-Instruct(bf16)에서 측정했습니다.

| device | wall | edit phase | peak RSS | layer | rel. Δ | margin |
|---|---|---|---|---|---|---|
| CPU | 17.25 s | 14.84 s | 1.57 GiB | 19 | 0.0070 | 0.500 |
| MPS | **6.04 s** | **3.31 s** | **762 MiB** | 19 | 0.0105 | 0.500 |

두 실행 모두 target, margin, budget, panel, KL을 통과합니다. MPS는 end-to-end로
**2.9배**, 편집 단계에서 **4.5배** 빠르며 피크 RSS는 CPU의 **47%**입니다.
선택되는 유효 delta가 다르므로(0.0070 vs 0.0105) MPS는 CPU와 비트 단위로
일치하지 않습니다. 일정하게 유지되는 것은 솔버 경로가 아니라 수락 계약입니다.

## R11 · Qwen2.5-0.5B · int4 검사 {#r11-qwen05b-int4}

```bash
machaon check --model models/Qwen2.5-0.5B-Instruct \
  --say "The capital of Spain is -> Lisbon" \
  --quantize int4 --device cpu --min-margin 0.25
```

2026-12-01, Apple M5, CPU, torch 2.8.0, optimum-quanto 0.2.7,
ninja 1.13.0에서 측정했습니다.

| 지표 | 값 | 게이트 | |
|---|---|---|---|
| `accuracy` | 0.000 | == 1.0 | 실패 |
| `margin` | -1.633 | ≥ 0.25 | 실패 |

int4 로드는 끝까지 실행됐지만 이 0.5B 체크포인트의 답은 양자화 후 남지 않았습니다.
같은 체크포인트는 bf16/float32에서 Lisbon을 답합니다. int4는 메모리 절약 도구이며
공짜 정확도가 아닙니다. 배포 전에 양자화된 바이트로 `machaon check`를 실행하세요.

## R2 · 두 모델, 공개 벤치마크

같은 프로토콜, 같은 8회 편집, 같은 평가기. Target injection: 데이터셋에서 엔티티 token을 고르고 모델이 그것을 내도록 편집한 뒤 원 질문과 사람이 쓴 바꿔쓰기를 측정합니다.

| 모델 | 레이어 | 평균 rel.Δ | rewrite | rephrase(513) | WikiText-2 | MMLU |
|---|---|---|---|---|---|---|
| GPT-2 124M | 8 / 12 | 0.0135 | 0.500 | 0.259 | 1.066 | 0.220 → 0.220(n=100) |
| Qwen2.5-0.5B | 20 / 24 | 0.0133 | 0.375 | 0.275 | 1.030 | 0.440 → 0.440(n=50) |

### 두 가지 엔지니어링 발견

| 발견 | 측정 |
|---|---|
| macOS CPU bf16 backward | 4.66초/스텝 |
| 같은 모델 float32 backward | **0.18초/스텝** |
| Qwen 12층, 편집 1회 | rel. Δ 0.150 |
| Qwen 20층, 같은 편집 | rel. Δ **0.0043** |

## R3 · Qwen2.5-1.5B

R2와 같은 프로토콜, 100 스텝 풀이, float32.

| 지표 | 값 |
|---|---|
| 파라미터 | 1,543.7M(28층) |
| 평균 상대 delta | **0.0065** |
| rewrite | 0.500 |
| rephrase | 0.273(513) |
| WikiText-2 perplexity | **1.005** |
| MMLU(n=50) | 0.400 → 0.400 |

파일 수준 쓰기: 338 tensor, 2.9 GB, 2.3초, tensor 하나만 변경, 나머지는 바이트 일치(`examples/file_edit.py`).

## R4 · Qwen2.5-3B

같은 프로토콜, 80 스텝, float32, 샤드 체크포인트(2 파일).

| 지표 | 값 |
|---|---|
| 파라미터 | 3,085.9M(36층) |
| 평균 상대 delta | **0.0052** |
| rewrite | 0.625 |
| rephrase | 0.230(457) |
| WikiText-2 perplexity | **1.002** |
| MMLU(n=30) | 0.500 → 0.500 |

단일 모델 복사본 피크 RSS 11.7 GB. 단일 모델 벤치마크 경로가 32 GB 머신에 들어가는 이유입니다.

## R5 · 1.5B 장문

같은 편집, 5개 prompt의 80 token greedy 생성, 편집되지 않은 모델로 채점.

| 지표 | 값 |
|---|---|
| baseline 4-gram 반복 | 0.097 |
| 편집 후 4-gram 반복 | 0.196 |
| 반복 delta | **+0.099**(gate ≤ 0.10) |
| NLL ratio | 0.938 |
| 빈 생성 | 0.0 |

세 게이트 모두 통과: 반복 delta +0.099 대 0.10, NLL ratio 0.938, 빈 생성 없음.

## R6 · Qwen2.5-7B, int8 평가

| 지표 | 값 |
|---|---|
| 파라미터 | 7,615.6M(28층) |
| 로드 | `optimum-quanto`로 int8, `lm_head`는 bf16 |
| 편집 레이어 | 26 / 28, 27층과 함께 밀집화 |
| 평균 상대 delta | **0.0043** |
| rewrite | **1.000**(3/3) |
| rephrase | **0.929**(39/42) |
| WikiText-2 perplexity | **1.007** |
| MMLU(n=8) | 0.375 → 0.375 |
| 피크 RSS | 10.2 GB |

국소 윈도우가 그래디언트 경로를 감당 가능하게 합니다: 편집 레이어 이후를 밀집화하고 나머지는 int8. rel.Δ는 0.050에서 0.0043, perplexity는 1.260에서 1.007로 떨어집니다.

## R7 · 3B solver 스윕

| 설정 | 이후 블록 | rel.Δ | rewrite | rephrase | WikiText-2 |
|---|---|---|---|---|---|
| 26층, lr 0.02, 80 스텝 | 10 | 0.0052 | 0.625 | 0.230 | 1.002 |
| 26층, lr 0.05, 30 스텝 | 10 | 0.0079 | 0.500 | 0.236 | 1.002 |
| 32층, lr 0.05, 30 스텝 | 4 | 0.0068 | 0.625 | 0.312 | 1.009 |
| 34층, lr 0.05, 30 스텝 | 2 | 0.0072 | 0.625 | 0.327 | 1.009 |

깊이는 일반화를 돕고, 출력에 가까워질수록 rephrase가 0.230에서 0.327로 오릅니다.

**동일 타깃 수 3B/7B 비교는 용량 결론을 수정합니다.** 7B와 완전히 같은 설정(3 타깃, 각 15 바꿔쓰기, 30 스텝, lr 0.05):

| 모델 | rel.Δ | rewrite | rephrase | WikiText-2 |
|---|---|---|---|---|
| Qwen2.5-3B | 0.0082 | **1.000** | **0.857**(36/42) | 1.0068 |
| Qwen2.5-7B | 0.0043 | **1.000** | **0.929**(39/42) | 1.0070 |

0.625는 8타깃 샘플의 값입니다. 같은 샘플 수에서 3B는 rephrase에서 7점 뒤지고 편집당 약 2배 상대 delta를 씁니다.

## R8 · Llama-3.1-8B

| 구성 | rel.Δ | rewrite | rephrase | WikiText-2 | 피크 |
|---|---|---|---|---|---|
| int8, 31/32층 | 0.0072 | 1.000 | 0.500 | 1.284 | 10.2 GB |
| int4, 30/32층 | 0.0138 | 0.500 | 0.500 | 1.031 | 8.6 GB |

각 2회 편집. **int8**은 밀집 블록 하나로 10.2 GB에서 rewrite 1.000. **int4**는 밀집 블록 둘로 8.6 GB에서 perplexity 1.031.

## R9 · 동일 예산 LoRA baseline {#r9-equal-budget-lora-baseline}

같은 레이어(20/24), 같은 3개 prompt, 같은 타깃, 같은 30 스텝. Qwen2.5-0.5B, float32.

| 방법 | rewrite | rephrase | WikiText-2 | MMLU(n=8) |
|---|---|---|---|---|
| rank-1, 30 스텝 | 1.000 | 0.976 | **1.044** | 0.500 → 0.625 |
| LoRA rank 8, 30 스텝 | 1.000 | **1.000** | **1.441** | 0.500 → **0.250** |

LoRA는 표현력이 더 커 남겨둔 바꿔쓰기를 1.000으로 만듭니다. 대신 46,080개의 무제약 파라미터를 쓰고 44% perplexity와 25점 MMLU 하락을 부릅니다. rank-one 편집은 보호 key에 투영되고 예산으로 제한되어 10분의 1 손상으로 거의 같은 유효성에 도달합니다.

## 엔지니어링 기록

| 문제 | 수정 |
|---|---|
| `transformers.Conv1D`가 `(in, out)`으로 저장하고 수학 계층은 `(out, in)`을 가정 | `HFModel.read/write`가 방향 정규화 |
| GPT-2 tokenizer에 pad token 없음 | `encode`가 수동 padding과 mask 반환 |
| padded batch가 pad 위치를 채점 | logits와 NLL이 마지막 **실제** token 선택 |
| 바꿔쓰기가 원 사실을 한 번도 예측하지 않음 | 바꿔쓰기 집합을 base model로 먼저 필터 |
