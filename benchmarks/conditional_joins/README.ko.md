# 조건부 조인 실험

[설치 패키지의 조인 실행기](../../src/lore/integrations/conditional_joins.py)를 CPU 라벨 재생과 vLLM 추론이 함께 사용한다. `lore.integrations.quailb.execute`가 지원하는 12개 ID 조인에는 같은 분기 규칙을 적용한다. 문서 길이와 보정값이 없는 예측 콜백에서는 비교 한 번을 비용 한 단위로 센다. 나머지 질의는 일반 관계 연산을 사용한다.

| 목적 | 선택 | 실행 내용 |
|---|---|---|
| 기본 추론 | `node.sh live WORK QUERY` | 실제 모델 응답으로 단일 조인 `joint` 또는 다중 조인 `joint_resume`을 한 번 실행 |
| 고정 라벨 검산 | `node.sh cpu WORK QUERY` | 정답으로 전수 검사한 결과와 해당 기본 계획을 대조 |
| 같은 분기 재현 | `node.sh controlled WORK QUERY` | 실제로 추론하고 분기는 저장 라벨로 결정 |
| 비교 실험 | 각 실행에 `--compare` 추가 | 축소 4개, 단일 8개, 다중 9개 계획. GPU에서는 기본 3회 반복. 전체 CPU 재생은 다중 조인 파일럿 2개도 검산 |

`--arms`로 일부 계획을 고를 수 있다. 둘 이상 비교할 때는 `cf`를 포함한다. 전체 논증은 원고 저장소의 `cacheflow_vs_lore_planner_analysis.ko.md` `6.5–6.12, `8.6에 있다.

**GPU 노드로 넘길 때는 [실행 인계서](../../docs/conditional-joins-handoff.ko.md)를 먼저 읽는다.** 아래는 모형 실험을 재생하는 절차다. 실제 vLLM 요청을 제출하는 명령은 `node.sh`에 분리했다.

## 비용 모형 재현

저장소 루트에서 Python 3.10 이상으로 실행한다. 묶음의 `replay`에서 실행할 때는 아래 첫 줄의 환경 변수 설정을 생략한다. 입력을 다시 추출하거나 테스트를 실행하는 경우를 제외하면 표준 라이브러리로 충분하다.

```bash
export PYTHONPATH=src
python -m benchmarks.conditional_joins.verify
python -m benchmarks.conditional_joins.stages
python -m benchmarks.conditional_joins.uncertainty --workers 4
python -m benchmarks.conditional_joins.stars
python -m benchmarks.conditional_joins.feedback
python -m benchmarks.conditional_joins.retention
python -m benchmarks.conditional_joins.planning_time
python -m benchmarks.conditional_joins.verify
python -m pytest -q tests/test_conditional_joins.py
```

처음 `verify`는 이미 저장된 표를 대조한다. 마지막 `verify`는 다시 계산한 표를 대조한다. 기본 출력은 이 폴더의 `results`다. 원본 표를 보존하려면 모든 실행에 같은 `--output` 경로를 넘긴다. CPU 시간은 재실행마다 달라진다.

### 자료의 경계

- `sf01.json.gz`는 QUAIL-B 0.7.0의 SF 0.1 원문, 문서 ID, 토큰 ID를 포함하지 않는다. `inputs`는 결정 시점에 완료된 관계와 길이, 사전 통계다. `outcomes`는 실행기가 판정한 것으로 취급하는 도달 깊이 또는 첫 매치 위치다. 검사하지 않은 쪽의 결과는 사후 검산에만 쓴다. 두 분기 표본을 살 때는 그 문서의 양쪽 전체를 호출로 계산한다.
- `extract.py`는 34개 질의의 원본 테이블과 라벨을 모두 갖춘 환경에서 다시 실행한다. `quail-b==0.7.0`, 기존 어댑터, 모델 토크나이저, 테이블과 라벨 캐시가 있는 경우 `python -m benchmarks.conditional_joins.extract --tables TABLES --cache CACHE --tokenizer TOKENIZER_JSON`로 생성한다. 저장한 계획과 테이블의 해시, 단계별 호출 수, 다중 조인마다 원래 간선 해시·축소 후 유효 간선과 행 수를 대조한다.
- 하드웨어 계수는 `benchmarks/data/workload_cuad.json`에서 왔다. `_s`는 모형 초, `cpu_*_ms`는 실제 CPU 밀리초다. `seed=-1`은 입력 순서, 0–9는 순서만 섞은 경우다. 문서 내용과 정답이 겹치는 질의가 있다. 결과를 독립 표본으로 취급하지 않는다.
- 45개 단계의 표는 선행 왼쪽 조건부터 시작한다. 다중 조인 7개의 표는 단항 필터를 마친 뒤부터 센다. 두 표를 더하거나 나눠서 SQL 성능을 계산하지 않는다.

### 열과 비교군

| 표 | 의미 |
|---|---|
| `stages.csv` | `firstK`는 첫 조건 또는 첫 K개 비교가 보인다는 가정이다. `stats`는 사전 통계를 준 총량 선택, `ordered`는 같은 경계의 예상 순서, `joint`는 완료 시간으로 후보를 다시 고른 결과다. `online`은 이전 묶음까지 관측해 같은 절차를 쓴다. `cold`는 20%에서 갱신하고 `no_prior`는 20%로 고정한다. `revealed_*`와 `best_seen`은 사후 대조용이고 `lb`는 완화 하한이다. `guard`는 구간 손실 상한이 작은 후보를 선택한다. 섞은 반복의 빈 인증 필드는 미계산이다. |
| `uncertainty.csv` | 각 통계 조건의 `mean`과 `risk`는 같은 확장 후보에서 고른다. `changed`는 두 선택이 달라진 묶음 수다. |
| `planning_time.csv` | `mean`은 평균, `sparse`는 예상 조인 도달 문서 수가 1 이하일 때, `all`은 매번 분포 계산을 한다. 타이밍은 입력 길이 생성과 실행기 재생을 제외했다. |
| `stars.csv` | `size`는 확인하는 쌍 수다. `separate`는 분기별 복원, `fused`는 한 번 복원 후 두 분기 완주, `gate`는 첫 분기 완주 후 생략, `resume`은 두 방향 비교, `dp`는 가능한 교대 경로를 탐색한 대조군이다. `resumes`는 `resume`에 대해서만 센다. `route`는 0이 왼쪽, 1이 오른쪽인 전부 실패 경로다. `pilot`은 완전 표본 문서 수, `cold=1`은 사전 통과율을 0.2로 뒀다. |
| `feedback.csv` | 첫 32문서의 보이는 결과만으로 방향을 바꾼 경우와 양쪽을 끝까지 검사한 경우를 대조한다. `lower_s`와 `upper_s`는 현재 방향 비용에서 역순 비용을 뺀 표본 내 합계의 범위다. |
| `retention.csv` | `gate`, `pause`는 각자 방향만 선택하며 `priced`는 중단 가능성도 선택한다. `can_pause`는 중단 방식을 고른 문서 수, `resumes`는 남은 부분이 있어 실제 재개한 수다. 두 분기 바깥의 공통 비용은 제외한다. |

`lore.planner.workload.conditional.Wave.cuts(plan)`은 문서별·레이어별 앞쪽 재계산 토큰 수를 반환한다. `lore.planner.workload.probes.Policy.execute(sizes, inspect)`의 콜백은 지정된 쪽과 묶음 번호의 비교를 모두 수행하고 매치를 보관한 뒤, 한 개라도 매치했는지 반환한다. 해당 메서드가 생존을 반환한 경우에만 두 매치 목록의 곱을 출력한다.

### 단일 GPU에서 메모리가 부족할 때

기본값은 GPU에 BF16 가중치를 모두 올린다. 메모리 제약이 있는 장비에서만 vLLM의 가중치 CPU 오프로딩을 `--cpu-offload-gb`로 지정할 수 있다. 값의 단위는 GiB다. 엔진의 기본값과 비교할 때는 매 단계의 인자와 환경을 기록한다. CPU 오프로딩을 사용한 결과는 장비 제약이 있는 기능 검증용으로 분리하고 GPU 상주 성능 표에서 제외한다.

전용 작업 폴더를 만든 뒤 `node.sh`의 `gpu`, `controlled`, `live` 단계에 같은 옵션을 전달한다. `gpu` 단계에서는 보정과 KV 생성을 같은 엔진 설정으로 실행한다. 오프로딩 크기와 관련 환경 변수, GPU, 드라이버, 부팅 세션 또는 CPU 자원 제약이 바뀌면 새 폴더에서 보정부터 다시 실행한다. 실행 기록의 `weight_offload_diagnostic`으로 이 조건을 확인할 수 있다.

## A5000에서 두 체크포인트를 분리해 측정하는 방법

기본 체크포인트는 Qwen3-14B BF16이다. 24 GiB GPU에 가중치를 상주시켜 비교할 때는 별도 복제 실험으로 `--checkpoint 4b`를 명시하고 `JOIN_MODEL`에 고정한 Qwen3-4B 스냅샷을 지정한다. 두 조건은 토크나이저만 같고 모델, 키, 레이어 수와 토큰당 KV 바이트가 다르다. 프로파일, 정답, 시간 통계는 합치지 않는다. 원본 BF16 KV를 쓰는 조인 실험에서 압축 성능을 추론할 수 없다.

`--paired`는 단일 조인에 `cf`, `matched`, `joint`를 사용한다. 다중 조인에는 `cf`, `cf_resume`, `matched_resume`, `joint_resume`을 사용한다. 같은 요청 순서에서 복원 계획의 차이를 검증할 때는 `matched`와 `joint` 또는 두 재개 설정을 비교한다. 출력 ID와 중복 횟수 또는 요청 순서가 다르면 이 비교의 속도비를 내지 않는다. `cf`는 CacheFlow 논문 기반 독립 구현이다.

`--sample-rows N`은 해시를 검증한 입력 테이블 각각의 앞 N행만 쓰는 진단 옵션이다. 행 수를 생략한 전체 입력과 구분한다. 기존 `smoke`는 FEV-7의 32행 검증이다. CPU 전수 대조에는 필터를 먼저 적용한 뒤 남은 모든 쌍을 검사한다. 이 라벨은 라이브 실행에 전달하지 않는다.

```bash
export JOIN_MODEL=/models/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
node=benchmarks/conditional_joins/node.sh
work=/tmp/lore-join-4b-small
args=(smoke --checkpoint 4b --paired --trials 3)
"$node" cpu "$work" "${args[@]}"
for phase in gpu controlled live; do
    CUDA_VISIBLE_DEVICES=0 "$node" "$phase" "$work" "${args[@]}"
done
```

환경, 코드, 체크포인트 또는 입력이 바뀌면 새 작업 폴더에서 CPU 검증과 보정을 다시 진행한다. `controlled`와 `live`는 따로 해석한다. CPU의 비용 추정은 재생 시험 전용이다. GPU는 실제 보정과 저장소 측정으로 비용을 정한다.

### 반복 조인에 사용하는 KV 캐시 용량

반복해서 읽는 문서가 한 번에 GPU 프리픽스 캐시에 들어가지 않으면, 오른쪽 행을 바꿀 때마다 앞선 문서를 다시 읽게 될 수 있다. 공통 실행기는 이미 제출된 질의의 문서 길이와 추론기가 제공한 캐시 용량을 기준으로 최대 32개 문서인 기존 묶음을 나눈다. 각 조인 대조군은 같은 경계에서 계획을 시작한다. 기본 순서, 통계를 사용한 순서, 복원 계획을 비교할 때 모두 적용한다. 개별 문서가 한도를 넘으면 그 문서만 한 묶음으로 처리한다.

vLLM 어댑터는 엔진 초기화 후 실제 GPU 캐시 크기에서 한 번의 스케줄링에 사용할 토큰, 시퀀스마다 양쪽 끝의 부분 블록과 예약 블록 하나를 제외한다. 실행별 수치는 `inference.prefix_budget`에, 각 계획에서 사용한 정렬된 프리픽스 토큰 합계는 추적 파일의 `prefix_tokens`에 남긴다. 다른 요청이 캐시를 쓸 수 있어 이 한도로 상주를 보장하지는 않는다. 용량 정보나 토큰 길이가 없는 CPU 라벨 대조는 기존 묶음을 사용한다. GPU 비교에서는 CPU의 결과 ID와 중복 횟수를 확인하고, 복원 계획만 비교하는 쌍에는 제출 순서 일치도 요구한다.

실행 추적 파일의 `support`에는 결과에 참여한 조인별 ID 쌍을 기록한다. 결과 행 수가 같아도 구성원이 달라진 경우를 확인할 수 있다. 이 목록은 시간 측정 구간 밖에서 정렬하고 기존 결과 해시와 일치하는지 확인한다. 저장하는 값은 행 식별자이며 프롬프트 본문은 포함되지 않는다.
