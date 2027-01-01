# 조건부 조인 실험 인계서

**기본 실행은 실제 모델 응답을 사용한다.** [실행기](../src/lore/integrations/conditional_joins.py)는 단일 조인 5개에 `joint`, 다중 조인 7개에 `joint_resume`을 선택한다. 기본값은 1회 실행, 문서 묶음 32개, 중단 판단 단위 8쌍이다. 선택도는 QUAIL-B가 공개한 사전 추정치를 쓴다. `--compare`를 지정하면 기존 비교군을 함께 실행하고 기본 반복 수는 3회가 된다.

| 목적 | 단계 | 라벨 |
|---|---|---|
| 기본 추론 | `check → gpu → live` | 불필요 |
| CPU 정답 검산 | `cpu` | 필요 |
| 동일 분기 실험 | `cpu → gpu → controlled` | 필요 |
| 비교 논문용 측정 | 위 두 추론 조건에 각각 `--compare --tag matrix` 추가 | `controlled`에 필요 |

**검증 범위**　새 기본값은 CPU에서 12개 질의의 결과 행 수와 유효 간선을 대조했다. `--compare`로 기존 117개 질의·계획 조합을 재현했다. [이전 구현 6efca71](https://github.com/min-guk/LORE/commit/6efca71bfa25134e2c66ad86b20cb7fbb1df6a43)의 A5000 기능 점검은 16 GiB 가중치 오프로딩, 각 1회 조건이다. 축소 FEV-7은 고정 라벨 737행과 모델 응답 0행, 전체 LEP-5는 각각 4행과 22행을 얻었다. 각 조건 안에서 비교군 결과가 일치했다. 새 커밋의 GPU 검증과 전용 GPU 상주 성능 측정은 남아 있다. 기존 보정·저장 디렉터리를 재사용하지 않는다.

## 1. 무엇을 검증할지

| 질문 | 우선 비교할 실행 | 고정할 항목 |
|---|---|---|
| 조인 전에 선택도와 길이를 알면 달라지는가 | `cf → stats`, `cf_resume → stats_resume` | 같은 SQL 탐색, 제출 순서, 요청 묶음, 현재 스텝 DP |
| 희소 필터 뒤의 대기 시간을 분포로 평가하면 도움이 되는가 | LEP-3·4·5의 `mean → risk` | 완료한 묶음까지의 통계, 동일 후보 집합 |
| 어느 비교를 아예 생략할 수 있는가 | `cf → cf_gate → cf_resume` | 같은 KV 정책과 사전 통계 |
| 실행 순서를 양쪽에 전부 주어도 복원 계획이 유리한가 | `matched → joint`, `matched_resume → joint_resume` | 같은 순서·후속 작업 예측·중단 규칙·신청한 ID 및 묶음 |
| 파일럿과 재개 비용을 넣어도 효과가 남는가 | `joint_resume → joint_pilot`, `joint_resume → joint_priced` | 첫 32문서 전수 검사 비용 포함, 재개 단가는 별도 보정 |

CacheFlow 대조군은 [논문 v2 §3.2](https://arxiv.org/html/2604.25080v2#S3.SS2)를 독립 구현한 [동적 계획](../src/lore/vllm/conditional/plan.py)이다. 큰 배치는 절감량을 양자화하고 두 끝점을 다시 평가한다. 논문 저자의 바이너리 성능으로 인용하지 않는다. SQL은 QUAIL-B 0.7.0의 실제 계획·테이블·프롬프트를 사용하는 전용 실행기에서 실행한다. Quail 본체의 샘플러를 호출하지 않는다. 기존 LORE 기본 커넥터, 다른 질의 엔진, 원고의 저장 실험은 이 실행의 대상에서 제외한다.

## 2. 깨끗한 작업 트리와 입력

Linux x86-64, Python 3.12, 단일 H100 80GB급, 로컬 SSD, vLLM 0.29.0, Qwen3-14B BF16 기준이다. 다른 사람이 쓰는 작업 트리나 KV 저장소를 재사용하지 않는다. 논문 저장소 인계서의 고정 커밋을 `LORE_REV`로 받았다면 해당 커밋을 사용한다. 아래 환경 변수는 같은 셸에서 유지한다.

```bash
git clone git@github.com:min-guk/LORE.git LORE-joins
cd LORE-joins
git fetch origin main
git switch --detach "${LORE_REV:-origin/main}"
git rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmarks/conditional_joins/requirements.txt
python -m pip install --no-deps -e .
export PYTHONPATH="$PWD/src:$PWD"
export NODE="$PWD/benchmarks/conditional_joins/node.sh"
export ROOT="${JOIN_ROOT:-$HOME/lore-join-runs}"
export JOIN_LABELS="${JOIN_LABELS:-$HOME/.cache/quail-b}"
export JOIN_TABLES="${JOIN_TABLES:-$ROOT/tables/sf0.1}"
export JOIN_MODEL="${JOIN_MODEL:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18}"
mkdir -p "$ROOT"
df -h "$ROOT"
```

필요하면 위 명령 전에 `JOIN_ROOT`를 로컬 NVMe 경로로 지정한다. 기존 환경이 있으면 버전과 `python -c 'import lore; print(lore.__file__)'` 경로를 확인하고 설치 단계는 건너뛴다. 체크아웃 바깥에 실행 결과를 둔다. 테이블 원본의 파일 해시를 검사하므로 Parquet을 다시 인코딩하면 안 된다.

```bash
# 기본 추론에 필요한 테이블과 계획 확인
CUDA_VISIBLE_DEVICES="" python -m benchmarks.conditional_joins.prepare

# CPU 검산과 controlled 실험까지 진행할 때
CUDA_VISIBLE_DEVICES="" python -m benchmarks.conditional_joins.prepare --with-labels

# 공개 캐시에 파일이 없으면 필요한 명령에 --download 추가

# 해당 리비전의 모델이 없는 노드에서만 사용
# export JOIN_MODEL="$ROOT/Qwen3-14B"
# python -c 'from huggingface_hub import snapshot_download; import os; snapshot_download("Qwen/Qwen3-14B", revision="40c069824f4251a91eefaf281ebe4c544efd3e18", local_dir=os.environ["JOIN_MODEL"])'
```

`prepare`는 12개 질의의 계획과 테이블 해시를 검사한다. `--with-labels`가 있으면 평가 라벨 컬렉션 `gt_349c059f13738eaeb76d230361f3c219`의 템플릿도 검사한다. 사전 통계 출처는 `gt_77bb8b128743a79aedddaa24c808c3f8`이다. 두 컬렉션의 독립성을 가정하지 않는다. 모델 파일이나 라벨 원문은 Git에 포함하지 않았다.

## 3. GPU를 쓰기 전에

```bash
CUDA_VISIBLE_DEVICES="" python -m benchmarks.conditional_joins.verify
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_conditional_joins.py tests/test_join_defaults.py tests/test_join_execution.py tests/test_join_restoration.py tests/test_workload_planner.py
"$NODE" plan "$ROOT/smoke" smoke
"$NODE" check "$ROOT/smoke" smoke

# 저장 라벨을 준비한 경우에만 실행
"$NODE" cpu "$ROOT/smoke" smoke
"$NODE" cpu "$ROOT/lep5" LEP-5
"$NODE" cpu "$ROOT/fev7" FEV-7
```

`plan`은 명령만 출력한다. `plan … --compare`는 CPU 검산과 두 추론 조건을 모두 보여준다. `check`는 GPU를 숨기고 입력과 설치 상태를 확인한다. `cpu`는 추가로 정답을 전수 재생하고 기본 계획과 대조한다. `cpu … --compare`는 축소 4개, 단일 8개, 다중 11개 계획을 재생한다. 다중 조인의 추가 2개는 파일럿이다. `local_files_ready`가 거짓이어도 토크나이저와 설정 파일이 있으면 CPU 재생이 가능하다. GPU 단계에서는 가중치 8개와 인덱스, 로컬 저장 공간, vLLM 버전을 다시 검사한다.

| 선택자 | 입력 규모 | 대략적인 BF16 KV 용량 |
|---|---|---:|
| `smoke` | FEV-7의 테이블당 앞 32행, 서로 다른 정렬 prefix 11개 | 0.058 GB |
| `FEV-7`, `FEV-8` | 각각 110개 prefix | 각각 0.582 GB |
| `LEP-3`, `LEP-4`, `LEP-5` | 희소 필터와 후속 조인 | 17.74, 17.74, 22.61 GB |
| `FEV-9` | 필터가 있는 3간선 경로 | 21.65 GB |
| `CUAD-13`, `CUAD-14` | 긴 계약서 | 각각 54.56 GB |
| `IMDB-8`, `IMDB-9`, `IMDB-10` | 각각 4,995개 prefix | 각각 252.39 GB |
| `BIO-4` | 긴 문서 두 분기 | 333.85 GB |
| `all` | 12개 질의에 공통으로 저장하는 prefix 6,849개 | 685.06 GB |

용량은 10진 GB로 헤더를 포함한다. 모델·메타데이터·로그 공간을 별도로 둔다. 여유 공간 검사는 KV 외 2 GiB를 더 요구한다. `single`은 단일 조인 5개, `multi`는 다중 조인 7개다. 같은 작업 폴더에서 질의 선택자를 바꾸지 않는다. 같은 입력을 여러 질의가 쓸 때는 묶어서 실행하면 KV를 한 번만 저장한다.

## 4. 할당된 GPU에서만 실행

스케줄러가 설정한 `CUDA_VISIBLE_DEVICES`를 유지한다. 값이 없거나 여러 장이면 실행기가 중단된다. 다른 노드의 장치 번호를 복사하지 않는다. 같은 장치에서 보정과 추론을 순서대로 진행한다.

```bash
printf '%s\n' "${CUDA_VISIBLE_DEVICES:?set by the GPU scheduler}"
"$NODE" gpu "$ROOT/smoke" smoke
"$NODE" live "$ROOT/smoke" smoke
"$NODE" report "$ROOT/smoke" smoke
```

`gpu`는 별도 프로세스에서 APC를 초기화하며 prefill 계수를 맞춘 다음 BF16 KV를 생성한다. 로컬 파일 집합과 단일 문서 부분 읽기를 따로 재고 작은 쪽의 처리량을 고정한다. 보정값은 엔진·계획기에 동일하게 전달한다. 시간 측정 전에 읽기 전용과 혼합 경계를 검사한다. DP 대조군을 선택한 경우 현재 스텝 DP도 점검한다. GPU로 읽은 KV 비트를 파일의 값과 대조하고, 읽기와 계산의 레이어 토큰 합을 검산한다.

`live/main/summary.csv`에서 `candidate=joint_resume`과 실행 시간, 호출 수, 결과 행 수를 확인한다. 단독 실행의 `speedup`은 비어 있다. 라이브 단독 실행은 독립 정답이 없으므로 `valid`도 비워 둔다. 동일 폴더에서 기존 4개 계획을 비교하려면 아래 명령을 쓴다. `controlled`에는 `cpu` 결과가 필요하다.

```bash
"$NODE" controlled "$ROOT/smoke" smoke --compare --tag matrix --trials 1
"$NODE" live "$ROOT/smoke" smoke --compare --tag matrix --trials 1
"$NODE" report "$ROOT/smoke" smoke --mode controlled --tag matrix
```

**첫 판정 기준**은 `controlled/matrix/summary.csv`에서 모든 비교가 유효하고 아래 수치를 재현하는 것이다. `smoke` 결과는 본실험에서 제외한다.

| FEV-7 축소 입력 | 비교 수 | 출력 행 수 | 재개 수 |
|---|---:|---:|---:|
| `cf` | 2,048 | 737 | 0 |
| `cf_resume`, `matched_resume`, `joint_resume` | 1,264 | 737 | 6 |

`controlled`도 실제 추론을 모두 실행한다. 매 호출이 끝난 뒤에만 저장 라벨로 분기를 결정하고 모델 응답과의 차이를 `label_disagreements`에 센다. `live`는 실제 응답으로 분기한다. 이때 737행을 요구하지 않는다. 비교 실험에서 같은 반복의 `cf`와 결과를 대조한다. live 결과가 다르면 해당 비교의 속도비를 비우고 실패로 종료한다.

## 5. 본실험과 비용이 추가되는 변형

```bash
"$NODE" gpu "$ROOT/lep5" LEP-5
"$NODE" controlled "$ROOT/lep5" LEP-5 --compare --tag matrix --trials 5
"$NODE" live "$ROOT/lep5" LEP-5 --compare --tag matrix --trials 5
"$NODE" gpu "$ROOT/fev7" FEV-7
"$NODE" controlled "$ROOT/fev7" FEV-7 --compare --tag matrix --trials 5
"$NODE" live "$ROOT/fev7" FEV-7 --compare --tag matrix --trials 5
```

전체 실행 전에 한 번의 실행 시간과 저장 공간을 확인한다. `--compare`의 단일 조인 8개, 다중 조인 9개 비교군은 반복당 수백만 번의 실제 모델 호출을 요구할 수 있다. 한 질의씩 같은 절차를 적용하거나 `single`, `multi`, `all`을 쓴다. 논문용으로는 실행 순서가 한 주기를 돌도록 비교군 수의 배수로 반복하는 편이 좋다. 한 번 끝난 설정을 바꿀 때는 새 `--tag`를 준다. `--arms`와 `--compare`는 함께 쓸 수 없다. 비교군을 직접 두 개 이상 지정할 때는 `cf`를 포함한다.

메모리가 부족할 때만 새 작업 폴더에서 `gpu`, `controlled`, `live`에 같은 `--cpu-offload-gb 16`을 지정한다. 해당 결과는 `weight_offload_diagnostic`으로 구분하고 GPU 상주 성능 표에서 제외한다. GPU UUID, 드라이버, 컨테이너, CPU 제한 또는 오프로딩 설정이 바뀌면 다시 보정한다.

```bash
"$NODE" controlled "$ROOT/fev7" FEV-7 --tag pilot --trials 5 \
  --arms cf joint_resume ordered_pilot joint_pilot
# 독립적으로 측정한 문서 한 건당 재개 추가 비용을 마이크로초 단위로 지정한 경우
"$NODE" controlled "$ROOT/fev7" FEV-7 --tag priced --trials 5 \
  --arms cf joint_resume ordered_priced joint_priced --resume-us "${RESUME_US:?provide independent measurement}"
```

`cf`는 현재 스케줄러 스텝의 suffix를 본다. `stats`는 같은 DP에 해당 문서의 현재 제출 묶음 밖 예상 작업을 첫 요청에서 한 번 추가한다. `ordered`는 총량 기준 순서를, `matched`는 공동 계획의 문서 순서까지 대조군에 제공한다. `joint`는 문서별 레이어 경계를 직접 전달한다. 정렬은 제출 순서에 적용되고 vLLM의 스케줄러가 실제 스텝을 구성한다.

`online`은 지나간 묶음에서 도달한 필터만 갱신한다. `mean`은 확장 후보를 평균으로 평가한다. `risk`는 예상 생존 문서가 한 개 이하일 때 같은 후보의 기대 대기 비용 구간을 검사한다. `gate`는 첫 분기를 완주한다. `resume`은 8쌍 묶음에서 첫 매치를 발견하면 반대쪽을 검사하고 양쪽이 살아 있는 문서의 나머지 비교를 모두 수행한다. `pilot`은 첫 32개 문서의 두 분기를 전부 처리한 후 방향을 갱신한다. `priced`는 외부에서 준 재개 단가까지 포함해 방향과 중단 여부를 고른다. 이 단가는 계획에만 쓰며 실제 시간에 중복 합산하지 않는다.

## 6. 결과 해석과 장애 복구

- 매 반복에서 비교군 순서를 순환한다. 매 실행 전 APC를 리셋하고 해당 작업 폴더의 KV 파일에만 `POSIX_FADV_DONTNEED`를 요청한다. OS의 완전한 콜드 캐시를 보장하지 않는다. GPU 페이지를 강제 고정하지 않는다. `resume_resident / resume_checked`는 재개 요청 시점에 정렬된 prefix 전체가 APC에 있는 비율이다.
- `seconds`는 실행기 구성부터 마지막 검사까지의 경과 시간이다. 계획, 요청 구성, 모델 호출, 분기, 고정 라벨 조회를 포함한다. 입력 준비, 보정, KV 구축, 결과 증명용 해시와 카디널리티 계산은 제외한다. 대규모 결과를 실제 행으로 펼치는 시간과 GPU 유휴 시간은 별도 계측이 필요하다. `read_union_s`는 호스트에서 관찰한 읽기 구간의 합집합이다.
- 각 결과를 구성하는 유효 간선의 ID 쌍 전체와 중복을 보존한 행 수를 검산한다. 동일 텍스트의 다른 ID를 합치지 않는다. `matched` 등 동일 제출을 요구하는 쌍은 연산자·단계·ID 순서·묶음의 해시도 대조한다. 측정값은 `baseline_s / candidate_s`의 반복별 비율의 중앙값이다. 5회 이상이면 반복 쌍을 재표집한 95% 구간을 덧붙인다.
- `$WORK/{controlled,live}/$TAG/`에 `config.json`, `audit.json`, `worker.jsonl`, 질의·반복·비교군별 JSON과 `.trace.json`, `summary.csv`, `summary.json`이 남는다. `.trace.json`은 묶음 계획과 호출 시간이다. `worker.jsonl`은 각 복원 스텝과 재개 시점 관측이다. 원문, 모델, `kv/`를 제외하고 이 폴더와 상위 `calibration.json`, `store.json`을 전달한다. CPU 검산을 했다면 `cpu.json`도 포함한다.
- 같은 설정으로 재실행하면 완료된 비교군의 JSON을 건너뛴다. 빌드 중 중단되면 같은 `gpu` 명령이 KV와 메타데이터가 모두 있는 문서를 건너뛰고 파일을 검증한다. 손상된 파일, 환경 변경, GPU UUID 변경, Git 커밋 변경에는 새 작업 폴더를 쓴다. 누락·불일치가 남으면 결과를 논문에 옮기지 않는다. `report`는 모델을 띄우지 않고 저장된 결과만 다시 집계한다.

**해석의 한계** 7개 다중 조인의 고정 라벨 기준은 전수 1,610,803쌍, 한쪽 완주 1,457,310쌍, 중단·재개 1,415,775쌍이다. [전체 CPU 증빙](../benchmarks/conditional_joins/results/executor.json)과 [축소 증빙](../benchmarks/conditional_joins/results/smoke.json)을 참고한다. 비교 수 감소와 GPU 시간 개선을 따로 보고한다. 이 경로가 다루는 질의는 ID 투영을 하는 이항 내부 조인과 길이 2·3의 특정 조인 트리다. 일반 DAG, outer join, 결과 순서를 요구하는 LIMIT, 압축 KV, 다중 GPU에 대한 보장은 없다.
