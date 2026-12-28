# 논문 실험 재현 현황

**전체 실험의 무회귀 판정을 보류한다.** 초기 분리본은 `351c500`이며 현 통합본은 추가 GPU 경로를 포함한 `f6e1ff1`에 수정 사항을 적용했다. 이전 16개 테스트는 작은 모델과 어댑터 동작을 검사했다. 논문에서 사용한 모델, 입력, GPU, 저장소와 비교 엔진을 함께 실행한 기록은 없었다.

이 검증에서 성능 무회귀란 동일한 워크로드에서 기존 구현과 독립 구현의 출력을 먼저 대조하고, 이후 쿼리별 실행 시간과 메모리 한도를 확인하는 것이다. 기존 LORE가 재계산보다 빠른지와 독립 구현으로 옮긴 후 느려졌는지는 서로 다른 질문이다. 전자의 예로 원고 보관 자료에서 QUAIL-B 85개 중 S3 LORE 시간이 재계산보다 긴 쿼리는 50개다. 이 숫자만으로 독립 구현의 성능을 판단할 수 없다.

## 직접 확인한 범위

- [RTX A5000 QCOL2 실측 및 오버헤드 제거 재검증](a5000.ko.md): Qwen3-4B BF16으로 `SUPPORT-1`, `SUPPORT-2`, `CUAD-5` 1,717건의 QCOL2 복원과 추론을 측정했다. 호스트·리드아웃 오버헤드 제거 후 6회 합산 기준(`pooled_passed: true`) 세 쿼리 모두 원본 대비 실행 시간(`-0.09%`, `-0.12%`, `-9.99%`)과 피크 메모리가 감소했고 로짓 해시는 100% 일치했다(단일 순서 3회 최댓값·중앙값 수 ms 지터로 인해 무관용 `passed`는 `false` 유지). HF `sdpa`와의 16건 차이도 커널 스택 및 배치 GEMM/분할 LSE BF16 반올림 요인으로 분해했다.
- [2×NVIDIA H100 PCIe 80GB 코덱·다중 GPU·순정 vLLM V1 검증](h100.ko.md): Quail 미설치 격리 환경(`quail_loaded: false`)에서 46개 CUDA 회귀 테스트 통과, LORE Table 4 GPU `nvCOMP` ANS + 융합 1-Pass Paged 복원(`597.7 GB/s` QUAIL-B, `560.0 GB/s` SemBench, `703.0 GB/s` `fp32` GDN), 두 장의 H100 위 실제 `Qwen3-8B`(`bf16z`, `bf16zc`) 및 `Qwen3-4B-FP8`(vLLM + FA3 + Hopper DeepGEMM) Q1~Q7(`CLORE-MG`, `CLORE-PP`, `pilot_crc`, `HBMLayerSlabCache` 포함) 통과, 그리고 순정 `vLLM 0.33.0` + `LOREKVConnectorV1`·`CLOREKVConnectorV1` 종단간 저장·교차 질의 복원 토큰 100% 일치를 확인했다.

아래 CPU 기록은 위 두 GPU 검사와 별개다.

| 검증 | 결과 | 해석 한계 |
|---|---|---|
| [QUAIL-B](validation/quailb-oracle.json) | sf0.1의 11개 컬렉션, 85개 Substrait 계획, 67개 레이블 세트. 78개는 채점 대상 행이 일치했고 7개는 조인에 들어가는 각 문서 쌍 집합이 일치했다. | 저장된 정답을 모델 자리에 입력했다. 기준 채점기가 제공하는 관계 연산과 집계도 사용한다. 추출 문자열의 span F1, 실제 모델 정확도 및 속도는 포함하지 않는다. |
| [SemBench](validation/inventory.json) | 5개 시나리오의 55개 쿼리에서 입력, 순서와 중복을 포함한 결과 11,254행, 호출 29,786건이 양쪽 런타임에서 일치했다. | 원본 이미지와 오디오를 사용해 입력을 구성하고 같은 결정적 모의 추론기를 사용했다. MMQA-Q2b 호출 수는 모의 2,620건, 원고 2,607건이다. |
| [비용 플래너](validation/plan.json) | 문서 길이 표본 2,100개, 워밍업 1회 및 측정 5회. CPU 중앙값 3.367초에서 72.1ms로 감소했다. 선택 순서와 예상 비용을 포함한 전체 계획 해시가 같다. | 약 46.7배는 계획 수립만의 측정값이다. 저장 바이트는 8B 프로파일의 추정치이고 계층은 S3, NVMe, DRAM 순환 배정이다. 실제 I/O와 모델 실행은 포함하지 않았다. |
| [코덱](validation/codec.json) | 원고의 지수 분포에서 샘플링한 16층 × 512토큰 입력에서 8개 형식·변환 조합이 원래 비트와 일치했다. | CPU C++ rANS 측정이다. 22개 모델 사양 파일을 읽은 것과 실제 가중치 22개를 실행한 것은 구분한다. |
| [다중 토큰 및 SQL](../tests/test_paper_parity.py) | 4층 소형 모델, 문서 3개, 각 6토큰. BF16 및 BF16ZC에서 AR와 자기추측 디코딩의 결과가 재계산과 일치했다. 한 토큰과 여섯 토큰의 웨이브당 읽기 바이트가 같았다. 트라이와 술어 중단, 프레임, 혼합 길이 및 메모리 경계를 검사했다. | 장문 GPU 처리량, 호스트 캐시 사용량과 서비스 지연은 별도 검증 대상이다. |

다단계 조인의 검증은 모든 별칭의 ID를 반환하는 필터와 조인으로 한정된다. 각 별칭별 필터를 적용한 뒤 간선별로 허용된 ID 쌍을 정렬해 공식 결과와 비교한다. 각 간선이 같으면 자연 조인의 결과도 같다. DuckDB로 최종 행 수를 계산했다. IMDB-9의 127,710,136행을 모두 Python 객체로 변환할 필요가 없다.

## 추가 통합 검사

[합성 입력 실행](validation/clore-cpu.json)은 8층 BF16 모델, 문서 24개, CPU 작업자 두 개를 사용했다. 문서 네 개에서 여섯 토큰씩 매번 전체 문맥을 다시 계산하고 열 기반 AR, 자기추측, 트라이 및 파이프라인 분할 결과와 비교했다. 모든 토큰이 같았다. 별도의 18문서 입력으로 작업자 두 개의 동시 실행을 5회 반복했다. 이 검사는 실제 다중 GPU, 24문서의 실데이터, 네트워크 I/O 또는 물리 GPU OOM을 재현하지 않는다.

- BF16 점수가 같을 때 트라이가 등록 순서를 따라 다른 토큰을 골랐다. 후보를 토큰 ID 순서로 정렬해 전체 어휘의 argmax와 동점 규칙을 맞췄다.
- 동시 디코더가 호스트 버퍼를 공유해 다른 프레임을 덮어쓰던 경로에서 Zstd 오류를 재현했다. 레이어와 전송 버퍼의 소유권을 디코더마다 분리했다. 동시 작업 수에 따른 실제 호스트 메모리 증가와 GPU 처리량은 추가 측정이 필요하다.

## Qwen3-4B 실제 입력 검사

[`paper-parity` 브랜치 `a761e90`의 Qwen3-4B 결과](validation/qwen.json)는 QUAIL-B 공식 프롬프트 세 개를 사용했다. SUPPORT-1과 SUPPORT-2는 조건을 만족하는 첫 문서와 첫 쌍, CUAD-5는 CPU 검사를 위해 가장 짧은 문서를 선택했다. 첫 토큰 ID는 양쪽 모두 `[8214, 7833, 8214]`, 참·거짓 판정은 `[true, false, true]`였다. 원문 전체를 Hugging Face 모델에 입력한 결과와 QCOL2에서 복원해 남은 토큰을 처리한 결과를 대조했다. 조기 종료는 껐다. 36개 레이어에서 캐시 31,942,176바이트를 읽었다.

로짓 절댓값 차이는 최대 0.342285, 평균 0.049932였다. 모델은 로컬 Qwen3-4B-FP8 체크포인트를 CPU에서 BF16으로 변환했다. 같은 문서 세 개에서 두 경로의 판정이 일치했다는 결과로 한정한다. 참조 레이블에 대한 F1, 장문 처리량, FP8 커널의 수치 및 속도는 여기서 평가하지 않았다.

[통합본의 추가 실행](validation/qwen-integrated.json)은 같은 SUPPORT-1 입력 한 건을 4개 CPU 스레드로 다시 검사했다. 두 경로의 첫 토큰은 8214, 판정은 `true`, 최대 로짓 차이는 0.273438였다. 앞의 세 건과 중복되는 표본이다.

## 원고와 기준 자료

원고는 KVReuse `bfde907`의 로컬 작업본과 CLORE `550835f`를 기준으로 읽었다. [인벤토리](validation/inventory.json)에 실제 데이터 파일 SHA-256을 기록했다. 기준 코드 경로는 `quail-kv-reuse-only`의 `6a14bf87` 로컬 작업본과 `quail-clore-hybrid`의 `9c11014` 로컬 작업본이다.

- KVReuse `data/aws_final_metrics.json`의 Qwen3-4B-FP8 85개와 Qwen2.5-Omni-7B 55개를 분리했다. 쌍으로 F1이 존재하는 QUAIL-B 64개 중 WRENCH-3, BIO-3, BIO-4, IMDB-10, REL-AGENT-2의 두 값이 다르다. 나머지 21개에는 이 방식으로 대조할 F1 쌍이 없다.
- `data/projected_v3_estimates.json`에는 14B-BF16 등의 예상값이 포함돼 있다. 이를 기준선에서 제외했다. 별도 v3 실행 계획의 81개와 55개도 범위와 모델이 다르다.
- CLORE `data/columnar/*.json`의 최상위 배열에서 `runtime_s` 키가 있는 행 315개를 확인했다. 완료 285개, 실패 10개, 이전 프로파일 실패 20개이며 이 행들의 정확도는 누락되었거나 null이다. `data/aws_p5_h100_measured.json`의 28K·3.5GB 조건에도 실패한 `lore_qkv` 실행이 있다. 실패와 OOM은 별도 결과로 유지한다.

## 독립성 및 실행 경로

| 구성 요소 | 확인한 동작과 경계 |
|---|---|
| `lore.planner` | 별도 프로세스에서 Torch를 불러오지 않고 계획을 생성한다. 배포 패키지의 기본 설치에는 Torch 의존성이 있다. 실행 시간 모델은 실제 장치에서 보정해야 한다. |
| `CLOREEngine` | QCOL2를 직접 실행한다. 두 슬롯 상한은 프리픽스 작업 버퍼에 해당한다. 가중치, 디코딩 꼬리, 임시 버퍼, 선택적 캐시, 호스트 공간은 별도로 계산한다. 기존 열 기반 헬퍼에는 여전히 실행기 구조에 의존하는 코드가 있다. |
| vLLM | `CLOREWorker.execute_model`은 기본 실행기에 위임한다. 별도 RPC `execute_columnar_batch`가 열 기반 실행기 진입점이다. 커넥터의 기본 복원은 페이지로 진행된다. `wait_for_layer_load`는 명시적으로 연결된 콜백과 이벤트를 기다린다. 등록만으로 자동 레이어 복원이나 조기 종료가 적용되지 않는다. |
| LMCache | `lmcache`는 자체 청크 비교 모드이며 `lmcache_official`이 MP 커넥터를 선택한다. 헤더는 수신자가 구현한 경우에만 유효하다. `dispatch`에서 외부 KV를 사용하지 않는 백엔드를 명시적으로 지정해야 재계산을 강제할 수 있다. |
| SGLang 및 Quail | HiCache 어댑터의 로컬 왕복을 검사했다. SGLang 서버와 실제 요청을 주고받은 기록은 없다. QUAIL-B 워크로드 어댑터와 Quail 실행기에 적용하는 선택적 패치는 별개다. |
| 멀티모달 | 독립 CLORE SQL 백엔드는 텍스트를 처리한다. 이미지와 오디오의 실제 추론은 vLLM 경로가 필요하다. 기본 서빙 경로는 공개 `generate`를 사용한다. 과거 웨이브 버퍼링과 선택적 vLLM 가중치 로더는 내부 API에 의존한다. |

## 실험별 남은 검증

| 원고 | 기존 입력과 실행 경로 | 이 작업 트리에서 확인한 범위 | 무회귀 판정에 필요한 실측 |
|---|---|---|---|
| KVReuse Q1 | `bench/quailb.py`, SemBench, H100 p5.4xlarge | 85개 정답 재생, 55개 모의 결과 비교 | 4B-FP8 및 Omni 실추론, 기준 Quail·vLLM과 독립 엔진의 행, 시간, 피크 메모리 |
| KVReuse Q2 | `timelines_cuad5_4way`, `factors_h100_85q`, `h100_table4_full_ablations` | 플래너와 코덱 개별 검사 | 구성요소별 제거 실험, 타임라인, 동일 CUDA 커널 사용 확인 |
| KVReuse Q3 | 대역폭, 장애, GPU와 모델 규모 변화 | 합성 프로파일의 계획 검사 | 실제 S3 지연, 대역폭 제한, GPU 간섭 및 복구 시점 |
| KVReuse Q4 | 선택 저장, 지연 저장, write-through, TCO | 스트리밍 저장과 중복 제거, 오류 중단 검사 | 첫 질의 비용, 업로드 완료, 저장량, 재사용 횟수별 원가 |
| KVReuse Q5 | 비용 모델, TBP-ANS | 계획 해시, CPU 코덱 왕복 | 실제 KV 분포, nvCOMP, H2D와 페이지 산포, 예측 오차 |
| CLORE Q1 | `tools/bench_kv_columnar.py`, SUPPORT-1/2, CUAD-5 | sf0.1 QCOL2 연산자 세 개, A5000 BF16, tmpfs | 원래 모델 및 GPU에서 sf0.1/1.0, RAM·NVMe·모사 S3와 전체 SQL 경로 비교 |
| CLORE Q2 | `tools/bench_hbm_sweep.py` | 슬롯당 크기 상한과 초과 거부 | HBM 스윕, OOM 경계, 28K 장문, 총 GPU 메모리 |
| CLORE Q3 | 4B/8B/32B | Qwen3 BF16 텍스트 소표본 | 모델별 원래 양자화, 토크나이저, 길이 분포 및 하드웨어 |
| CLORE Q4 | 계층 프리페치, RoPE, 겹치기 | 레이어별 읽기, 독립 HF 대조 | I/O 겹침, GPU 타임라인, 호이스팅과 커널별 제거 실험 |
| CLORE Q5 | `tools/bench_hybrid_qcol.py` | 열 기반 AR와 자기추측 디코딩 | T=16–64, 선택 복원과 QCOL2→Paged 웨이브 및 롤링 성능 |
| CLORE Q6 | `bench_kalypso_clore_suite.py` | 라우터의 두 실행 경로와 순서 복원 | Kalypso·Stretto의 탄력적 메모리와 다중 질의 추적 |
| CLORE Q7 | `bench_clore_h100_suite.py`, `bench_a100_real_early_exit.py`, `bench_a100_real_multigpu.py` | 작은 모델의 조기 종료, 술어 및 트라이 중단 | 실측 위험도, S3 쓰기와 가지치기, 멀티모달, 2×A100 |

## 재현 명령

저장소 루트에서 실행한다. 검증 시 Python 3.12 환경을 사용했다. 새 환경에서는 `python -m pip install -e '.[dev,hf,vllm]'`로 설치할 수 있다. QUAIL-B 명령에는 벤치마크 패키지 `quail-b==0.7.0`도 필요하다. 아래 예시는 이미 설치된 벤치마크 전용 인터프리터를 사용한다.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
P="$PWD/.venv/bin/python"
QB=/mydata/quail-test/.venv/bin/python
D="$HOME/VLDB-Paper-KVReuse/data"
C="$HOME/VLDB-Paper-CLORE/data"
R=$(mktemp -d)
"$P" -m pytest tests
"$P" benchmarks/bench_clore_paper_suite.py --smoke-cpu --out "$R/clore-cpu.json"
"$P" benchmarks/plan_replay.py "$D/workloads/prefix_length_cdf.json"
mkdir "$R/base"
git archive 351c500 src | tar -x -C "$R/base"
PYTHONPATH="$R/base/src" "$P" benchmarks/plan_replay.py "$D/workloads/prefix_length_cdf.json"
"$P" benchmarks/multidtype.py --stats-json "$D/bf16_exact_29b_stats.json" \
  --models-dir /mydata/quail-kv-reuse-only/quail/specs/data/models \
  --layers 16 --tokens 512 --out "$R/codec.json"
PYTHONPATH=src "$QB" benchmarks/run_quailb.py --metrics "$D/aws_final_metrics.json" \
  --data /tmp/quailb_sf01_cache/sf0.1 --output "$R/qb.json"
"$P" benchmarks/run_sembench.py --mode mock --repeat 1 --warmup 0 --output "$R/standalone.json"
PYTHONPATH="/mydata/quail-kv-reuse-only:/mydata/quail-test/.venv/lib/python3.12/site-packages" \
  "$P" benchmarks/run_sembench.py --runtime reference --mode mock --repeat 1 --warmup 0 \
  --output "$R/reference.json"
"$P" benchmarks/paper_inventory.py --lore "$D" --clore "$C" \
  --replay "$R/qb.json" "$R/reference.json" "$R/standalone.json" > "$R/inventory.json"
```

다음은 같은 세 개 입력을 만들고 검사하는 명령이다. 원문을 포함하는 임시 파일은 공개하지 않는다.

```bash
DATA=/tmp/quailb_sf01_cache/sf0.1
MODEL=/mydata/hf-cache/hub/models--Qwen--Qwen3-4B-FP8/snapshots/96b30dc13593a244a5e59e84687309f53c375cfa
"$QB" benchmarks/prepare_binary.py --data "$DATA" --queries SUPPORT-1 SUPPORT-2 \
  --limit 1 --output "$R/first.json"
"$QB" benchmarks/prepare_binary.py --data "$DATA" --queries CUAD-5 \
  --shortest-filter --limit 1 --output "$R/short.json"
"$P" -c 'import json,sys
print(json.dumps(json.load(open(sys.argv[1])) + json.load(open(sys.argv[2]))))' \
  "$R/first.json" "$R/short.json" > "$R/three.json"
OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 HF_ENABLE_PARALLEL_LOADING=false \
  "$P" benchmarks/check_qwen.py "$MODEL" --input "$R/three.json"
"$QB" benchmarks/prepare_binary.py --data "$DATA" --queries SUPPORT-1 \
  --limit 1 --output "$R/one.json"
OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_ENABLE_PARALLEL_LOADING=false \
  "$P" benchmarks/check_qwen.py "$MODEL" --input "$R/one.json"
```

참조 런타임에만 기존 Quail 코드와 네이티브 모듈이 필요하다. QUAIL-B의 로컬 레이블 캐시는 `--cache`로 변경할 수 있고 다운로드된 버킷 미러에는 `--labels`를 쓴다. 실제 원문과 가중치는 저장소에 포함하지 않는다.

## 동일 조건 성능 비교

SemBench에서 같은 로컬 스냅숏과 저장소를 사용해 두 런타임을 별도 프로세스로 실행한다. 아래 변수는 실측 환경에 맞는 경로다. 셸의 `MODEL`은 경로 마지막 구성요소가 체크포인트 리비전인 디렉터리다. `PROFILE`에는 하드웨어별 측정 설정을 JSON 객체로 넣는다.

```bash
ARGS=(--mode lore --model "$MODEL" --revision "$(basename "$MODEL")"
      --tier nvme --store "$STORE" --profile "$PROFILE" --warmup 2 --repeat 20)
PYTHONPATH="$REFERENCE_PATH" "$P" benchmarks/run_sembench.py "${ARGS[@]}" \
  --runtime reference --output "$R/gpu-reference.json"
"$P" benchmarks/run_sembench.py "${ARGS[@]}" --output "$R/gpu-standalone.json"
.venv/bin/lore compare "$R/gpu-reference.json" "$R/gpu-standalone.json"
```

두 보고서의 전체 쿼리 집합과 순서, 입력 및 설정, 실행 횟수, 전체 결과 해시, 호출 수를 대조한다. 연산자 합계와 질의 전체 경과 시간에 대해 쿼리별 중앙값 및 최근접 순위 p95의 후보/기준 비율이 1 이하여야 한다. 또한 각 쿼리의 모든 반복 중 GPU 메모리 최대 관측값이 증가하면 실패한다. 종료 코드 0은 제공한 범위의 관측 통과, 1은 결과 또는 시간 회귀, 2는 비교 불가다. 모의 실행과 예상값은 비교할 수 없다. 워밍업 1회 이상과 동일한 측정 횟수 3회 이상을 요구한다. 반복이 적으면 p95가 최댓값이 되므로 실제 평가에는 반복 수를 늘리고 A/B 순서를 교차한다.

장치 0의 UUID를 사용해 NVML로 각 질의 시작과 끝, 실행 중 10ms 간격으로 장치 전체 사용량을 읽는다. vLLM 자식 프로세스와 다른 프로세스의 사용량도 포함하므로 단독 사용 GPU에서 측정한다. 샘플 사이의 순간 피크는 누락될 수 있다. 이 수집 코드를 A5000의 QCOL2 경로에서 실행했다.

도구는 OS 페이지 캐시를 강제로 비우지 않는다. 측정 전 vLLM 프리픽스 캐시 초기화 성공을 확인하며, LORE와 load-all은 전체 보고서에 외부 읽기 증거가 있어야 한다. 이 검사만으로 콜드 스토리지, 실제 LMCache MP 적중, 메모리 한도 또는 통계적 동등성이 증명되지는 않는다. 호스트 캐시 정책, S3 리전 및 계층, vLLM 설정, GPU 프로세스 메모리와 타임라인도 별도 기록한다. 같은 양자화와 GPU에서 나온 실행끼리만 비교한다.
