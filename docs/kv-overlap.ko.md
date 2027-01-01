# LORE의 문서 복원 계획과 실행 검증

## 적용 경로

이 실험은 BF16 KV를 BF16E8로 무손실 압축한다. 파일은 NVMe에 보관하고 CPU 고정 메모리로 읽는다. 업로드 버퍼는 GPU에 확보한 임시 공간이다. 백그라운드 복사가 끝나면 CPU 공간을 다음 파일에 돌려줄 수 있다. GPU 공간은 KV를 모델의 페이지에 복원한 뒤 반환한다. 사전 업로드 횟수와 실제 복원 횟수는 다를 수 있다.

Quail과 vLLM에서 LORE를 실행할 때 별도의 모드 지정은 필요 없다. 저장소에서 복원하려면 현재 환경에서 측정한 프로파일이 필요하다. 벤치마크는 프로파일을 확인하고 필요할 때 새로 측정한다.

| `LORE_KV_OVERLAP` | GPU 사전 업로드 | 비용 계산 | 실행 제어 |
|---|---|---|---|
| `auto` (기본) | 문서 크기와 가용 HBM에 맞춤 | 유한 버퍼, 읽기 중단과 복사 시간 반영 | 엔진별 순서와 허용량 조정 |
| `all` | 동일한 동적 할당 | 읽을 수 있는 파일 전체를 강제로 선택 | 기존 순서 유지, 계산 전환 금지 |

`LORE_KV_PLAN=all`로도 전체 로드를 강제할 수 있다. CacheFlow 계획 비교와 외부 선택기는 동적 버퍼를 공유하되 각 실험의 정책을 유지한다. `QUAIL_KV_UPLOAD_GB`를 주면 명시한 십진 GB가 우선하며, 0으로 설정하면 비동기 사전 업로드를 끈다. 이 설정과 별개로 선택한 파일은 동기 복원할 수 있다. `LORE_KV_OVERLAP_PATH`는 실험 드라이버가 한 실행기 안에서 쿼리 사이에만 모드를 바꾸기 위해 쓰는 로컬 JSON 경로다.

## 크기와 시간 계산

- 현재 읽을 파일의 바이트 크기를 사용한다. vLLM에서는 최초 요청이 하나뿐일 수 있어 로컬 저장소 매니페스트에서 가장 큰 두 파일의 크기도 참고한다.
- GPU 여유 공간에는 기존 업로드 공간을 한 번 더해 교체 가능성을 반영한다. vLLM 지속형 버퍼는 PyTorch 예약분 중 활성 블록과 분할된 비활성 블록을 제외한 공간도 반영한다. 드라이버 수준 여유량만 보았을 때 반복 실행 중 버퍼가 사라지는 현상을 피하기 위해서다.
- GPU 전체의 6%와 가용량의 45% 중 큰 값을 계산용으로 남긴다. 나머지의 60%까지 두 개의 큰 파일을 수용하는 크기를 목표로 한다. 가능한 최소 할당량은 64 MiB다. 이 비율은 안전 여유를 위한 설계값이다. 개별 파일을 수용하지 못하거나 할당에 실패하면 해당 복원은 사전 업로드를 건너뛴다.
- 계획기는 파일을 읽기 전에 고정 메모리의 반환 시점을 확인한다. 사전 복사 시에는 DMA 완료 시각, 일반 복원 시에는 복원 완료 시각까지 점유한다. 비어 있는 영역의 합을 이용하므로 실제 할당 단편화와 순서가 뒤바뀌는 동시 읽기는 근사한다. `read_stops_s`는 예상 중단 구간을 32개까지 저장하고 `buffer_gap_s`에는 모두 합산한다.
- 전체 로드, 실측 비용으로 고른 문서 집합(`calibrated`), 전체 재계산을 항상 비교한다. 독립 파일은 바이트당 절감 시간으로 정렬한다. 파일이 32개 이하면 모든 절단점을, 더 많으면 실측 비용으로 고른 문서 수 근처와 분위수를 살핀다. 실제 저장 의존성이 있는 경우 조상 복원을 우선한다. 같은 집합은 한 번 계산한다. 전체 로드가 고정 메모리에 들어가지 않는 경우 해당 점수는 비워 두고 강제 실험에서는 실패시킨다. 최적성 보장은 없다.
- Quail은 StageExecutor의 대기열 순서를 직접 바꾸고 각 프리필 패스의 토큰 여유량을 현재 빈 버퍼와 측정 속도에 맞춘다. vLLM은 엔진이 정한 토큰 예산과 실행 중인 프리필의 점유를 반영한다. 커넥터는 외부 KV 읽기 순서와 새 요청의 허용만 제어한다.
- `all`은 대조군이다. `auto`에서 전체 로드를 선택해도 실행 순서가 달라질 수 있다. 실제 로드 수, 사전 업로드 수, 대기 시간과 읽기 순서를 함께 비교한다.

## 반복 실행

Quail용 패치는 KV 재사용 포크 `1592e720feb686cde91919a0c389d6aa28501060`의 StageExecutor가 대상이다. 실험에는 해당 포크의 네이티브 확장 및 LORE 위임 모듈을 사용했다. 일반 vLLM 실행에는 이 패치가 필요 없다.

```bash
repo="$PWD"
git -C "$QUAIL_ROOT" apply --check "$repo/integrations/quail_stage/buffer-scheduling.patch"
git -C "$QUAIL_ROOT" apply "$repo/integrations/quail_stage/buffer-scheduling.patch"
export PYTHONPATH="$repo/src:$repo:$PYTHONPATH"
export LORE_SRC="$repo/src"
export LORE_HYBRID_PINNED_BUDGET_BYTES=4294967296
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONHASHSEED=0
```

아래 예시는 Qwen3-14B 로컬 체크포인트와 QUAIL-B SF 0.1의 RUNS-1 앞 16행을 사용한다. `ROOT`는 새 결과 경로, `DATA`는 Parquet 디렉터리, `LABELS`는 정답 경로다. 각 `SHARDS` 값은 서로 겹치지 않는 전용 NVMe 디렉터리들의 콜론 구분 목록이다. 미리 디렉터리를 만든다. 네이티브 실험과 vLLM의 측정 구간이 겹치지 않게 실행한다.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$QUAIL_ROOT:$PYTHONPATH" \
  LORE_KV_SHARD_DIRS="$QUAIL_SHARDS" python -m benchmarks.overlap_quail \
  --model "$QWEN" --data "$DATA" --out "$ROOT/quail" --store "$QSTORE" --rounds 4

export CUDA_VISIBLE_DEVICES=1 LORE_KV_SHARD_DIRS="$VLLM_SHARDS"
common=(--suite quailb --groups RUNS --model "$QWEN" --data "$DATA"
        --labels "$LABELS" --store "$VSTORE" --out "$ROOT/vllm"
        --chunk 512 --queries RUNS-1 --preview 16)
python -m benchmarks.run_hybrid "${common[@]}" --mode materialize_lore
python -m benchmarks.run_hybrid "${common[@]}" --overlap-rounds 4
python -m benchmarks.run_hybrid "${common[@]}" --mode recompute
python -m benchmarks.overlap_report --rounds 4 --quail "$ROOT/quail" --vllm "$ROOT/vllm" --out "$ROOT/text"
```

SemBench의 EComm-Q13은 Qwen2.5-Omni-7B 모델과 전용 저장소를 사용한다.

```bash
export CUDA_VISIBLE_DEVICES=0 LORE_KV_SHARD_DIRS="$SEM_SHARDS"
media=(--suite sembench --groups EComm --model "$OMNI" --data "$SEM_DATA"
       --store "$SSTORE" --out "$ROOT/ecomm" --chunk 512 --queries EComm-Q13)
python -m benchmarks.run_hybrid "${media[@]}" --mode materialize_lore
python -m benchmarks.run_hybrid "${media[@]}" --mode recompute
python -m benchmarks.run_hybrid "${media[@]}" --overlap-rounds 4
python -m benchmarks.overlap_report --rounds 4 --query EComm-Q13 --vllm "$ROOT/ecomm" --out "$ROOT/media"
```

## 판독 방법

환경과 소스가 바뀌면 vLLM 벤치마크는 GPU, 체크포인트, 런타임, 저장 장치, 복사 대역폭과 두 코덱을 다시 프로파일링한다. Quail 드라이버는 새 실행마다 독립적으로 네이티브 프리필, 저장, 읽기, 복원과 하드웨어를 측정한다. 프로파일링과 최초 KV 생성은 쿼리 시간에서 제외한다.

0회차는 워밍업이다. 위 예시의 4회는 기본 계획과 강제 전체 로드의 실행 순서를 매회 뒤집어 각각 두 번씩 먼저 실행한다. `--overlap-rounds`를 생략하면 기본 계획으로만 실행한다. 재계산 기준은 별도로 한 번 실행한다. 매회 기존 KV 상주 상태를 지우고 저장 파일에 `POSIX_FADV_DONTNEED`를 요청한다. 커널의 캐시 제거는 보장되지 않아 프로세스와 장치의 물리 읽기 바이트도 기록한다.

일반 파일, 접두사, 슬랩과 여러 범위의 로컬 버퍼 읽기는 진행량을 관측할 때 최대 16 MiB마다 실제로 받은 바이트를 기록한다. 파일 하나를 읽는 동안에도 계획기가 진행 상황을 볼 수 있어, 대용량 문서의 읽기 시간을 무응답 시간으로 잘못 세지 않는다.

실제 읽기 공백은 모든 읽기 스레드에서 파일을 읽은 시간 구간을 합친 뒤 첫 읽기와 마지막 읽기 사이의 빈 시간을 더한 값이다. 스레드별 슬롯 대기를 단순히 더하면 중복이 생긴다. 실측 공백에는 스케줄러 지연도 포함된다. vLLM의 예측은 요청 묶음별 합계라서 묶음이 겹치는 쿼리의 전체 경과 시간과 차이가 날 수 있다.

`summary.csv`의 `median_paired_speedup`은 각 회차의 강제 전체 로드 시간을 해당 모드 시간으로 나눈 값의 중앙값이다. `summary.csv`는 시간의 중앙값과 범위, `trials.csv`는 실제 바이트와 개별 계획, `controls.json`은 기준 쿼리 시간과 결과 해시를 담는다. RUNS-1 표본은 입력 ID, 필터 판정, 순서를 무시한 행과 순서가 있는 행의 해시를 확인한다. SemBench 필터는 코퍼스, 결과 행을 두 방식으로 해시하고 달라진 ID를 기록한다. 재계산과의 일치는 정답 정확도와 구분한다.
