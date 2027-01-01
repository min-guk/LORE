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
- Quail에서는 기존 StageExecutor가 호출하는 LORE의 후보 판정, 배치 계획, 선읽기 및 버퍼 시간 계산을 사용한다. 독립적인 문서 집합이 계획과 정확히 일치할 때만 실제 읽기 순서를 변경한다. 의존 관계가 있으면 엔진의 조상 우선 순서를 유지한다. vLLM의 커넥터는 외부 KV 읽기 순서와 새 요청의 허용을 제어한다. 양쪽에서 버퍼 시간 상한을 요청하는 시점에 남은 공간을 반영한다. 각 엔진이 실행 요청의 배정 순서와 프리필 토큰 예산을 결정한다.
- `all`은 대조군이다. `auto`에서 전체 로드를 선택해도 실행 순서가 달라질 수 있다. 실제 로드 수, 사전 업로드 수, 대기 시간과 읽기 순서를 함께 비교한다.

## vLLM에서 읽기와 재계산을 다시 비교하는 방법

텍스트 전용 모델의 벤치마크 프로파일은 짧은 문서의 복원 차분 측정에 512, 8,192, 16,384, 24,576토큰의 단일 요청 측정을 추가한다. 모델의 문맥 길이보다 짧은 입력만 쓰며 각 길이를 세 번 측정한다. 512토큰 대비 중앙값 차이로 고정 비용을 제거한다. 20,480토큰은 오차 검증에만 쓴다. `profile.json`의 `measurements.profiles.<codec>.long_prefill`에 측정값과 기존 짧은 구간만 사용한 계수를 남긴다.

BF16E8 저장소를 만들 때 LORE가 사용하는 리더와 고정 메모리로 완전한 문서를 세 번 읽는다. 파일이 배치된 장치마다 가장 큰 문서를 먼저 포함하고 남은 크기 구간에서 골라 최대 64개를 측정한다. 각 파일의 심볼릭 링크가 가리키는 실제 장치를 사용한다. 매회 페이지 캐시 해제를 요청한다. 전송과 복원은 별도로 계산하므로 이 측정에서는 고정 메모리를 즉시 반환한다. 여러 리더의 활성 구간을 합친 시간으로 대역폭을 계산하고 프로세스의 물리 읽기량과 함께 `materialize_lore/store.json`에 남긴다. 독립 문서의 전체 로드 후보에는 기존 순서와 버퍼를 고려한 순서를 모두 넣는다.

여러 NVMe 장치를 쓸 때는 파일이 실제로 놓인 장치별로 활성 읽기 시간과 바이트를 집계한다. 모델은 같은 장치의 대역폭 공유와 동시 리더 수를 반영한다. 독립 문서에 대해서는 연속된 두 읽기를 다른 장치로 보내는 순서도 비교한다. 더 빠르다고 예측한 경우에만 순서를 바꾸며, 측정하지 않은 장치가 포함되면 전체 대역폭으로 계산한다. `overlap.read_devices`는 계획한 장치 순서, `scores_s.all_original_order`는 전체 로드 대조군의 순서로 계산한 점수다.

지속형 로컬 리더는 첫 요청이 한 건이어도 매니페스트에서 가장 큰 두 파일을 함께 담을 수 있는 고정 메모리를 목표로 한다. 사용 가능한 호스트 RAM의 30% 한도와 사용자가 명시한 용량을 우선한다. 독립 문서의 버퍼 예약은 계획 순서로 진행한다. 한 리더가 버퍼를 확보하면 즉시 다음 리더가 예약할 수 있어 디스크 읽기는 겹칠 수 있다. `buffer_stats[].read_trace`에서 앞 64건의 큐 위치, 실제 읽기 시작 시각과 소요 시간을 확인할 수 있다.

다음 요청 묶음이 도착하면 이전 묶음에서 복원을 기다리는 파일도 함께 계산한다. 각 파일은 전체 크기만큼 버퍼를 사용하고 남은 바이트만 읽는다. 사전 업로드를 마친 파일에는 추가 전송 비용을 부과하지 않는다. 각 묶음의 `overlap.prior_reads`, `prior_unread_bytes`, `prior_uploaded_bytes`와 `scheduled_steps`에서 이 가정과 실행 이력을 확인할 수 있다.

실시간 읽기 속도는 같은 바이트 이벤트를 두 구간에서 각각 집계한다. 짧은 구간을 조회해도 긴 구간의 표본과 버퍼 대기 기록은 유지된다. 재계산이 시작되기 전이라도 이미 스케줄된 프리필은 남은 GPU 시간에 포함한다. 남은 읽기 시간과 GPU 시간 중 큰 값을 문서 하나를 전환할 때마다 다시 계산한다. 이 값이 실행 비용만큼 줄어들 때만 재계산으로 바꾼다. 읽기 진행이 실제로 멈췄을 때에는 별도의 대기 제한을 적용한다.

## 반복 실행

Quail은 LORE에 KV 처리를 위임하는 기존 포크 `1592e720feb686cde91919a0c389d6aa28501060`과 해당 네이티브 확장을 사용한다. 두 엔진의 소스 파일을 변경할 필요가 없다. 이전에 StageExecutor를 직접 수정해 수집한 실험 결과는 같은 조건의 측정에서 제외한다.

```bash
repo="$PWD"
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

실제 읽기 공백은 모든 읽기 스레드에서 파일을 읽은 시간 구간을 합친 뒤 첫 읽기와 마지막 읽기 사이의 빈 시간을 더한 값이다. 스레드별 슬롯 대기를 단순히 더하면 중복이 생긴다. 실측 공백에는 스케줄러 지연도 포함된다. vLLM의 새 기록은 최초 계획부터 마지막 계획까지의 경과 시간에 마지막 계획의 잔여 시간을 더한다. 따라서 이전 요청의 남은 작업을 두 번 더하지 않는다. 이때 전체 로드 점수는 마지막 계획 시점의 조건부 예측이다. 전체 쿼리 비교에는 강제 전체 로드 실측값을 쓴다.

`summary.csv`의 `median_paired_speedup`은 각 회차의 강제 전체 로드 시간을 해당 모드 시간으로 나눈 값의 중앙값이다. `summary.csv`는 시간의 중앙값과 범위, `trials.csv`는 실제 바이트와 개별 계획, `controls.json`은 기준 쿼리 시간과 결과 해시를 담는다. RUNS-1 표본은 입력 ID, 필터 판정, 순서를 무시한 행과 순서가 있는 행의 해시를 확인한다. SemBench 필터는 코퍼스, 결과 행을 두 방식으로 해시하고 달라진 ID를 기록한다. 재계산과의 일치는 정답 정확도와 구분한다.

### 로컬 동기 읽기 검산

`direct_reads`는 실행기가 기다리며 직접 처리한 읽기를 원인별로 집계한다. 로컬에서 `LORE_KV_DIRECT=1`을 지정하면 선읽기와 같은 4KiB 단위로 마지막 블록의 공간까지 확보한다. 디코더와 논리 바이트 수에는 해당 레코드의 실제 길이만 전달한다. 공유 슬롯에 저장한 헤더는 항상 슬롯 시작 위치에 둔다.

실제 파일 디스크립터 선택은 원인별 `o_direct_records`와 `buffered_records`로 구분한다. 대응하는 `*_bytes`는 패딩을 뺀 레코드 크기다. 정렬할 수 없는 슬롯, 정렬되지 않은 슬랩 오프셋, 파일 시스템의 직접 I/O 미지원 같은 이유로 버퍼 읽기가 발생할 수 있다. 직접 I/O 성능을 보고할 때는 버퍼 읽기 수가 0이고 두 모드의 건수와 바이트 합계가 각각 전체와 일치하는지 확인한다. 계측 전 로그의 누락 필드는 미확인으로 처리한다.

`buffer_s`는 크기 조회와 슬롯 확보 등을 포함하는 준비 시간이다. `private_buffer_s`는 그중 전용 버퍼를 사용한 건의 준비 시간이고 `io_s`는 읽기 함수가 소요한 시간이다. 전체 `seconds`에는 헤더 확인 시간도 들어 있다.
