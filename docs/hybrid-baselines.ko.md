# vLLM에서 Cake, CacheFlow, LORE 비교

QUAIL-B SF 0.1의 85개 쿼리는 Qwen3-14B로, SemBench의 55개 쿼리는 Qwen2.5-Omni-7B로 실행한다. QUAIL-B는 보관된 계획과 테이블 해시를 검사한 다음 `quail_b`와 LORE의 관계 연산 어댑터로 실행한다. 점수 쿼리 네 개도 포함한다. SemBench는 `benchmarks/multimodal/sembench_all55.py`를 사용한다.

## 프리필이 많은 쿼리부터 비교하기

QUAIL-B SF 0.1에서 Qwen3-14B 토크나이저로 입력 관계의 선두 문서 열을 측정했다. RUNS의 `issue_runs.transcript` 320개가 문서당 평균 18,106토큰, 중앙값 18,701토큰으로 가장 길다. AGENT는 평균 9,736토큰, CUAD는 평균 7,391토큰이다. 이는 문서 본문의 길이다. 캐시 적중분을 제외한 실제 입력량은 각 쿼리의 기본 vLLM 측정에서 구한다. `runs_peak`는 출력이 요청당 한 토큰인 RUNS-1 필터다. `runs_classify`는 같은 문서의 RUNS-2 분류다. `runs_preview`는 RUNS-1의 앞 16행만 사용하는 점검용 모드다. 전체 쿼리 점수와 분리한다.

SemBench에서 이미지와 설명을 함께 쓰는 EComm-Q13과 이미지만 쓰는 EComm-Q2는 각각 199개 문서를 필터링하며 호출당 최대 4토큰을 출력한다. EComm-Q9는 여러 호출로 총입력량이 큰 비교 대상이다.

| SemBench 쿼리 | 고유 기준 문서 수 | 문서 내용의 추정 입력 토큰 | 최대 출력 토큰/호출 |
|---|---:|---:|---:|
| EComm-Q13 | 199 | 778,664 | 4 |
| EComm-Q2 | 199 | 737,530 | 4 |
| Movie-Q1 | 199 | 11,934 | 4 |

위 표는 워크로드 선정용이다. `rank_sembench`는 로컬 토크나이저와 이미지 해상도, 오디오 길이로 각 기준 문서의 토큰 수를 한 번만 추정한다. 시스템 프롬프트와 질문, 조인 상대 문서는 제외한다. 모의 응답으로 후속 연산을 선택하므로 조인이나 다단계 쿼리의 실제 요청 수와 달라질 수 있다.

실측은 `queries.csv`에서 비교한다. `baseline_uncached_prompt_tokens`는 vLLM 기본 실행의 실제 입력 토큰에서 캐시 적중분을 뺀 값이다. `baseline_generated_tokens`와 함께 보면 입력과 생성의 규모를 구분할 수 있다. 커넥터를 쓰는 실행은 외부 적중이 vLLM 캐시 통계에 포함될 수 있다. 이미지 디코딩과 비전 인코더도 경과 시간에 기여하므로 입력 토큰 수만으로 GPU 프리필의 시간 비중을 판단할 수 없다. 텍스트만 비교할 때는 CUAD를 사용한다.

## 비교 대상

| 모드 | 실행 방식 |
|---|---|
| `recompute` | 외부 KV 커넥터 없이 vLLM V1의 GPU 접두사 캐시를 사용한다. |
| `cake` | [Jin 외, ICML 2025](https://proceedings.mlr.press/v267/jin25d.html)의 [알고리즘 1](https://arxiv.org/html/2410.03065v2)을 독립 구현했다. 앞에서부터 GPU로 계산하고 뒤에서부터 CPU로 읽는다. 기본 GPU 계산 예산은 한 라운드에 총 512토큰이고, 문서별 역방향 읽기는 128토큰이다. 겹친 구간에는 GPU 계산 결과를 유지한다. |
| `cacheflow` | [CacheFlow v2, 식 3–5](https://arxiv.org/html/2604.25080v2)의 요청·레이어별 동적 계획법을 독립 구현했다. 재계산하는 앞부분의 길이를 레이어가 깊어질수록 유지하거나 줄인다. 나머지 KV를 읽고 해당 레이어가 쓰기 전에 설치한다. |
| `lore` | 이 저장소의 `LOREKVConnectorV1`, `primary_policy_env()`, `LORE_KV_PLAN=calibrated`, `LORE_KV_SELECTOR=native`를 사용한다. 문서별로 읽기와 재계산을 선택한다. KV는 무손실 BF16E8 압축을 적용한다. |
| `materialize` | Cake·CacheFlow용 비압축 BF16 QKV1 저장소를 생성하고 읽기 속도를 측정한다. |
| `materialize_lore` | LORE용 BF16E8 QKV1 저장소를 생성하고 읽기 속도를 측정한다. |
| `lore_raw` | 비압축 저장소를 사용하는 LORE 대조 실험이다. 기본 네 방식의 합계에서 제외한다. |
| `cacheflow_read` | CacheFlow의 읽기·전송·설치 경로에서 모든 후보를 로드하도록 고정한다. |
| `lore_cf_doc` | LORE의 압축, 문서 저장, 사전 읽기와 재계획을 유지한다. 초기 선택만 CacheFlow 비용식의 문서 단위 동적 계획으로 교체한다. |
| `lore_cf_grid` | 요청별·레이어별로 재계산 경계를 고른다. 전체 복원 문서는 LORE의 기본 경로를 사용하고 부분 복원 문서에만 타일을 쓴다. |
| `lore_split` | 기존 LORE 계획에서 더 오래 걸리는 쪽의 마지막 독립 문서 한 개만 재검토한다. 모든 레이어에 같은 분할점을 적용한다. |

### 논문과의 대응

Cake와 CacheFlow는 독립 구현이다. 논문에는 재구현임을 명시하고 저자 코드로 측정한 수치와 구별한다. [AntGroup의 CakeKV](https://github.com/antgroup/cakekv)는 KV 퇴거를 다루는 별도 연구다. 여기서는 단일 GPU의 dense full-attention, 로컬 SSD, 전체 캐시가 미리 준비된 경우를 다룬다. 분산 실행, 혼합형 어텐션의 순환 상태, 요청 우선순위 정책과 퇴거 정책은 비교 범위에서 제외한다.

- [Cake 알고리즘 1](https://arxiv.org/html/2410.03065v2#A2)의 양방향 경쟁을 vLLM V1에 구현했다. GPU에 예약된 구간과 겹친 읽기는 잘라내고 중복 토큰 수를 기록한다. 역순 청크를 한 번에 읽을 수 있도록 별도의 BF16 청크 파일을 만든다. 이는 저장 레이아웃에 따른 실험 조건이다. 두 저장소를 함께 보관할 때의 추가 용량과 변환 시간을 `materialize/store.json`의 `rate.cake`에 남긴다.
- [CacheFlow 식 3–5](https://arxiv.org/html/2604.25080v2#S3.SS2)의 동적 계획을 스케줄러 스텝 전체에 적용한다. 레이어마다 최대 512토큰 단위로 계산량을 고르고, 마지막 짧은 청크도 후보에 둔다. 절약한 전송량은 기본적으로 토큰 길이의 최대공약수 단위이며 상태가 많으면 최대 한 청크까지 양자화한다. 선택 결과와 두 극단을 실제 토큰 수로 재평가한다. 재계산 예산 8192토큰은 GPU 실행을 묶을 때 쓴다. 한 요청이 예산보다 길면 독립적으로 처리한다. 한 레이어가 쓰는 KV는 해당 레이어 진입 전에 CUDA 이벤트로 동기화한다.
- 두 방식은 8개 읽기 스레드, 최대 16개의 고정 호스트 버퍼와 별도 CUDA 스트림, Triton 페이지 설치 커널을 공유한다. CPU에서 읽는 파일은 서로 다르다. CacheFlow는 한 문서의 실측 대역폭과 전체 저장소의 대역폭에서 시작하고, 완료된 읽기 구간 및 CUDA 시간으로 비용을 갱신한다. 멀티모달 확장에서는 재계산 구간이 이미지나 오디오 임베딩에 겹칠 때 인코더 비용을 요청 내에서 한 번 부과한다.
- 세 LORE 실험은 `LORE_KV_SELECTOR=native` 상태에서 초기 계획을 변경한다. 실행 중의 승격·강등과 vLLM의 GPU 접두사 적중 때문에 초기 선택 수와 실제 복원 수가 다를 수 있다. `lore_cf_doc`은 문서별 BF16E8 파일 크기와 보정된 설치·계산 시간을 사용하며 누적 바이트 상태를 약 32,768개로 제한한다. `lore_cf_grid`는 LORE가 발견한 문서 묶음과 해당 저장소의 평균 압축 바이트를 쓴다. 독립 CacheFlow와 계획 범위 및 비용 계수가 다르다.
- `lore_split`은 고정 비율을 두지 않는다. 나머지 문서의 예상 GPU 시간과 I/O 시간을 고정한 뒤 16토큰 경계마다 두 시간의 최댓값을 비교한다. 접두사는 모델에서 재계산하고 접미사만 저장소에서 복원한다. 전량 로드와 전량 재계산도 포함하며 예측치가 같으면 분할하지 않는다. 이 탐색은 한 후보 문서에 대한 비용 모델의 최솟값을 찾는다. 전체 배치의 모든 조합이나 실측 최적 시간을 보장하지 않는다.
- 부분 복원은 로컬 BF16E8 파일과 함께 생성한 레이어별 512토큰 타일을 사용한다. 읽기를 시작한 타일의 앞부분은 설치 시 잘라낸다. 분할 예측에는 실제로 읽는 경계 타일 전체를 합산한다. 타일별 디코더 호출과 I/O 큐 지연은 기존의 설치·대역폭 계수로 근사한다. 부분 경로는 LORE의 nvCOMP 디코더, 복원 스트림, 페이지 설치 커널을 쓰며 별도의 읽기 큐가 있다. 추가 저장 공간과 준비 시간은 `materialize_lore/store.json`의 `rate.tiles`에서 확인한다. 부분 문서의 `read_bytes`는 요청한 물리 파일 구간 길이다. 커널이 실제 장치에서 읽은 양과는 구별한다.

## 환경이 바뀌었을 때의 재측정

`benchmarks.run_hybrid`의 모든 모드가 측정이나 체크포인트 재사용 전에 `benchmarks.hybrid_environment.ensure`를 통과한다. 프로파일은 같은 환경에서 같은 설정을 사용하는 방식들이 공유한다. 모드별로 따로 결과를 남긴다.

1. 노드와 부팅 ID, PID 네임스페이스와 컨테이너 초기 프로세스의 시작 시각, GPU UUID·드라이버, CPU와 자원 제한, 저장 장치·마운트, 모델 파일과 설정, 패키지, 실행 옵션과 소스 해시를 비교한다. SSD 내 임시 디렉터리명은 제외한다.
2. 현재 환경과 다르거나 프로파일이 불완전하면 이전 활성 기록을 무효화한다. 각 장치에 전용 파일을 쓰고 동기화한 뒤 병렬 읽기를 세 번 측정한다. 두 코덱 모두 재계산, KV 저장, 실제 복원과 전부 읽기로 측정한다. 텍스트 프리필, 디코드, 복원, 요청 묶음 준비, 해당 모델의 이미지·오디오 인코더 계수를 기록한다.
3. 재측정 전후 환경이 같고 두 코덱의 필수 계수가 모두 유효할 때만 새 프로파일을 확정한다. 실패하면 해당 실행을 중단한다. A에서 B로 변경 후 다시 A로 돌아와도 재측정한다. 단순한 그룹 변경은 새 하드웨어 환경으로 취급하지 않는다.
4. 각 그룹의 `recompute/profile.json`에 합성 입력 길이별 추가 측정값을, 두 저장소의 `store.json`에 실제 KV 파일 읽기 속도와 키 해시를 남긴다. 그룹의 `profile.json`, `config.json`, 각 쿼리의 `profile_sha256`을 연결한다. 실행 중 다음 모드에서 환경 변경이 발견되면 큐가 그 그룹을 처음부터 다시 실행한다. 이전 결과는 `.history`로 옮긴다.

이 검사는 위 비교 실행기에서 적용된다. 개별 Python API를 직접 호출하는 다른 실험에는 따로 적용해야 한다.

## 실행

검증 환경은 Python 3.12, vLLM 0.29.0, PyTorch 2.13, quail-b 0.7.0과 CUDA 버전에 맞는 nvCOMP다. 한 프로세스에 GPU 한 장을 사용한다. GPU 메모리 비율은 0.8, 모델 길이는 32768, 블록 크기는 16, 최대 동시 시퀀스는 32, 배치당 토큰 상한은 8192다. 모든 모드에 BF16, eager FlashAttention과 같은 샘플링 설정을 적용하고 조인 입력 순서를 유지한다.

`QUAIL_DATA`는 18개 Parquet 파일을 담은 SF 0.1 디렉터리다. `LABELS`는 `benchmarks.quailb_cache.local_labels`가 읽는 정답 캐시다. `SEM_DATA`는 다섯 시나리오의 루트다. MMQA에서는 1,000장 전체에서 고정 시드로 200장을 뽑는다. `QWEN`과 `OMNI`는 모델 이름이 들어간 로컬 체크포인트 경로다.

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONHASHSEED=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export LORE_HYBRID_PINNED_BUDGET_BYTES=4294967296
python -m benchmarks.rank_sembench --omni "$OMNI" --sem-data "$SEM_DATA" --out "$RUN/anchors.csv"
common=(--out "$RUN/results" --logs "$RUN/logs" --restore-lock "$RUN/restore.lock"
        --scratch "$SSD0" "$SSD1" "$SSD2" "$SSD3"
        --quail-data "$QUAIL_DATA" --labels "$LABELS" --sem-data "$SEM_DATA"
        --qwen "$QWEN" --omni "$OMNI")
python -m benchmarks.hybrid_queue "${common[@]}" --gpu 0 --jobs runs_preview --planners
python -m benchmarks.hybrid_queue "${common[@]}" --gpu 0 --jobs runs_peak --planners --trials 2
python -m benchmarks.hybrid_queue "${common[@]}" --gpu 0 --jobs cuad_focus --planners --controls
python -m benchmarks.hybrid_queue "${common[@]}" --gpu 1 --jobs ecomm_prefill --planners --controls
python -m benchmarks.summarize_hybrid "$RUN/results" --out "$RUN"
```

`--planners`를 지정하면 LORE 기본 경로와 세 가지 변경 경로를 같은 저장소에서 실행한다. `--controls`를 추가하면 비압축 LORE 및 CacheFlow 전량 복원도 실행한다. `--trials 2`는 최초 실행 뒤 같은 엔진에서 두 번 더 측정한다. 새 엔진 세 개를 띄우는 방식과 다르다. 측정 외 단계의 자원 경합까지 막으려면 같은 `--exclusive-lock` 파일을 사용한다. 단일 모드를 직접 실행할 때는 기준 실행부터 모든 단계에 `--tiles`를 일관되게 넣어야 부분 복원 모드에서 필요한 저장소와 프로파일이 준비된다.

`--jobs ecomm_prefill`만 지정하면 두 쿼리만 실행한다. `ecomm_rest`는 나머지 12개를 한 번씩 실행한다. `ecomm`은 14개를 묶어 실행하므로 두 하위 그룹과 중복해서 쓰지 않는다. 각 단계의 KV 파일을 지정한 SSD의 전용 임시 디렉터리에 분산하고 끝나면 회수한다. 실행 결과, 프로파일, 로그는 별도로 보관한다. AGENT와 REL-AGENT는 저장소를 공유한다. 단일 SSD에서 실행할 때는 `--scratch`에 경로 하나만 준다. 큰 그룹은 수 TiB가 필요할 수 있다. `agent` 그룹은 선두 문서만 약 1,725만 토큰이므로 BF16 파일 한 벌이 약 2.8TB다. 이 그룹에서는 전용 임시 저장소에서 CacheFlow의 사용이 끝난 뒤 문서별로 Cake 형식으로 변환한다. 감사용 원본 6개는 유지하고 나머지는 변환된 파일에 하드 링크를 건다. 변환은 쿼리 시간에서 분리한다. 이 실행 순서에서는 변환 후 다시 원래 BF16 형식으로 읽는 모드를 실행하지 않는다. 대형 그룹을 다른 대형 저장소와 동시에 준비하면 공간이 부족할 수 있다.

한 그룹의 KV 파일을 유지하려면 아래처럼 실행한다. 처음에는 새 출력 경로를 사용한다. 같은 설정으로 재실행하면 완료된 쿼리는 건너뛴다.

```bash
export CUDA_VISIBLE_DEVICES=1
heavy=(--suite sembench --groups EComm --queries EComm-Q13 EComm-Q2
       --model "$OMNI" --data "$SEM_DATA"
       --store "$SSD3/ecomm" --out "$RUN/single/ecomm_prefill")
for mode in recompute materialize cake cacheflow materialize_lore lore; do
    python -m benchmarks.run_hybrid "${heavy[@]}" --mode "$mode" || exit 1
done
python -m benchmarks.run_hybrid "${heavy[@]}" --mode lore_raw
python -m benchmarks.run_hybrid "${heavy[@]}" --mode lore --trials 4 --no-read-control
python -m benchmarks.run_hybrid "${heavy[@]}" --mode recompute --trials 4
python -m benchmarks.run_hybrid "${heavy[@]}" --mode lore --trials 4
```

## Q13 판정 차이와 동적 배치 진단

모든 방식이 vLLM V1의 동적 스케줄러를 사용한다. 32개 시퀀스와 8192토큰은 스텝당 상한이다. 전체 요청 수, 커넥터의 읽기 계획 단위, GPU가 실제로 한 스텝에 처리한 요청 수는 서로 다를 수 있다. Cake의 512토큰 예산은 커넥터 내부 재계산에만 적용한다.

`ecomm_prefill`에서 필터가 선택한 상품 ID는 각 측정의 `filter_ids`에 들어간다. 이 그룹은 기본 vLLM, 압축 LORE, Cake, CacheFlow 순으로 진행한다. `--restore-lock`은 같은 호스트의 복원 모드가 동시에 실행되지 않도록 한다. 모델 준비와 재계산은 겹칠 수 있다. `LORE_HYBRID_PINNED_BUDGET_BYTES`는 Cake·CacheFlow의 고정 입력 버퍼 개수 상한에 적용한다.

기본 vLLM과 압축 LORE는 원래 199건을 한 번 더 실행한다. `filter_replay.json`에 상품별 프롬프트 토큰 해시, 첫 토큰의 TRUE와 FALSE 로그 확률 차이, 판정 결과를 저장한다. 양수이면 TRUE, 음수이면 FALSE를 선호한다. 0은 동점이다. 이 별도 실행과 실제 측정의 선택 ID가 같은지 먼저 확인한다. Q13을 명시한 압축 저장 단계에서는 BF16E8 인코딩 직후 원래 BF16과 대조하고, LORE의 별도 실행에서는 GPU에 설치한 구간을 복원한 바이트와 대조한다. 이 검증은 원본 KV 자체가 다른 배치에서 재계산한 KV와 동일하다는 뜻은 아니다.

위에서 단일 저장소를 유지한 뒤 아래 명령으로 배치 구성을 바꿔 진단할 수 있다.

```bash
for mode in load_all recompute lore; do
    python -m benchmarks.probe_sembench_batch --mode "$mode" --model "$OMNI" \
        --data "$SEM_DATA" --out "$RUN/single/ecomm_prefill" --store "$SSD3/ecomm" || exit 1
done
python -m benchmarks.probe_sembench_batch --mode lore --burst-pairs 4 --model "$OMNI" \
    --data "$SEM_DATA" --out "$RUN/single/ecomm_prefill" --store "$SSD3/ecomm"
python -m benchmarks.summarize_hybrid "$RUN/single" --out "$RUN/single"
```

`batch_probe`는 판정이 바뀐 상품과 점수 차이가 작은 상품을 뽑는다. 단독 실행을 처음과 끝에 반복하고, 같은 상품을 다른 상품들과 묶거나 입력 순서를 바꾼다. `load_all`은 읽을 수 있는 접두사를 전부 복원한다. `recompute`는 외부 KV 없이, `lore`는 원래 정책으로 실행한다. 대상 상품의 입력 토큰 해시가 달라지면 중단한다. `batch`는 제출 건수이고 `steps`는 대상 상품이 들어간 각 스텝의 요청 수, 전체 토큰 수, 대상 토큰 수다. 같은 조건에서 배치 영향만 보려면 복원한 토큰 수와 입력이 동일한 사례끼리 비교한다. 진단 결과는 성능 합계에서 제외한다.

- `apc-상품번호-N`은 기본 vLLM에서 문서 N개의 접두사를 GPU에 먼저 계산한 뒤, 선택한 상품 하나만 평가한다. 외부 저장소는 연결하지 않는다. 접두사를 재사용하지 않는 `single` 및 `repeat`와 비교한다.
- `trailing-32`와 `burst-32`는 상품 32개와 순서를 유지한다. 후자는 입력 전처리 후 요청을 모아서 엔진에 전달한다. `--burst-pairs 4`는 두 제출 방식을 네 쌍 실행하며 각 쌍에서 먼저 실행하는 방식을 교대로 바꾼다. 그룹 변경만으로 스케줄러가 특정 배치를 구성하도록 강제할 수 없으므로 실제 `steps`를 비교한다.
- `batch_probe.csv`에 상품별 판정, 로그 확률 차이, 각 스텝에 스케줄된 요청 수와 토큰 수가 남는다. 쿼리 결과의 `added_ids`와 `removed_ids`는 기준 실행과 비교한 차집합이다. 참값을 판정하려면 별도 정답이 필요하다.

## 측정과 해석

- 쿼리 직전 GPU 접두사 캐시와 미디어 캐시를 초기화한다. 해당 KV 파일에만 `POSIX_FADV_DONTNEED`를 요청한다. NVMe 읽기는 버퍼드 I/O다. Linux 페이지 캐시와 쿼리 내부의 GPU 캐시 재사용은 가능하다. 장치가 물리적으로 분리되어도 두 GPU의 동시 작업은 I/O 대역폭을 공유할 수 있다.
- `query_s`는 어댑터에서 잰 쿼리 경과 시간이다. `operator_s`는 추론 연산 시간 합계다. 모델 로딩, 프로파일, KV 저장, 읽기 카운터 수집, 사후 GPU 대조는 제외한다. 첫 쿼리에는 추가 JIT 비용이 남을 수 있다. 속도비는 같은 쿼리의 기본 vLLM 시간 합계를 해당 방식의 시간 합계로 나눈 값이다. 1보다 크면 빠르다.
- Cake·CacheFlow의 `loaded_layer_tokens`와 `recomputed_layer_tokens`의 합은 복원 대상 토큰 수에 레이어 수를 곱한 값이다. `read_payload_bytes`는 중복 읽기까지 포함한 데이터 양이다. LORE의 `loaded_tokens`는 문서 기준 복원 토큰 수이며 `loaded_bytes`는 코덱 적용 후 읽은 양이다.
- 커널의 `process_read_bytes`는 실행 프로세스와 자식의 블록 읽기량이다. 입력 미디어 등 KV 이외의 읽기도 포함된다. 장치별 카운터는 cgroup 전체라 다른 작업도 포함할 수 있다. `prefetch_read_s`는 여러 스레드가 동시에 읽은 시간의 합이다.
- `audit.json`은 Cake와 CacheFlow에서 첫 선택 쿼리 또는 일부 요청을 별도 실행하고 GPU에 설치한 KV와 원본의 BF16 비트를 대조한 기록이다. 복원량이 0이면 검증한 토큰도 0이다. 재계산 구간과 SQL 정답은 별도 검증 대상이다.
- `--control-pairs`는 CacheFlow가 전부 읽기를 선택하는 SemBench 쿼리에만 적용한다. 동적 계획과 고정 전부 읽기를 교대로 실행하며 재계산이 발생하면 중단한다. `--trials`는 결과를 별도 하위 트리에 기록한다. `--no-read-control`은 LORE 커넥터와 후보 탐색을 유지하면서 외부 읽기를 막는다.
- `queries.csv`는 쿼리별 수치, `summary.json`의 `vs_recompute`는 완료된 쌍만 비교한 그룹별 합계다. `all_methods`는 네 방식이 모두 끝난 쿼리만 비교한다. 다중 조인은 조인별 간선 집합을 해시한다. QUAIL-B의 채점 행, 연산별 답, F1 또는 Precision@K를 구분한다. 동일 행 해시만으로 추출 문자열의 일치를 보장할 수 없다. SemBench의 결과 해시는 정답 점수가 아니다.

## 플래너 비교표 해석

`trials.csv`는 같은 프로파일·입력·반복 번호의 측정만 연결한다. `speedup`은 vLLM 시간, `vs_lore`는 기본 LORE 시간을 분자로 쓴다. `medians.csv`에 반복 수, 중앙값, 범위와 일치 횟수를 기록한다. 미완료 모드를 0초로 합산하지 않는다. `preview.csv`에는 전체 벤치마크와 분리된 표본만 들어간다.

`wave_plans[].split`은 문서 인덱스, 시작·끝·선택 위치, 후보 수, 양 끝점과 선택한 계획의 예상 시간을 담는다. `partial`은 실제 부분 요청 수, 레이어별 경계가 다른 요청 수, 로드·재계산 레이어 토큰과 읽기량이다. 전체 문서의 `loaded_bytes`와 부분 복원의 `partial.read_bytes`를 합산해 비교한다. `same_answers`, `same_multiset`, 정답 점수는 각각 연산별 응답, 최종 행 다중집합, 정답과의 비교다.
