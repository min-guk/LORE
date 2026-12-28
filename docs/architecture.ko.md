# LORE (`lore-kv` v0.2.0) 독립 KV 스토리지·플래너·컬럼형 실행 엔진 설계 보고서

> **핵심 설계 원칙**: `lore-kv`는 특정 연구용 프로토타입(Quail)이나 특정 서빙 엔진(vLLM·SGLang)의 내부 포크가 아니라, **Apache Parquet/Arrow(개방형 포맷) + Catalyst/DuckDB(비용 기반 플래너) + 컬럼형 벡터화 실행기**에 대응하는 독립 트랜스포머 KV 캐시 엔진(`pip install lore-kv`)으로 설계되었다. 모든 테스트 스위트(`tests/conftest.py`)는 `sys.modules["quail"] = None` 상태에서 실행되어 **Quail 런타임 의존성 0**과 **vLLM·SGLang·LMCache 본체 수정 0줄**을 강제한다.

---

## 1. 설계 배경과 아키텍처 포지셔닝

### 1.1 기존 구조의 한계 분석

분리 이전의 코드베이스는 순수 KV 캐시·코덱·조기 종료 알고리즘 모듈(약 3.1만 줄)이 별도 파일로 존재했음에도 불구하고, 실행 경로가 두 가지 방식으로 결합되어 있었다.

| 영역 | 분리 이전 결합 형태 | 독립화에 따른 핵심 과제 |
|---|---|---|
| **vLLM 경로** | 공식 `KVConnectorBase_V1` 플러그인을 이미 사용 중이었으나 `quail.backends.quail.executor.kv_store` 임포트 1줄에 의존 | `lore.core` 추출만으로 순정 `vLLM V1` 무수정 드롭인 완성 가능; 단, `O(2)` 2-레이어 스트리밍·조인·조기 종료를 포크 없이 제공할 독립 실행 경로 필요 |
| **Quail 경로** | 외부 KV 플러그인 훅이 없는 폐쇄형 실행기 구조로 인해 `stage_executor.py`(+2,613줄), `attention.py`(+349줄), `stages.rs`(+290줄)를 직접 수정 | Rust 플래너와 `StageExecutor`에 묶여 있던 매크로 배치 패킹, 분할 어텐션, 다중 토큰 디코딩, 다중 GPU(`CLORE-MG`/`CLORE-PP`)를 독립 파이프라인으로 재설계 |
| **LMCache / HiCache 대비 차별점** | 온라인 서빙 블록 파이프(해시 적중 시 무조건 로드)는 대용량 배치·S3/NVMe 대역폭 병목·다중 파트너 조인에서 역성능 발생 가능 | 서빙 엔진 **상위**에서 로드 대 재계산 손익분기(`makespan`)와 엔진 라우팅을 결정하는 **Zero-Torch 비용 최적화기** 분리 |

### 1.2 전략적 설계 해법: "포크 없는 하이브리드 독립 엔진"

단순히 `vLLM`의 `Worker` 내부 루프를 덮어쓰는 방식만으로는 `vLLM` 버전 업그레이드마다 내부 스케줄러·컴파일러(`EngineCore`, `V2 ModelRunner`) 변경에 취약해진다. 이를 해결하기 위해 `lore-kv`는 **두 가지 실행 모드를 분리 지원**하는 장기 아키텍처를 채택했다.

1. **온라인 서빙 플러그인 모드 (`lore.vllm`, `lore.sglang`)**: 순정 `vLLM V1`의 공식 엔트리포인트(`vllm.general_plugins`)와 `KVConnectorBase_V1`, `SGLang`의 `HiCacheStorage`, `LMCache` MP 커넥터를 본체 수정 0줄로 연결하여 페이지 단위 `QKV3` 무손실 압축·복원을 수행한다.
2. **배치·SQL 컬럼형 네이티브 모드 (`lore.clore`)**: `vLLM`을 무거운 서빙 데몬이 아니라 **순수 가중치 로더 및 커널 라이브러리**(`load_vllm_backbone`, `0 EngineCore / 0 Scheduler`) 또는 Hugging Face 체크포인트 로더로만 활용하고, `CLOREEngine`이 `QCOL2` 레이어 슬랩 스트리밍(`O(2)` HBM), CacheLine 조인, 통계적 레이어 조기 종료(`pilot_crc`), 무손실 다중 토큰 디코딩(`Col-AR` / `Self-Speculative`), 다중 GPU 실행(`CLORE-MG` / `CLORE-PP`)을 직접 주도한다.

---

## 2. 전체 5-계층 모듈 아키텍처

현재 `src/lore`(총 46,847줄, `pyproject.toml`)는 역할과 의존성 경계가 엄격히 분리된 5개 계층으로 구성된다.

```mermaid
flowchart TD
    L5["Layer 5: 시맨틱 SQL / 멀티모달 런타임 & 감사 CLI (lore.runtime, lore.audit, lore.cli)"]
    L2["Layer 2: Zero-Torch 비용 기반 플래너 & 스코프 설정 (lore.planner, lore.config)"]
    Router["상위 배치 라우터: BatchAdmissionRouter (lore.integrations.router)"]
    CLORE["Layer 4A: 독립 컬럼형 엔진 CLOREEngine & StandaloneCLOREPipeline (lore.clore)"]
    Plugins["Layer 4B: 무포크 서빙 플러그인 LOREKVConnectorV1 / HiCache / LMCache MP (lore.vllm, lore.sglang)"]
    L3["Layer 3: 하드웨어 패리티 코어 — 코덱, 프리페처, FA2/3/4 분할 어텐션, 조기 종료, 다중 GPU (lore.core)"]
    L1["Layer 1: 개방형 바이너리 KV 포맷 — QKV3 문서 컨테이너 & QCOL2 4KiB 레이어 슬랩 (lore.format)"]

    L5 --> L2
    L5 --> Router
    L2 --> Router
    Router --> CLORE
    Router --> Plugins
    CLORE --> L3
    Plugins --> L3
    L3 --> L1
```

### Layer 1: 개방형 바이너리 KV 포맷 (`lore.format`)

특정 엔진의 내부 페이지 테이블 구조에 종속되지 않도록 두 가지 자기 기술적(self-describing) 디스크·오브젝트 스토리지 포맷을 명세화했다(`src/lore/format/stores.py`).

| 포맷 | 주 사용처 | 물리 레이아웃 | 핵심 설계 특징 |
|---|---|---|---|
| **`QKV3`** (`QKVStore`) | 온라인 서빙 프리픽스 재사용 (`vLLM`, `SGLang`), 문서 단위 아카이브 | 문서 해시별 `.qkv` 컨테이너 + 메타 인덱스 | `bf16`, `fp16`, `fp32`(GDN 순환 상태), `fp8_e4m3/e5m2`, `int8`, `int4`, `nvfp4` 등 **9개 자료형** 무손실 직렬화; 지수 비트 회전(`E8_ROT16`, `E8_ROT32`) 및 4비트 엔트로피 확장 방지 게이트 내장 |
| **`QCOL2`** (`QCOL2Dataset`) | 대용량 코퍼스 스캔, 다중 파트너 조인, OOM 방지 스트리밍, 다중 GPU | `manifest.json` + `offsets.bin` + `L`개의 `layer_000.qcol .. layer_{L-1}.qcol` (**총 `L+2` 파일**) | **행 그룹(Row-Group) × 레이어 우선(Layer-Major)** 4KiB 정렬 배치; 레이어 `l` 실행 시 `layer_l.qcol`에서 필요한 행 그룹만 코얼레싱 Range-GET으로 읽고, 파이프라인 병렬(`CLORE-PP`) 스테이지 `p`는 자기 담당 레이어 파일만 무변환 직접 판독 |

### Layer 2: Zero-Torch 비용 기반 플래너 및 스코프 설정 (`lore.planner`, `lore.config`)

- **`LOREPlanner` (`src/lore/planner/optimizer.py`)**:
  - `torch`, `vllm`, `sglang`, `quail`을 전혀 임포트하지 않아 SQL 엔진(DuckDB·DataFusion·Spark)이나 API 게이트웨이 프로세스에서 `<5ms`에 로드된다.
  - **4대 의사결정**:
    1. *선택적 물질화(`plan_materialization`)*: 스토리지 예산 제약 하에서 Tree-DP 라그랑지안 최적화로 저장 가치가 있는 프리픽스·브랜치만 선별.
    2. *배치 로드 대 재계산 교차점(`plan_batch`)*: 스토리지 계층(`dram`, `nvme`, `s3`, `s3express`)의 지연(`alpha_s`)·연결당 대역폭과 GPU 프리필 비용을 비교해 `min_k max(T_gpu(k), T_io(k))` 해를 계산(힙/정렬 벡터화로 CPU 계획 시간 `3.367s → 72.1ms`, **46.7배 단축**). 재사용이 손해인 경우(`reuse_is_beneficial == False`) 정직하게 전체 재계산을 선택.
    3. *엔진 라우팅(`recommended_engine`)*: HBM 여유량, 선택도, 토큰 길이에 따라 `"recompute"`, `"paged_lore"`, `"clore_2layer"`를 자동 선택.
    4. *후보 그래프 조인 계획(`plan_join`)*: 좌·우 테이블 차수(`degree`)와 모달리티 인코딩 비용을 비교해 앵커 방향(`left`/`right`/`none`)을 결정하고 단발성(`deg == 1`) 미저장 행은 즉시 재계산으로 우회.
- **`LOREConfig` (`src/lore/config.py`, `src/lore/core/types.py`)**:
  - 과거 전역 환경변수(`os.environ`) 변이에 의존하던 설정을 불변(`@dataclass(frozen=True)`) 타입 객체와 스레드·비동기 태스크 안전 `ContextVar`(`with config.activate():`)로 격리해 멀티테넌트 동시 실행 시 간섭을 차단했다.

### Layer 3: 하드웨어 패리티 스토리지·코덱·어텐션 코어 (`lore.core`)

- **계층형 비동기 I/O 및 멀티디바이스 코덱 (`kv_store.py`, `kv_codec.py`, `kv_cpu_fast.py`)**:
  - 로컬 NVMe `O_DIRECT`, `awscrt` 기반 고처리량 S3 병렬 Range-GET 및 조기 종료 시 인플라이트 취소, 로컬 SSD 캐시 계층, Pass-1 비동기 `ColumnarWriteThroughSpooler`를 통합한다.
  - **`bf16z` (GPU `nvCOMP` ANS)**: 헤더 파싱에 의한 스트림 동기화를 없앤 `sync_free` 디코드 구성을 사용하며, 다중 GPU(`cuda:0`, `cuda:1`) 동시 실행 시 기본 스트림 충돌을 막기 위해 `(algorithm, device_idx, stream)` 3중 키와 스레드 락으로 코덱 인스턴스와 디바이스 할당자를 격리했다.
  - **`bf16zc` (무-SM CPU Zstd/SIMD 오프로딩)**: 백그라운드 C++/OpenMP/SIMD 스레드가 핀 메모리(`[P, H, D]`)에 직접 압축을 해제해 GPU SM 소모 `0`으로 DMA 복사만 수행한다. 공유 홈 디렉터리에서 AVX-512와 AVX2 호스트가 공존할 때 `SIGILL`이 발생하지 않도록 컴파일러 매크로(`gcc -march=native -dM -E`) 해시로 네이티브 `.so` 캐시를 분리했다.
- **융합 Paged Scatter 및 SM-인식 분할 어텐션 (`kv_scatter.py`, `attention.py`)**:
  - `TBP-ANS` 고·저 바이트 플레인 결합과 다중 레이어 페이지 산포를 **단일 Triton 커널 런치**로 융합해 H100 기준 `560~703 GB/s` 복원 대역폭을 달성한다.
  - GPU SM 버전에 따라 FlashAttention 세대를 자동 선택한다(Ampere/Ada `8.x` → `FA2` + unpaged 길이 1/빈 시퀀스 LSE 스트라이드 보정, Hopper `(9,0)` → `FA3`, Blackwell `10.x` → `FA4`).
  - 프리픽스 어텐션 `(out_b, lse_b)`와 접미사 어텐션 `(out_a, lse_a)`를 레지스터 내에서 온라인 소프트맥스로 정확히 결합하면서 동시에 `o_proj` 입력용 그룹-128 FP8 양자화까지 끝내는 단일 Triton 커널 `_merge_attn_quant_kernel`을 사용한다.
- **이중 축(레이어 × 토큰) 조기 종료 (`early_exit.py`)**:
  - *물리 레이어 축*: Wave-1 파일럿 배치에서 체크포인트 레이어 은닉 상태와 최종 판정을 수집해 `pilot_crc` / `pilot_ltt` 임계값을 온라인 보정한 뒤, Wave-2에서 확정된 행을 스트림 압축으로 즉시 제외하고 `LayerPrefetcher`의 미시작 레이어 읽기 계획을 생존 문서만 읽도록 원자적으로 재배선한다.
  - *토큰 디코드 축*: `TrieUniqueBranchStopper`, `PredicateShortCircuitStopper`, `ReasoningEarlyStopper`를 디코드 스윕에 직접 푸시다운한다.

### Layer 4: 독립 `CLOREEngine` 및 무포크 서빙 어댑터 (`lore.clore`, `lore.vllm`, `lore.sglang`, `lore.integrations`, `lore.quail`)

1. **`StandaloneCLOREPipeline` & `KVArena` (`src/lore/clore/pipeline.py`, `src/lore/clore/arena.py`)**:
   - `load_vllm_backbone()`을 통해 vLLM의 공개 모델 로더(`get_model`)로만 가중치(BF16 또는 FP8 블록 양자화)를 적재하거나 Hugging Face `AutoModelForCausalLM`을 직접 감싼다.
   - CUDA 경로에서 vLLM C++ `rms_norm`, 인플레이스 `fused_add_rms_norm`, `silu_and_mul`, 융합 Triton `qk_norm_rope` / `add_rms_norm_quant` / `silu_mul_quant`, 그리고 Hopper/Blackwell `DeepGEMM`(`fp8_gemm_nt`, `CUDA_HOME` 자동 탐색 및 홀수 토큰 `M`을 위한 4행/16바이트 TMA 열 우선 스케일 정렬 포함)을 구동한다.
   - `KVArena`는 Quail 의존성 없이 단일 연속 텐서(`kv_all`) 위에 페이지 테이블을 관리하며, 컬럼형 실행 시 유휴 아레나 메모리를 `FlatPingPongPool` 슬롯 및 스테이징 버퍼로 **추가 `cudaMalloc` 0바이트**로 엘리어싱한다.
2. **`CLOREEngine` (`src/lore/clore/engine.py`)**:
   - `materialize()`: 패킹된 varlen FlashAttention 프리필 중 레이어 완료 콜백(`on_layer_kv`)으로 전체 `O(L)` KV를 메모리에 쌓지 않고 즉시 `QCOL2`로 스트리밍 기록한다.
   - `execute()`: 2-레이어(`memory_efficient`) 또는 탄력적 K-슬롯(`fast` + `HBMLayerSlabCache` / BF16ZC용 용량 제한 `DecodedLayerCache`) 모드로 `T=1` 필터·점수·다중 파트너 조인을 실행한다.
   - `decode()` (`kv_columnar_decode.py`): 짧은 가변 `Query + Answer` 꼬리 KV만 HBM의 `SplitGeometryTailKV`에 유지하고 장문 문서 KV는 2-레이어 슬랩으로 스트리밍하는 `Col-AR` 및 무손실 `Self-Speculative Double Early-Exit`(100% 비트 일치)를 수행한다.
   - `restore_to_paged_arena()` (`kv_qcol_paged.py`): 중간 `.qkv` 변환 없이 `QCOL2`에서 생존 문서만 `KVArena` 페이지로 직접 복원한다.
3. **독립 다중 GPU 실행 (`kv_multigpu.py`)**:
   - `CLORE-MG`: 행 그룹 친화적 `RG-LPT` 샤딩(읽기 증폭 `1.0x`), 공유 호스트 슬랩 캐시, P2P KV 전송 `0`바이트 `Filter → Decode` 전환을 지원한다.
   - `CLORE-PP` (`ClorePipelineParallelEngine`): `QCOL2`의 레이어 파일 분리를 그대로 이용해 GPU `p`가 `layer_{l_start}..layer_{l_end-1}` 파일만 읽고 스테이지 간에는 작은 은닉 상태만 전달한다(P2P KV 전송 `0`바이트, Stage 0 Layer-0 템플릿 호이스팅 및 예외 안전 큐 종료 전파 포함).
4. **외부 서빙 엔진 플러그인 및 상위 라우터**:
   - **vLLM V1**: `src/lore/vllm/plugin.py`, `src/lore/vllm/connector.py`(`LOREKVConnectorV1`, `CLOREKVConnectorV1`, `LMCacheKVConnectorV1`), 공식 LMCache MP 연동 `official_lmcache.py`, 명시적 RPC 워커 `worker.py`.
   - **SGLang**: `src/lore/sglang/hicache.py`(`LOREHiCacheStorage`).
   - **웨이브 라우터**: `src/lore/integrations/router.py`(`BatchAdmissionRouter`).
   - **Quail 선택적 브리지**: `src/lore/quail/plugin.py`(`LOREQuailPlugin`) 및 QUAIL-B Substrait 어댑터 `src/lore/integrations/quailb.py`.

### Layer 5: 시맨틱 SQL·멀티모달 런타임 및 감사 CLI (`lore.runtime`, `lore.audit`, `lore.cli`)

- **DuckDB / PyArrow 벡터화 SQL 및 5대 연산자 런타임**: `src/lore/runtime/sql.py`와 `src/lore/runtime/multimodal.py`가 텍스트·이미지·오디오 입력 위에서 `FILTER`, `CLASSIFY`, `MAP`, `SCORE`, `JOIN` 5대 시맨틱 연산자를 구동한다.
- **재현성 감사 도구 및 CLI (`src/lore/cli.py`, `src/lore/audit/`)**: `lore explain`, `lore verify`, `lore compare` 서브커맨드를 제공한다.

---

## 3. 핵심 실행 메커니즘: 3-스트림 O(2) 핑퐁 파이프라인

```mermaid
sequenceDiagram
    participant PF as "LayerPrefetcher (백그라운드 스레드)"
    participant H2D as "CUDA h2d_stream (PCIe DMA)"
    participant RES as "CUDA restore_stream (nvCOMP / Unpack)"
    participant CMP as "CUDA compute_stream (GEMM + FA2/3/4)"

    PF->>PF: "layer_0, layer_1 코얼레싱 Range-GET -> 핀 메모리 슬롯"
    PF->>H2D: "layer_0 압축 페이로드 + 슬라이스 테이블 비동기 H2D"
    H2D->>RES: "h2d_done[0] 이벤트 기록 -> nvCOMP ANS + Triton 플레인 결합 (slot 0)"
    RES->>CMP: "restore_done[0] 이벤트 대기 (호스트 블로킹 0ms)"
    Note over CMP: "Layer 0: 공유 템플릿 Pre-RoPE 호이스팅 + Split FA + merge_attn_quant + MLP"
    PF->>H2D: "Layer 0 연산과 동시에 layer_1 비동기 H2D"
    H2D->>RES: "slot 1에 layer_1 선행 복원 (compute_done[0] 대기 불필요)"
    CMP->>RES: "Layer 0 완료 -> compute_done[0] 기록 (slot 0 재사용 허용)"
    Note over CMP: "Layer l 체크포인트: pilot_crc 조기 종료 평가 -> 확정 행 제거"
    CMP-->>PF: "생존 문서만 읽도록 미시작 레이어(l+2..L-1) 읽기 계획 원자적 재배선"
```

---

## 4. 성능 무회귀 달성을 위해 해결한 핵심 엔지니어링 과제

1. **호스트·리드아웃 오버헤드 제거 (`RTX A5000`, `SUPPORT-1` `+0.29% → -0.09%`)**: 매 배치 900개 슬라이스 `torch.stack` 및 미사용 `argmax().tolist()` 동기 D2H 복사를 제거하고 `weight.data_ptr()` 기반 후보 `lm_head` 가중치 캐시, `fa_version`·`_vllm_ops` 캐시, `lookup_doc_index` 단일 해시 조회를 적용해 6회 합산 시간·피크 메모리를 모두 원본 Quail 이하로 단축하면서 1,717건 로짓 해시를 100% 보존했다.
2. **HF `sdpa` 대 `QCOL2` 16건 판정 차이의 3자 수치 원인 규명**: 캐시 없는 순수 `vLLM` 전체 추론 대 HF `sdpa` 커널 스택 차이(`|margin| ≤ 0.125~0.50`)와 매크로 배치 cuBLAS 타일 축약·분할 LSE BF16 반올림 차이(`|margin| ≤ 0.25~1.25`)로 완전 분해했으며, 원본 Quail과 독립 `lore-kv` 간 차이는 `0 / 1,717`건임을 확인했다.
3. **BF16ZC GPU 복원 캐시(`DecodedLayerCache`) 및 다중 GPU `nvCOMP` 격리**: CPU Zstd 복원 결과를 레이아웃별로 용량 한도 내에서 GPU에 캐싱해 2회차 이후 읽기 `0`바이트를 달성하고, `(algorithm, device_idx, stream)` 키와 락으로 다중 GPU 동시 `nvCOMP` 디코드를 보호했다.
4. **Hopper `DeepGEMM` 16바이트 TMA 스케일 정렬 및 `CLORE-PP` FP8 정합화 (`2 × H100`)**: `(num_tokens + 3) & ~3` 패딩 뷰와 `CLORE-PP` Stage 0 Layer-0 호이스팅·예외 안전 큐 전파를 통해 `2 × H100` `Qwen3-4B-FP8` 다중 토큰 디코드 100% 비트 일치를 달성했다.

---

## 5. 실측 검증 요약

상세 실험 조건과 수치는 [paper-parity.ko.md](paper-parity.ko.md), [a5000.ko.md](a5000.ko.md), [h100.ko.md](h100.ko.md)를 참조한다.
