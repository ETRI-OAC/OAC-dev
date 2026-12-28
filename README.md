# OAC-dev · EXAONE 4.0 1.2B

`etri-omnicore`는 [EXAONE 4.0 1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B) 추론 중 선택한 디코더 층의 두 연산을 AMD XDNA2 NPU에서 실행합니다. [MLIR-AIE 1.3.4](https://github.com/Xilinx/mlir-aie/releases/tag/v1.3.4)와 IRON으로 데이터 경로를 구성하고 Peano로 AIE2P 커널을 컴파일합니다.

## ETRI-OmniCore 백엔드

| 실행 위치 | 연산 | 처리 단위 |
| --- | --- | --- |
| XDNA2 | 어텐션과 FFN 출력에 적용하는 가중 RMSNorm | BF16 2,048개, 학습된 가중치, ε = 1e-5 |
| XDNA2 | SwiGLU의 `SiLU(gate) * up` | BF16 4,096개를 2,048개씩 두 번 처리 |
| PyTorch CPU | 임베딩, 선형 투영, Q/K 정규화, RoPE, 어텐션, 잔차 덧셈, 최종 정규화, LM 헤드 | 선택하지 않은 층도 CPU에서 실행 |

### 설치와 빌드

Linux x86-64, Python 3.12, XRT와 `pyxrt`가 설치된 XDNA2 환경에서 실행합니다. 호스트 모델은 CPU용 PyTorch를 사용합니다.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-exaone4.txt
source /opt/xilinx/xrt/setup.sh
python -m oac.exaone4 build
```

`build/exaone4/{rmsnorm,swiglu}/`에 각각 `design.mlir`, `design.xclbin`, `insts.bin`을 만듭니다. NPU와 XRT 없이 중간 표현만 확인하려면 `python -m oac.exaone4 build --emit mlir -o build/ir`를 실행합니다.

> Peano 21 배포 휠의 파일명은 `py3-none`이고 내부 태그는 `cp310`입니다. 이 차이로 Python 3.12에서 `uv pip check`가 플랫폼 불일치를 보고합니다. 이 프로젝트는 휠에 들어 있는 `clang++` 실행 파일을 사용하며, 아래 실기기 테스트로 컴파일과 실행을 확인했습니다.

### 추론과 비교

`EXAONE4_MODEL`에 모델과 토크나이저가 있는 로컬 체크포인트 디렉터리를 지정합니다. 실행 중 가중치를 다운로드하지 않습니다.

```bash
export EXAONE4_MODEL=/path/to/EXAONE-4.0-1.2B
export OMP_NUM_THREADS=8
python -m oac.exaone4 run --model "$EXAONE4_MODEL" \
    --backend etri-omnicore --layers 0,1 --compare \
    --prompt '대한민국의 수도는 어디인가요?' --max-new-tokens 10
```

- `--layers`의 기본값은 `0`입니다. 쉼표로 여러 층을 지정하거나 `all`로 30개 층 전체에 적용합니다.
- `--compare`는 첫 생성 단계에서 원본 PyTorch 모델과 혼합 실행의 로짓 코사인 유사도, 상대 L2 오차, 최상위 토큰 ID를 출력합니다. `npu_calls`는 프롬프트 처리와 후속 생성 중 실제로 완료된 연산별 NPU 호출 수입니다.
- CPU 실행은 `--backend torch`로 선택합니다. XDNA2 실행 중 오류가 발생하면 해당 오류를 반환합니다.

위 질문을 `--layers all`로 실행했을 때 두 경로 모두 “대한민국의 수도는 서울입니다.”를 생성했습니다. 첫 토큰 로짓의 코사인 유사도는 0.99976, 상대 L2 오차는 0.02181이었습니다. 단일 프롬프트 결과이며 BF16 반올림과 SiLU 근사로 생성 결과가 달라질 수 있습니다. 현재 한 행마다 동기식으로 NPU를 호출하므로 전송과 호출 비용이 큽니다.

### 구현과 검증

- [데이터 경로와 커널](oac/backends/etri_omnicore/)은 [FastFlow SDK](https://github.com/ROCm/FastFlow-SDK/tree/168984329f0888bce50dc21abd400b37862e7188)의 [가중 행 연산](https://github.com/amd/IRON/blob/b7e8ea91eaad163c01fbc93e9253eb66163d4fce/iron/common/elementwise.py)과 [SwiGLU](https://github.com/Xilinx/mlir-aie/blob/e5a3fa14879d2049295e2baff02fcc6a82697e73/aie_kernels/activation/swiglu.cc)를 참고했습니다. 두 입력이 이미 투영된 EXAONE에 맞춰 게이트와 상향 투영 결과를 직접 받습니다.
- [모델 어댑터](oac/exaone4/model.py)의 `offload(model, backend, layers)`는 선택한 모듈을 일시적으로 교체하고, 예외가 발생해도 원래 모듈을 복원합니다. `model.eval()`과 `torch.inference_mode()`에서 사용합니다.

```bash
# 실기기 없이 MLIR과 모델 어댑터 검증
python -m unittest discover -s tests -v

# XDNA2에서 두 커널의 수치 오차와 실제 모델의 로짓, NPU 호출 횟수 검증
OAC_TEST_NPU=1 EXAONE4_MODEL="$EXAONE4_MODEL" python -m unittest discover -s tests -v
```

## 기본 DMA 템플릿

커널 연산 없이 호스트에서 보낸 `i32` 원소 4,096개를 256개씩 나눠 메모리 타일을 거쳐 그대로 돌려보냅니다. 이 예제만 사용할 때는 별도 가상환경에서 `requirements.txt`만 설치하면 됩니다.

### MLIR 생성

Linux x86-64, Python 3.12, `uv` 기준입니다. 이 단계는 NPU와 XRT 없이 실행할 수 있습니다.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

python -m oac examples/passthrough.toml
aie-opt build/mlir/design.mlir -o /dev/null
python -m unittest discover -s tests -v
```

### XRT 빌드와 실기기 검증

빌드에는 XRT의 `xclbinutil`이 필요합니다. 실기기 테스트에는 NPU2와 Python 3.12용 `pyxrt`도 필요합니다.

```bash
source /opt/xilinx/xrt/setup.sh
python -m oac examples/passthrough.toml --emit xclbin
OAC_TEST_NPU=1 python -m unittest discover -s tests -v
```

`build/xclbin/`에 `design.mlir`, `design.xclbin`, `insts.bin`이 생성됩니다. `-o 경로`로 출력 디렉터리를 지정할 수 있습니다. 실기기 테스트는 임시 디렉터리에 다시 빌드한 뒤 난수 입력과 NPU 출력을 원소별로 비교합니다.

### 템플릿 수정

[examples/passthrough.toml](examples/passthrough.toml)에서 타깃과 전송 단위를 바꿀 수 있습니다. 두 타깃 모두 AIE 배열의 한 열을 사용합니다.

| 설정 | 의미 | 예제 값 |
| --- | --- | --- |
| `target` | 기기 계열 (`npu1` 또는 `npu2`) | `npu2` |
| `dtype` | 원소 자료형 (`i8`, `i16`, `i32`, `bf16`, `f32`) | `i32` |
| `elements` | 호스트 버퍼 하나의 전체 원소 수 | `4096` |
| `tile_elements` | FIFO 객체 하나의 원소 수 | `256` |

`elements`는 `tile_elements`의 배수여야 하며 FIFO 객체 하나의 크기는 4바이트 단위여야 합니다.

연산을 추가할 때는 [oac/design.py](oac/design.py)의 `inputs.cons().forward(...)` 자리에 출력용 `ObjectFifo`와 `Worker`를 연결하고, `runtime.sequence` 안에서 `runtime.start(worker)`를 호출합니다. 컴파일 옵션과 결과 파일 처리는 [oac/compiler.py](oac/compiler.py)에 분리했습니다.
