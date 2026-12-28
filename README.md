# OAC-dev

[MLIR-AIE 1.3.4](https://github.com/Xilinx/mlir-aie/releases/tag/v1.3.4)와 IRON으로 만든 NPU 컴파일러 템플릿입니다. TOML 설정을 읽어 IRON으로 MLIR을 생성하고, 필요하면 `aiecc`로 XRT용 `xclbin`과 NPU 명령을 만듭니다.

기본 예제는 호스트에서 보낸 `i32` 원소 4,096개를 256개씩 나눠 메모리 타일을 거쳐 그대로 돌려보냅니다. 모델 로딩과 연산 커널은 포함하지 않습니다.

## MLIR 생성

Linux x86-64, Python 3.12, `uv` 기준입니다. 이 단계는 NPU와 XRT 없이 실행할 수 있습니다.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

python -m oac examples/passthrough.toml
aie-opt build/mlir/design.mlir -o /dev/null
python -m unittest discover -s tests -v
```

## XRT 빌드와 실기기 검증

빌드에는 XRT의 `xclbinutil`이 필요합니다. 실기기 테스트에는 NPU2와 Python 3.12용 `pyxrt`도 필요합니다.

```bash
source /opt/xilinx/xrt/setup.sh
python -m oac examples/passthrough.toml --emit xclbin
OAC_TEST_NPU=1 python -m unittest discover -s tests -v
```

`build/xclbin/`에 `design.mlir`, `design.xclbin`, `insts.bin`이 생성됩니다. `-o 경로`로 출력 디렉터리를 지정할 수 있습니다. 실기기 테스트는 임시 디렉터리에 다시 빌드한 뒤 난수 입력과 NPU 출력을 원소별로 비교합니다.

## 템플릿 수정

[examples/passthrough.toml](examples/passthrough.toml)에서 타깃과 전송 단위를 바꿀 수 있습니다. 두 타깃 모두 AIE 배열의 한 열을 사용합니다.

| 설정 | 의미 | 예제 값 |
| --- | --- | --- |
| `target` | 기기 계열 (`npu1` 또는 `npu2`) | `npu2` |
| `dtype` | 원소 자료형 (`i8`, `i16`, `i32`, `bf16`, `f32`) | `i32` |
| `elements` | 호스트 버퍼 하나의 전체 원소 수 | `4096` |
| `tile_elements` | FIFO 객체 하나의 원소 수 | `256` |

`elements`는 `tile_elements`의 배수여야 하며 FIFO 객체 하나의 크기는 4바이트 단위여야 합니다.

연산을 추가할 때는 [oac/design.py](oac/design.py)의 `inputs.cons().forward(...)` 자리에 출력용 `ObjectFifo`와 `Worker`를 연결하고, `runtime.sequence` 안에서 `runtime.start(worker)`를 호출합니다. 컴파일 옵션과 결과 파일 처리는 [oac/compiler.py](oac/compiler.py)에 분리했습니다.
