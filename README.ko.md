<div align="center">
  <p><a href="README.md">English</a> | <strong>한국어</strong></p>
  <img src="docs/assets/logo.svg" width="84" height="84" alt="Mold logo" />
  <h1>Mold</h1>
  <p><strong>설계하고, 분석하고, 처음부터 학습하자.</strong></p>
  <p>로컬 우선 LLM 아키텍처 편집기, 사전 검증 정적 분석기, 처음부터 구축하는 빌드 시스템</p>

  <p>
    <a href="https://github.com/jeonjw85/Mold/actions/workflows/ci.yml"><img src="https://github.com/jeonjw85/Mold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI" /></a>
    <a href="https://github.com/jeonjw85/Mold/releases"><img src="https://img.shields.io/github/v/release/jeonjw85/Mold" alt="Latest Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Apple%20MLX-Metal-black?logo=apple&logoColor=white" alt="Apple MLX" />
    <img src="https://img.shields.io/badge/Tauri-v2-24C8DB?logo=tauri&logoColor=white" alt="Tauri v2" />
    <img src="https://img.shields.io/badge/UI-KO%20%7C%20EN-4f8a5b" alt="Korean / English UI" />
  </p>
</div>

<p align="center">
  <img src="docs/assets/studio-compose.png" alt="Mold Studio Architecture Composer" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/demo.gif" alt="Mold Studio demo: Compose, Curator, Pretrain, Eval, Playground" width="900" />
  <br />
  <a href="docs/assets/demo.mp4">MP4 데모 보기</a>
</p>

Mold는 생성형 LLM을 처음부터 설계하고 분석하고 학습하려는 ML 엔지니어와 연구자를 위한
오픈소스 툴체인이다. 아키텍처를 시각적 편집기나 JSON으로 설계하고, GPU를 쓰기 전에
정적 분석으로 검증하며, 독립 실행 가능한 PyTorch 코드를 생성한다. 데이터 수집과 정제,
PyTorch 및 네이티브 Apple Silicon MLX 학습, 평가, 토큰 단위 디버깅까지 하나의 로컬
워크스페이스에서 처리할 수 있다.

## 주요 기능

- **아키텍처 IR 및 정적 분석**: MLA, SSM, MoE를 지원하는 2계층 순수 Python IR.
  정확한 파라미터 수 계산, VRAM/FLOPs/컨텍스트 분석, linter 진단, 하드웨어 호환성
  매트릭스를 제공한다.
- **독립 실행 가능한 PyTorch 코드 생성**: 깔끔한 `model.py`, `config.json`, `verify.py`를
  생성하고 `torch.device("meta")`에서 정확한 일치를 검증한다.
- **처음부터 구축하는 런타임**: Byte-Level BPE 토크나이저, memmap shards,
  PyTorch(`cuda` / `mps` / `cpu`) 및 네이티브 Apple MLX 백엔드, Safetensors 및
  GGUF v3 내보내기.
- **데이터, 포스트 트레이닝, 평가**: PII 마스킹과 MinHash 중복 제거를 포함한 데이터
  수집·정제, HF 공개 가중치 임포트, LoRA SFT / DPO / GRPO,
  Perplexity / Bits-Per-Byte / MCQ 평가, 토큰 단위 logprob 디버거.
- **Mold Studio**: 한국어/영어 UI를 지원하는 로컬 비주얼 IDE. 브라우저와 Tauri v2
  데스크톱 앱에서 모두 실행할 수 있다.

```mermaid
flowchart LR
    A[Curator] --> B[Tokens] --> C[Compose / JSON]
    C --> D[PyTorch Codegen] --> E[Pretrain]
    E --> F[Eval] --> G[Playground]
    F -. 선택 .-> H[Post-FT]
```

## 빠른 시작

```bash
# 1. Python 워크스페이스 의존성 설치
uv sync --dev

# 2. Mold Studio 프론트엔드 빌드
cd apps/mold-studio && pnpm install && pnpm build && cd ../..

# 3. Mold Studio 실행
uv run mold studio
```

브라우저에서 <http://127.0.0.1:8420>을 열거나 네이티브 데스크톱 앱을 실행한다:

```bash
cd apps/mold-studio
pnpm tauri:dev
```

## Studio 화면

|                           사전학습 워크벤치                            |                              플레이그라운드                              |
| :--------------------------------------------------------------------: | :----------------------------------------------------------------------: |
| <img src="docs/assets/studio-pretrain.png" alt="Pretrain workbench" /> | <img src="docs/assets/studio-playground.png" alt="Logprob playground" /> |

## 문서

| 가이드                                             | 내용                                                                                |
| -------------------------------------------------- | ----------------------------------------------------------------------------------- |
| [빠른 시작](docs/guides/quickstart.md)             | 요구사항, 설치, 실행, 첫 모델 따라 하기                                             |
| [Mold Studio 가이드](docs/guides/studio.md)        | Compose, JSON, PyTorch, Curator, Tokens, Pretrain, Eval, Playground, Tauri 데스크톱 |
| [아키텍처](docs/architecture.md)                   | IR, 분석기, 코드 생성, 런타임, 서버, 패키지, 내장 프리셋                            |
| [벤치마크 및 검증](docs/benchmarks.md)             | 파라미터 일치, MLX/PyTorch 검증, 로컬 학습 처리량, 평가 예시                        |
| [CLI 레퍼런스](docs/guides/cli.md)                 | 전체 명령어와 주요 워크플로                                                         |
| [데이터 및 학습](docs/guides/data-and-training.md) | 수집, 정제, 토크나이저, 사전학습, 포스트 트레이닝, 평가, 내보내기                   |
| [개발](docs/guides/development.md)                 | 저장소 구조, 테스트, 린트, 프론트엔드/Tauri 빌드, CI                                |

## 내장 프리셋

`blank` · `gpt2-124m` · `llama-150m` · `moe-300m` · `deepseek-mla-300m` · `hybrid-150m`

```bash
uv run mold presets
```

## 라이선스

[MIT](LICENSE)
