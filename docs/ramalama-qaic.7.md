% ramalama 7

# Setting Up RamaLama with Qualcomm Cloud AI 100 (qaic) Support on Linux systems

This guide walks through the steps required to set up RamaLama with Qualcomm Cloud AI 100 support.
 - [Background](#background)
 - [Hardware](#hardware)
 - [Model](#model)
 - [Docker](#docker)
 - [HISTORY](#history)

## Background

**Qualcomm Cloud AI 100** is a family of PCIe accelerator cards built for datacenter AI inference.

RamaLama detects a Cloud AI 100 card on the host by running `/opt/qti-aic/tools/qaic-util`, part of the
Qualcomm Cloud AI SDK (the Apps SDK installed under `/opt/qti-aic`). When detected, RamaLama sets
`QAIC_VISIBLE_DEVICES` to the discovered device links.

## Hardware

### Qualcomm Cloud AI 100

- If you have trouble with a Cloud AI 100 device, please create an issue with a **[qaic]** prefix/tag.
- If you are running successfully with a Cloud AI 100 device, please help document the devices and
  driver versions you tested with in this page.

## Model

llama.cpp has no native GGML backend for Cloud AI 100, so `ramalama run`/`ramalama serve` with the
default `llama.cpp` runtime falls back to a CPU-only build on a qaic host.

To actually accelerate inference on Cloud AI 100, use the `vllm` runtime instead. RamaLama selects
Qualcomm's own vLLM image (`ghcr.io/qualcomm/cloud_ai_inference_vllm:1.23.2.0`), which bundles Cloud AI 100 support,
whenever a qaic device is detected:

```bash
ramalama --runtime vllm serve -d -p 8080 ollama://smollm:135m
```

## Docker
### Install the Qualcomm Cloud AI SDK
Make sure the Qualcomm Cloud AI Apps SDK is installed on the host, including the `qaic-util` tool under
`/opt/qti-aic/tools`, and that the host has the `qaic` kernel driver loaded.

### Build Images
Go to `ramalama` directory and build using make.
```bash
make build IMAGE=qaic
make install
```

You can test the CPU-fallback image with:
```bash
export QAIC_VISIBLE_DEVICES=0
ramalama --image quay.io/ramalama/qaic:latest serve -d -p 8080 -name ollama://smollm:135m
```

Or pull Qualcomm's vLLM image directly for accelerated serving:
```bash
ramalama --runtime vllm serve -d -p 8080 ollama://smollm:135m
```

Other using guides see RamaLama ([README.md](https://github.com/containers/ramalama/blob/main/README.md))

## HISTORY
Dec 2026, Originally compiled
