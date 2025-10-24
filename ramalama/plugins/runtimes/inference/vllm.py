from __future__ import annotations

import argparse
import os
from http.client import HTTPConnection
from typing import Any, Optional

from ramalama.cli import suppressCompleter
from ramalama.common import ContainerEntryPoint
from ramalama.config import ActiveConfig
from ramalama.logger import logger
from ramalama.plugins.runtimes.inference.common import ContainerizedInferenceRuntimePlugin
from ramalama.tls import add_tls_args, tls_paths
from ramalama.transports.transport_factory import New

_VLLM_DEFAULT_IMAGE = "docker.io/vllm/vllm-openai:latest"

_VLLM_IMAGES: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "docker.io/vllm/vllm-openai",
    "HIP_VISIBLE_DEVICES": "docker.io/vllm/vllm-openai-rocm",
    "INTEL_VISIBLE_DEVICES": "docker.io/intel/vllm",
    "QAIC_VISIBLE_DEVICES": "ghcr.io/qualcomm/cloud_ai_inference_vllm:1.23.2.0",
}

# A cold start on Cloud AI 100 ahead-of-time compiles the model to a QPC via
# QEfficient before vLLM can serve it; that alone took ~210s for a 135M model
# in testing, well past the base 180s default, with larger models taking
# longer still.
_QAIC_SERVICE_READY_TIMEOUT = 1800


def _check_qaic_gguf_compat(model: Any) -> None:
    """Qualcomm's cloud_ai_inference_vllm image rejects GGUF models at startup
    (ModelConfig validation: "gguf quantization is currently not supported in
    qaic"), after the container is already running. Catch that up front with a
    clear error instead of a crash loop.
    """
    if "QAIC_VISIBLE_DEVICES" not in os.environ:
        return

    try:
        ref_file = model.model_store.get_ref_file(model.model_tag)
    except Exception:
        return  # not a locally-stored model (e.g. OCI, API transport); can't tell, so don't block it

    if ref_file is None or ref_file.safetensor_model_files or not ref_file.model_files:
        return

    raise ValueError(
        f"model '{model.model}' is a GGUF model, which Qualcomm Cloud AI 100's vLLM image "
        "does not support. Use a non-GGUF (safetensors) model instead, e.g. a huggingface:// "
        "reference that resolves to safetensors rather than GGUF."
    )


class VllmPlugin(ContainerizedInferenceRuntimePlugin):
    @property
    def name(self) -> str:
        return "vllm"

    def _cmd_run(self, args: argparse.Namespace) -> list[str]:
        cmd: list[str] = []

        is_container = args.container
        should_generate = getattr(args, 'generate', None) is not None
        dry_run = getattr(args, 'dryrun', False)

        model = New(args.MODEL, args) if hasattr(args, 'MODEL') else None

        if is_container:
            cmd.append(ContainerEntryPoint())
        else:
            cmd += ["python3", "-m", "vllm.entrypoints.openai.api_server"]

        if model is not None:
            _check_qaic_gguf_compat(model)
            model_path = model._get_entry_model_path(is_container, should_generate, dry_run)
            cmd += ["--model", model_path]
            cmd += ["--served-model-name", model.model_alias]
            chat_template_path = model._get_chat_template_path(is_container, should_generate, dry_run)
            if chat_template_path:
                cmd += ["--chat-template", str(chat_template_path)]

        ctx_size = getattr(args, 'ctx_size', None)
        if ctx_size:
            cmd += ["--max-model-len", str(ctx_size)]

        # --host: use :: in container, or the configured host otherwise
        host = '::' if is_container else getattr(args, 'host', None)
        if host is not None:
            cmd += ["--host", str(host)]

        port = getattr(args, 'port', None)
        if port is not None:
            cmd += ["--port", str(port)]

        seed = getattr(args, 'seed', None)
        if seed is not None:
            cmd += ["--seed", str(seed)]

        tls = tls_paths(args, is_container or should_generate)
        if tls:
            cmd += ["--ssl-certfile", tls.cert, "--ssl-keyfile", tls.key]

        runtime_args = getattr(args, 'runtime_args', None)
        if runtime_args:
            cmd.extend(runtime_args)

        return cmd

    _cmd_serve = _cmd_run

    def _add_inference_args(self, parser: "argparse.ArgumentParser", command: str, *, tls: bool = True) -> None:
        super()._add_inference_args(parser, command, tls=tls)
        if tls and command == "serve":
            # the vllm OpenAI API server terminates TLS itself
            add_tls_args(parser)

    def _add_max_model_len_arg(self, parser: "argparse.ArgumentParser") -> None:
        config = ActiveConfig()
        # --ctx-size is already registered by runtime_options(); add --max-model-len as a vllm-specific alias
        parser.add_argument(
            "--max-model-len",
            dest="ctx_size",
            type=int,
            default=config.ctx_size,
            help="model context length (sequence length); alias for --ctx-size",
            completer=suppressCompleter,
        )

    def _register_run_subcommand(self, subparsers: "argparse._SubParsersAction") -> "argparse.ArgumentParser":
        parser = super()._register_run_subcommand(subparsers)
        self._add_max_model_len_arg(parser)
        return parser

    def _register_serve_subcommand(self, subparsers: "argparse._SubParsersAction") -> "argparse.ArgumentParser":
        parser = super()._register_serve_subcommand(subparsers)
        self._add_max_model_len_arg(parser)
        return parser

    def get_container_image(self, config: Any, detected_gpu_type: str) -> Optional[str]:
        if detected_gpu_type:
            image = config.images.get(f"VLLM_{detected_gpu_type}") or _VLLM_IMAGES.get(detected_gpu_type)
            if image:
                return image

        return config.images.get("VLLM") or _VLLM_DEFAULT_IMAGE

    @property
    def service_ready_check_timeout(self) -> int:
        if "QAIC_VISIBLE_DEVICES" in os.environ:
            return _QAIC_SERVICE_READY_TIMEOUT
        return super().service_ready_check_timeout

    def service_ready_check(self, conn: HTTPConnection, args: Any, model_name: Optional[str] = None) -> bool:
        conn.request("GET", "/ping")
        resp = conn.getresponse()
        container_name = f"container {args.name}" if getattr(args, 'container', None) else 'server'
        if resp.status != 200:
            logger.debug(f"{self.name} {container_name} /ping status code: {resp.status}: {resp.reason}")
            return False
        logger.debug(f"{self.name} {container_name} is ready")
        return True
