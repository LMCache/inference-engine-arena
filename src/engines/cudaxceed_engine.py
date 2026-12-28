import json
import os
import shlex
import subprocess
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

from src.engines.base_engine import BaseEngine
from src.utils.docker_utils import (
    extract_container_environment_variables,
    get_container_status,
    get_global_gpu_info,
    run_docker_command,
    stream_container_logs,
)
from src.utils.utils import (
    get_environment_variables_from_command_line,
    stream_process_output,
)


class CUDAXceedEngine(BaseEngine):
    """
    Inference Engine Arena adapter for CUDAXceed (`vx serve`).

    Supports two execution modes:
      1. Docker mode (default): runs `cudaxceed:latest` (or `VX_DOCKER_IMAGE`) with `--gpus all`.
      2. Native binary mode: set `VX_BIN=/path/to/vx` (or pass `vx_bin=...`) to launch `vx serve`
         directly on Linux or Windows hosts without Docker overhead.

    Example:
        arena start cudaxceed /models/llama-3.1-8b-fitq.gguf --port 8080 --slots 16 --ctx 16384
    """

    engine_type = "cudaxceed"
    DEFAULT_PORT = 8080
    DEFAULT_STARTUP_TIMEOUT = 1800
    DEFAULT_IMAGE = "ghcr.io/wjsghk7664/cudaxceed:v1.1.0"

    def __init__(self, model: str, **kwargs: Any):
        super().__init__(model=model, **kwargs)

        self.port: int = int(kwargs.pop("port", self.DEFAULT_PORT))
        self.docker_image: str = kwargs.pop(
            "image", os.environ.get("VX_DOCKER_IMAGE", self.DEFAULT_IMAGE)
        )
        self.vx_bin: Optional[str] = kwargs.pop("vx_bin", os.environ.get("VX_BIN"))
        self.model_dir: Optional[str] = kwargs.pop(
            "model_dir", os.environ.get("VX_MODELS_DIR")
        )
        self.served_model_name: Optional[str] = kwargs.pop("model_id", None)
        self.gpu_devices: Optional[str] = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.startup_timeout: int = int(
            kwargs.pop("startup_timeout", self.DEFAULT_STARTUP_TIMEOUT)
        )
        self.hf_cache_dir: str = os.environ.get(
            "HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        )

        self.engine_args: Dict[str, Any] = {}
        self.env_vars: Dict[str, str] = {}
        self.full_engine_args: Dict[str, Any] = {}
        self.full_env_vars: Dict[str, str] = {}
        self._native_proc: Optional[subprocess.Popen] = None

        for key, value in kwargs.items():
            self.engine_args[key] = value

    def _build_vx_serve_args(self, host: str, model_arg: str) -> List[str]:
        has_tok_dir = "tok_dir" in self.engine_args or "tok-dir" in self.engine_args
        is_mock_tok_only = (
            self.engine_args.get("backend") == "mock"
            and has_tok_dir
            and not os.path.exists(model_arg)
        )
        args: List[str] = ["serve"]
        if not is_mock_tok_only:
            args.extend(["--model", model_arg])
        args.extend([
            "--host",
            host,
            "--port",
            str(self.port),
        ])
        if host != "127.0.0.1" and "api-key" not in self.engine_args and "api_key" not in self.engine_args:
            args.append("--allow-unauthenticated")
        eff_model_id = self.served_model_name or (model_arg if is_mock_tok_only else None)
        if eff_model_id:
            args.extend(["--model-id", eff_model_id])

        for raw_key, value in self.engine_args.items():
            flag = "--" + raw_key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    args.append(flag)
            elif value is not None:
                args.extend([flag, str(value)])
        return args

    def _wait_ready(self, check_exited) -> bool:
        start_time = time.time()
        while time.time() - start_time < self.startup_timeout:
            if check_exited():
                return False
            if self._check_if_ready():
                self.status = "running"
                return True
            time.sleep(1.5)
        return False

    def _start_native(self, stream_logs: bool = True) -> bool:
        assert self.vx_bin is not None
        cmd = [self.vx_bin] + self._build_vx_serve_args("127.0.0.1", self.model)
        env = os.environ.copy()
        self.env_vars = {k: v for k, v in env.items() if k.startswith(("VX_", "AXD_", "CX_"))}
        self.full_env_vars = dict(self.env_vars)
        self.full_engine_args = {"cmd": shlex.join(cmd) if hasattr(shlex, "join") else " ".join(cmd)}

        stdout_target = None if stream_logs else subprocess.DEVNULL
        self._native_proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=stdout_target,
            stderr=subprocess.STDOUT if stream_logs else subprocess.DEVNULL,
        )
        self.container_id = f"native-pid-{self._native_proc.pid}"
        self.status = "starting"

        ready = self._wait_ready(lambda: self._native_proc is not None and self._native_proc.poll() is not None)
        if ready:
            return True
        self.stop()
        return False

    def start(self, stream_logs: bool = True) -> bool:
        if self.vx_bin:
            return self._start_native(stream_logs=stream_logs)

        image_name = self.docker_image
        if not run_docker_command(["docker", "image", "inspect", image_name])["success"]:
            if stream_process_output(["docker", "pull", image_name]) != 0:
                return False

        docker_cmd: List[str] = [
            "docker",
            "run",
            "-d",
            "--name",
            f"{self.name}_arena_{os.urandom(4).hex()}",
            "--gpus",
            "all",
            "--ipc=host",
            "-p",
            f"{self.port}:{self.port}",
            "-v",
            f"{self.hf_cache_dir}:/root/.cache/huggingface",
        ]
        if self.gpu_devices:
            docker_cmd.extend(["--env", f"CUDA_VISIBLE_DEVICES={self.gpu_devices}"])

        model_arg = self.model
        if os.path.exists(self.model):
            abs_model = os.path.abspath(self.model)
            host_dir = abs_model if os.path.isdir(abs_model) else os.path.dirname(abs_model)
            docker_cmd.extend(["-v", f"{host_dir}:/models:ro"])
            model_arg = "/models" if os.path.isdir(abs_model) else f"/models/{os.path.basename(abs_model)}"
        elif self.model_dir and os.path.isdir(self.model_dir):
            docker_cmd.extend(["-v", f"{os.path.abspath(self.model_dir)}:/models:ro"])

        self.env_vars = get_environment_variables_from_command_line("VX")
        for env_name, env_value in self.env_vars.items():
            docker_cmd.extend(["--env", f"{env_name}={env_value}"])

        docker_cmd.append(image_name)
        docker_cmd.extend(self._build_vx_serve_args("0.0.0.0", model_arg))

        result = run_docker_command(docker_cmd)
        if not result["success"]:
            return False

        self.container_id = result["output"].strip()
        self.status = "starting"

        stop_event = threading.Event()
        log_thread = None
        if stream_logs:
            log_thread = threading.Thread(
                target=stream_container_logs,
                args=(self.container_id, stop_event),
                daemon=True,
            )
            log_thread.start()

        try:
            ready = self._wait_ready(lambda: get_container_status(self.container_id) == "exited")
        finally:
            if log_thread is not None:
                stop_event.set()
                log_thread.join(timeout=1.0)

        if ready:
            self.full_engine_args = self.get_full_engine_args()
            inspect_res = run_docker_command(["docker", "container", "inspect", self.container_id])
            if inspect_res["success"]:
                try:
                    details = json.loads(inspect_res["output"])
                    if details and isinstance(details, list):
                        self.full_env_vars = extract_container_environment_variables(details[0], "VX")
                except Exception:
                    self.full_env_vars = dict(self.env_vars)
            else:
                self.full_env_vars = dict(self.env_vars)
            return True
        self.stop()
        return False

    def get_gpu_info(self) -> Dict[str, Any]:
        if self._native_proc is not None:
            if self.status != "running":
                return {"success": False, "error": "Engine not running"}
            info = get_global_gpu_info()
            if not info.get("success", False):
                return info
            if self.gpu_devices:
                try:
                    wanted = {int(x.strip()) for x in self.gpu_devices.split(",") if x.strip()}
                    gpus = [g for g in info.get("gpus", []) if g.get("index") in wanted]
                    return {"success": True, "num_gpus": len(gpus), "gpus": gpus}
                except ValueError:
                    pass
            return info
        return super().get_gpu_info()

    def stop(self) -> bool:
        if self._native_proc is not None:
            if self._native_proc.poll() is None:
                self._native_proc.terminate()
                try:
                    self._native_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._native_proc.kill()
            self._native_proc = None
            self.status = "stopped"
            return True
        return super().stop()

    def get_endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _check_if_ready(self) -> bool:
        return self.is_healthy()

    def _http_get_json(self, path: str, timeout: float = 2.0) -> tuple[int, Any]:
        url = f"{self.get_endpoint()}{path}"
        if requests is not None:
            resp = requests.get(url, timeout=timeout)
            try:
                return resp.status_code, resp.json()
            except Exception:
                return resp.status_code, resp.text
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw

    def is_healthy(self) -> bool:
        try:
            code, _ = self._http_get_json("/health", timeout=2.0)
            return code == 200
        except Exception:
            return False

    def get_version(self) -> str:
        for path in ("/version", "/props"):
            try:
                code, data = self._http_get_json(path, timeout=2.0)
                if code == 200 and isinstance(data, dict):
                    if "version" in data:
                        return str(data["version"])
                    if "build_info" in data:
                        return str(data["build_info"])
            except Exception:
                pass
        return "1.1.0"

    def get_full_engine_args(self) -> Dict[str, Any]:
        try:
            code, data = self._http_get_json("/v1/status", timeout=2.0)
            if code == 200 and isinstance(data, dict):
                return data
        except Exception:
            pass
        return dict(self.engine_args)
