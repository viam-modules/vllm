# vllm

A [Viam](https://viam.com) module (`viam:vllm`) that serves open-weight LLMs on your own GPUs with
[vLLM](https://github.com/vllm-project/vllm), behind Viam's chat model API.

## `viam:vllm:vllm` (API `rdk:service:chat_model`)


A Viam chat model service backed by a local vLLM server. It runs `vllm serve` with the base model and
your LoRA adapters on localhost, restarts it if it exits, and implements the ChatModel API
(streaming `Chat` with tools, `ListModels`, `CountTokens`, `Embed`, `LoadAdapter`, `UnloadAdapter`) by
passing requests to vLLM's OpenAI-compatible endpoints. Any Viam SDK or app can call it like any other
service.

```json
{
  "name": "vllm",
  "api": "rdk:service:chat_model",
  "model": "viam:vllm:vllm",
  "attributes": {
    "base_model": "Qwen/Qwen3.8-27B",
    "lora_modules": { "me": "/data/adapters/me" },
    "tensor_parallel_size": 2
  }
}
```

`base_model`, each `lora_modules` entry, and `LoadAdapter`'s path can be any of:

- **A local path**: absolute, `./relative`, `~/...`, or `file://...`. Symlinks such as `runs/latest`
  are resolved when vLLM starts, so restart the service after training a new adapter.
- **A URL to download**: `https://.../adapter.tar.gz` (also `.tgz`, `.tar`, `.zip`, or a single file).
  It's downloaded once into `models_dir/url` and unpacked. An archive
  with one top-level directory resolves to that directory. `hf_token` is sent to huggingface.co URLs.
- **A model package in the Viam registry**, the same way the built-in ML model services load them:
  add the package to the machine config and use its path placeholder, which viam-server replaces with
  the package's local directory before the module sees the config:

  ```json
  "packages": [{ "name": "qwen", "package": "<org id>/qwen3.8-27b", "type": "ml_model", "version": "latest" }],
  ...
  "base_model": "${packages.ml_model.qwen}"
  ```

  Adapters trained on private data are better kept as local paths than uploaded to the registry.
- **A Hugging Face id** such as `Qwen/Qwen3.8-27B`, which vLLM downloads itself (`hf_token` is passed
  to it as `HF_TOKEN`).

Optional: `served_model_name` (default: the Hugging Face id, or the directory name for a path or URL),
`default_model` (the model for requests that name none; set it to `me` to make the adapter the default),
`runtime_adapters` (default true: starts vLLM with `--enable-lora` and
`VLLM_ALLOW_RUNTIME_LORA_UPDATING`, so `LoadAdapter` works, and adapters loaded that way come back if
vLLM restarts; an adapter loaded at runtime wins over a `lora_modules` entry with the same name),
`adapter_defaults` (request fields sent for every LoRA adapter; with a reasoning parser the default is
`{"chat_template_kwargs": {"enable_thinking": false}}`, because adapters are usually trained with thinking off;
`{}` sends nothing), `model_defaults` (per model id, e.g. `{"me": {"temperature": 0.7}}`; a request's own
settings win), `host` (`127.0.0.1`), `port` (8000), `max_model_len` (32768), `max_num_seqs` (256),
`max_lora_rank` (64), `gpu_memory_utilization`, `tool_call_parser` (`qwen3_coder` for Qwen3.x, else
`hermes`; match it to the model's chat template, or `none`), `reasoning_parser` (`qwen3` for Qwen3.x),
`extra_args`, `env`, `hf_token`. A request's `reasoning` turns thinking on or off
(`chat_template_kwargs.enable_thinking`) and sets vLLM's `reasoning_effort`; vLLM has no thinking budget,
so `budget_tokens` is ignored. Audio parts go to vLLM as `input_audio` (for audio models such as
Qwen2-Audio); a request for an audio reply is refused, since vLLM only answers in text. A request's `extra` map
is merged into the vLLM request body, for vLLM-only options such as `repetition_penalty`.
DoCommand `{"command": "status"}` shows the phase (installing, resolving models, starting, running),
GPUs, the command line, pid, restarts, why vLLM last exited, and the served models once it's ready.
`{"command": "logs"}` shows the last output lines. `{"command": "load_adapter", "name": "me", "path": "..."}`
and `{"command": "unload_adapter", "name": "me"}` do what `LoadAdapter`/`UnloadAdapter` do, for callers that
only have DoCommand (a training job, say). Runtime-loaded adapters are saved in
`$VIAM_MODULE_DATA/vllm-adapters-<name>.json` and served again after a module restart.

**Installs itself.** Leave `command` out and, if `vllm` isn't on PATH, the service installs it on
first start: it fetches uv, builds a Python 3.12 virtualenv in `$VIAM_MODULE_DATA/vllm-venv`, and
`pip install`s vLLM (`vllm_version` pins it; `auto_install: false` turns this off). Model weights
download to `models_dir` (default `~/vllm-models`, so `/root/vllm-models` under viam-server). That download is
several GB, so the first start takes a while; status shows the phase. The NVIDIA driver is the one
thing it won't install, since that needs a reboot: status reports `gpu_error` if `nvidia-smi` is
missing (`sudo ubuntu-drivers install --gpgpu`, then reboot).

**Simple chat bot, no Mongo.** DoCommand `{"command": "chat", "text": "hello"}` answers from the
served model and remembers the conversation in memory (`session_id`, default `default`;
`{"command": "reset"}` clears it). Optional `system`, `model` (default: `default_model`, else the base model),
`max_tokens`, `temperature`. Pass `messages` (`[{"role": "user", "content": "..."}]`) instead of
`text` to send a whole conversation statelessly. For tools, saved sessions, and a web UI, use [viam-modules/chat-agent](https://github.com/viam-modules/chat-agent).
Minimal config for a GPU box: `{"base_model": "Qwen/Qwen3.8-27B", "tensor_parallel_size": 2}`. Viam SDKs
can call the ChatModel API instead for streaming and tools.

## Development

```sh
make build        # bin/vllm-module
make test         # go test -race ./...
make module.tar.gz
```

Tests use a fake vLLM server, so they need no GPU.

## License

Apache 2.0
