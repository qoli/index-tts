# macOS / Apple Silicon maintenance

This fork follows the current official IndexTTS2 repository while keeping a
reproducible local setup for Apple Silicon. The commands below were verified on
macOS with an MPS-capable Mac.

## Environment

The repository pins Python 3.11.13 in `.python-version`. Install that version
with your preferred Python version manager if `uv` cannot download it directly,
then create the environment with:

```bash
uv sync --extra webui --extra test
```

Do not use `--all-extras` on macOS. Some optional extras target CUDA,
DeepSpeed, FlashAttention, or Triton and are not part of the MPS setup.

## Model resources

To download the model and auxiliary resources into the default directory:

```bash
uv run indextts2 download --source huggingface --model-dir checkpoints --no-save
```

The same command can migrate an existing IndexTTS2 Hugging Face cache into the
fixed auxiliary-model layout expected by the current CLI, avoiding duplicate
downloads when the files are already present.

Check the complete local setup before synthesis:

```bash
uv run indextts2 check --model-dir checkpoints --device mps
```

The report should show the model directory, required model files, Python
packages, and MPS as available.

## MPS synthesis smoke test

The following command uses the absolute paths of the locally verified checkout,
existing reference recording, model directory, and output file. It can be
copied directly into Terminal:

```bash
mkdir -p /Volumes/Data/Github/index-tts-update/outputs

PYTORCH_ENABLE_MPS_FALLBACK=1 \
  /Volumes/Data/Github/index-tts-update/.venv/bin/indextts2 synth \
  --text "你好，IndexTTS2 更新完成。" \
  --voice /Volumes/Data/Github/index-tts/voiceReference.mp3 \
  --output /Volumes/Data/Github/index-tts-update/outputs/mps-smoke.wav \
  --model-dir /Volumes/Data/Github/index-tts-update/checkpoints \
  --device mps \
  --fp16
```

For another checkout or reference recording, replace those four absolute paths
while keeping the same command options.

`PYTORCH_ENABLE_MPS_FALLBACK=1` permits individual unsupported operators to run
on CPU while the supported workload remains on MPS. Do not disable PyTorch's
MPS memory safety watermark; resolve memory pressure by shortening the request
or closing competing workloads instead.

## Verification

Run the platform-independent suites after dependency or CLI changes:

```bash
uv run pytest cli_tests -q
uv run pytest tests -m "not gpu" -q
```

The real synthesis smoke test remains necessary because unit tests do not prove
that the model files, reference audio, PyTorch, and MPS backend work together.
