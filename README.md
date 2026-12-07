# Whisper large-v3-turbo — ONNX (int8) with cross-attention outputs for token timestamps

Whisper **large-v3-turbo**, exported to ONNX for [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). The decoder has a 4th output `cross_attention_weights`; this lets sherpa-onnx return **token-level timestamps** (`enable_token_timestamps`). The standard sherpa-onnx Whisper models do not provide token timestamps.

## Files
| File | Description |
|---|---|
| `turbo-encoder.int8.onnx` | Encoder, int8 dynamic quantization |
| `turbo-decoder.int8.onnx` | Decoder with cross-attention output, int8 dynamic quantization |
| `turbo-tokens.txt` | Token table |

## How it was produced
- Source weights: OpenAI Whisper `turbo` (large-v3-turbo) checkpoint, as downloaded by `openai-whisper` 20240930 (`whisper.load_model("turbo")`, URL `https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt`).
- Export script: [`scripts/whisper/export-onnx-with-attention.py`](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/whisper/export-onnx-with-attention.py) from k2-fsa/sherpa-onnx, commit `eca2bc57fc7dce9e8044b3a62d0a3c88da70da78`, run as `--model turbo`.
  - The script uses `export_onnx.py` from the same folder.
  - The script applies `onnxruntime.quantization.quantize_dynamic` (QInt8) to produce the int8 files.
- Toolchain: Python 3.12, torch 2.5.1 (CPU), openai-whisper 20240930, onnx 1.17.0, onnxruntime 1.20.1.
- No retraining or fine-tuning. **Modifications** to the original weights: format conversion to ONNX, added cross-attention outputs, and int8 dynamic quantization.

## Usage (sherpa-onnx)
```python
import sherpa_onnx
rec = sherpa_onnx.OfflineRecognizer.from_whisper(
    encoder="turbo-encoder.int8.onnx", decoder="turbo-decoder.int8.onnx", tokens="turbo-tokens.txt",
    language="tr", task="transcribe", enable_token_timestamps=True)
```
Kotlin/Android: `OfflineWhisperModelConfig(encoder=…, decoder=…, enableTokenTimestamps = true)`.

The token timestamps come from DTW over cross-attention. Near silence, a token can be placed early and get a long duration. Treat a token longer than ~0.5 s as having absorbed the preceding gap.

## Licenses
- **Whisper code and model weights:** MIT License, Copyright (c) 2022 OpenAI. The openai/whisper README states that "Whisper's code and model weights are released under the MIT License".
  - Repository: https://github.com/openai/whisper
  - License text: https://github.com/openai/whisper/blob/main/LICENSE
  - Full text in `LICENSE`.
- **sherpa-onnx (export scripts):** Apache License 2.0.
  - License text: https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE
  - Script copyright headers: `export-onnx-with-attention.py` © 2025 Posit Software, PBC; `export-onnx.py` © 2023 Xiaomi Corp. (adapted from https://github.com/TadaoYamaoka/whisper/blob/main/to_onnx.py).
  - The scripts themselves are **not** included here; only their output.
  - The Apache-2.0 text is included in `LICENSE` for attribution.
- See `NOTICE` for attribution and the statement of changes.

## Türkçe özet
Bu paket, OpenAI Whisper large-v3-turbo modelinin sherpa-onnx için ONNX'e dönüştürülmüş, int8 nicelenmiş sürümüdür. Decoder'a çapraz dikkat (cross-attention) çıktısı eklenmiştir; bu sayede sherpa-onnx `enable_token_timestamps` ile token düzeyinde zaman damgası verir. Model yeniden eğitilmemiştir.
- Ağırlıklar MIT lisanslıdır (© 2022 OpenAI).
- Dışa aktarma betikleri sherpa-onnx'e aittir ve Apache-2.0 lisanslıdır.
- Ayrıntı `NOTICE` ve `LICENSE` dosyalarındadır.
