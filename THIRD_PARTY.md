# Components and source material

Instant Interview AI distributes the installed Windows libraries and model files in a portable directory. The packaging script copies the license and notice files supplied by installed Python distributions to `licenses/`. Model downloads can also be performed at installation time.

| Component | Upstream resource |
| --- | --- |
| Qt / PySide6 | [Qt for Python](https://doc.qt.io/qtforpython-6/) |
| Windows capture and loopback | [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) |
| Voice activity detection | [WebRTC VAD wheels](https://github.com/daanzu/py-webrtcvad-wheels) |
| Local speech recognition | [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [base weights](https://huggingface.co/Systran/faster-whisper-base), [small weights](https://huggingface.co/Systran/faster-whisper-small), [OpenAI Whisper](https://github.com/openai/whisper) |
| Multilingual embeddings | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), [Xenova ONNX conversion](https://huggingface.co/Xenova/multilingual-e5-small) |
| PDF extraction and OCR | [PyMuPDF](https://github.com/pymupdf/PyMuPDF), [Tesseract fast data](https://github.com/tesseract-ocr/tessdata_fast) |
| Optional NVIDIA runtime | [NVIDIA cuBLAS](https://developer.nvidia.com/cublas), vendor notices copied from the wheel |
| Synthetic test questions | [eSpeak NG](https://github.com/espeak-ng/espeak-ng), used by the benchmark fixture generator |
| Human speech tests | [Google FLEURS](https://huggingface.co/datasets/google/fleurs), Conneau et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected test recordings were converted to mono PCM WAV. Original recording IDs, language, split and references are in the benchmark manifests. |

The maritime glossary is application-authored study material. References supplied by users stay in their local library.

## OpenAI API references

Model identifiers, event shapes, input format and price tables were checked for the 28 November 2026 build. Model access depends on the API project. The connection test asks for each configured model individually.

- [Realtime transcription and client-side commits](https://developers.openai.com/api/docs/guides/realtime-transcription)
- [Streaming Responses events](https://developers.openai.com/api/docs/guides/streaming-responses)
- [GPT-Live-Transcribe](https://developers.openai.com/api/docs/models/gpt-live-transcribe) and [GPT-Transcribe](https://developers.openai.com/api/docs/models/gpt-transcribe)
- [GPT-5.6 Luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna), [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini) and [GPT-5.4](https://developers.openai.com/api/docs/models/gpt-5.4)
- [API pricing](https://developers.openai.com/api/docs/pricing) and [Fast mode / Priority](https://developers.openai.com/api/docs/guides/fast-mode)
