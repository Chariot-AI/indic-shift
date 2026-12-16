# Optional native backend

From the repository root, install both packages with a C++17 compiler and Python headers:

```sh
python -m pip install . ./native
python -c "import indic_shift; t = indic_shift.load('262k'); print(t.backend, t.bpe_backend)"
```

Expected: `native tiktoken`. The default installation remains pure Python with HF BPE.
The extension compiles transform, inverse-transform, byte lookup and streaming loops;
tiktoken 0.14.0 executes the original checksum-verified BPE vocabulary and regex.
Vocabulary, token IDs and frozen Unicode tables are unchanged.

Set `INDIC_SHIFT_DISABLE_NATIVE=1` to retain the Python backend, or
`INDIC_SHIFT_BPE_BACKEND=tokenizers` to keep native transforms with HF BPE.
Choose these before the first load in a fresh process. Unknown tokenizer hashes or
untested tiktoken versions retain HF BPE. Exceptional inputs use reference decoding.

`TOKENIZERS_PARALLELISM` and `RAYON_NUM_THREADS` control large-batch workers.
Dense tables and retaining both BPE engines increase memory and loading time.
Streaming still requires `StreamDecoder` and `flush()` at text-run boundaries.
