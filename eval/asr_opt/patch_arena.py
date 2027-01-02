from pathlib import Path
p = Path("src/telugu_speech/asr/indicconformer_onnx.py")
s = p.read_text()
old = """            opts.intra_op_num_threads = self.cpu_threads
            opts.inter_op_num_threads = 1
"""
new = """            opts.intra_op_num_threads = self.cpu_threads
            opts.inter_op_num_threads = 1
            # The CPU memory arena keeps the largest activation buffers of
            # recent runs allocated. Disabling it returns them to the OS after
            # each run: same transcripts, lower peak and much lower idle memory
            # (measured on the 120-clip held-out set; see docs/BENCHMARK.md).
            opts.enable_cpu_mem_arena = _cpu_mem_arena_enabled()
"""
assert old in s
s = s.replace(old, new)
helper = '''
def _cpu_mem_arena_enabled() -> bool:
    """onnxruntime CPU arena is off unless VAANI_ASR_ACCURATE_MEM_ARENA=1."""
    return os.environ.get("VAANI_ASR_ACCURATE_MEM_ARENA", "").strip().lower() in {"1", "true", "yes"}


'''
anchor = "class IndicConformerOnnxBackend:"
s = s.replace(anchor, helper.lstrip("\n") + anchor, 1)
p.write_text(s)
print("patched")
