import io
import json
import multiprocessing
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from inference.transformers import infer_hf_8gpu as hf


class InProcessWorker:
    exitcode = 0

    def __init__(self, *, target, args, daemon):
        self.target = target
        self.args = args

    def start(self):
        self.target(*self.args)

    def join(self):
        pass


class TestHFGPUMerge(unittest.TestCase):
    def run_cli(self, source, output, *gpu_args):
        # Run real shard I/O without spawning CUDA processes or loading a model.
        deps = {
            "torch": SimpleNamespace(set_grad_enabled=lambda _: None),
            "PIL": SimpleNamespace(Image=None),
            "tqdm": SimpleNamespace(tqdm=lambda rows, **_: rows),
        }
        argv = [
            "infer_hf_8gpu.py",
            "--input",
            str(source),
            "--output",
            str(output),
            "--merge",
            *gpu_args,
        ]
        log = io.StringIO()
        with (
            patch.dict(sys.modules, deps),
            patch.dict(os.environ),
            patch.object(sys, "argv", argv),
            patch.object(
                multiprocessing,
                "get_context",
                return_value=SimpleNamespace(Process=InProcessWorker),
            ),
            patch.object(
                hf,
                "load_model_and_processor",
                return_value=(None, SimpleNamespace(tokenizer=None)),
            ),
            redirect_stdout(log),
        ):
            hf.main()
        return log.getvalue()

    def test_merge_uses_requested_gpu_order_and_ignores_stale_shards(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.jsonl"
            output = Path(directory) / "hf"
            source.write_text(
                '{"id":1}\n{"id":2}\n{"id":3}\n{"id":4}\n', encoding="utf-8"
            )
            Path(f"{output}_1.jsonl").write_text('{"id":99}\n', encoding="utf-8")
            Path(f"{output}_8.jsonl").write_text(
                '{"id":1,"hf_answer":"resumed"}\n', encoding="utf-8"
            )

            log = self.run_cli(source, output, "--gpu-ids", "7,3")

            merged = Path(f"{output}.merged.jsonl").read_text(encoding="utf-8")
            rows = [json.loads(line) for line in merged.splitlines()]
            self.assertEqual([row["id"] for row in rows], [1, 2, 3, 4])
            self.assertEqual(rows[0]["hf_answer"], "resumed")
            for prefix in ("[info] output:", "[done] outputs:"):
                line = next(
                    line for line in log.splitlines() if line.startswith(prefix)
                )
                self.assertEqual(
                    line.removeprefix(prefix).strip(),
                    f"{output}_8.jsonl, {output}_4.jsonl",
                )

    def test_merge_with_default_contiguous_gpus(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.jsonl"
            output = Path(directory) / "hf"
            source.write_text(
                "".join(json.dumps({"id": i}) + "\n" for i in range(8)),
                encoding="utf-8",
            )

            self.run_cli(source, output)

            merged = Path(f"{output}.merged.jsonl").read_text(encoding="utf-8")
            self.assertEqual(
                [json.loads(line)["id"] for line in merged.splitlines()], list(range(8))
            )
