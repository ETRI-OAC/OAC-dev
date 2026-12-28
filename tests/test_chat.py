import importlib.util
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
    "requires EXAONE dependencies",
)
class ChatTests(unittest.TestCase):
    def test_token_timing_excludes_prompt_from_decode(self):
        from oac.exaone4.chat import TokenTimer

        timer = TokenTimer()
        with patch("oac.exaone4.chat.perf_counter", side_effect=[11, 11.25, 11.5]):
            timer.put("prompt")
            timer.put("first")
            self.assertIsNone(timer.metrics(1, 10, 11)["decode_tps"])
            timer.put("second")
            timer.put("third")
        stats = timer.metrics(3, 10, 12)
        self.assertEqual(stats["ttft_ms"], 1000)
        self.assertEqual(stats["tps"], 1.5)
        self.assertEqual(stats["decode_tps"], 4)

    def test_history_reset_and_exit(self):
        from oac.exaone4.chat import chat

        turns = []

        def reply(messages):
            turns.append([m["content"] for m in messages])
            return "서울"

        with (
            patch(
                "builtins.input",
                side_effect=["", "수도", "어느 나라?", "/reset", "다시", "/exit"],
            ),
            redirect_stdout(StringIO()),
        ):
            chat(reply)
        self.assertEqual(turns, [["수도"], ["수도", "서울", "어느 나라?"], ["다시"]])

    def test_verbose_only_writes_metrics_to_stderr(self):
        import torch

        from oac.exaone4.chat import Session

        args = SimpleNamespace(
            backend="torch",
            model="unused",
            max_new_tokens=8,
            prompt="질문",
            verify_npu=False,
            compare=False,
            verbose=False,
        )

        def generate(tokens, streamer, **kwargs):
            streamer.put(tokens)
            streamer.put(torch.tensor([30]))
            streamer.end()
            return SimpleNamespace(sequences=torch.tensor([[10, 20, 30]]))

        with (
            patch("oac.exaone4.chat.AutoTokenizer.from_pretrained") as load_tokenizer,
            patch(
                "oac.exaone4.chat.AutoModelForCausalLM.from_pretrained"
            ) as load_model,
        ):
            tokenizer = load_tokenizer.return_value
            tokenizer.apply_chat_template.return_value = torch.tensor([[10, 20]])
            tokenizer.decode.return_value = "답변"
            load_model.return_value.eval.return_value.generate = generate
            session = Session(args)

        for verbose in (False, True):
            args.verbose = verbose
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                session.reply([{"role": "user", "content": args.prompt}])
            self.assertEqual(out.getvalue(), "답변\n")
            if verbose:
                stats = json.loads(err.getvalue())
                self.assertEqual(stats["generated_tokens"], 1)
                self.assertEqual(stats["prompt_tokens"], 2)
                self.assertIsNone(stats["decode_tps"])
            else:
                self.assertEqual(err.getvalue(), "")
