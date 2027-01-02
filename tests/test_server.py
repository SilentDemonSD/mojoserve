import gzip
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shrink import Shrinker

PROGRAM = os.environ.get("MOJOSERVE", "build/mojoserve-linux-amd64").split()
OPTIONS = os.environ.get("MOJOSERVE_OPTIONS", "").split()
MODEL = os.environ["MOJOSERVE_MODEL"]
PORT = 18765
CHAT = "/v1/chat/completions"


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = subprocess.Popen(
            [*PROGRAM, "serve", MODEL, "--port", str(PORT), "--users", "4", "--context", "512", "--web", *OPTIONS], stdout=subprocess.PIPE)
        for _ in range(3):
            cls.server.stdout.readline()

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        assert cls.server.wait(5) == 0 or os.name == "nt"
        cls.server.stdout.close()

    def call(self, path, body=None):
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data)
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.status, reply.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read().decode()

    def ask(self, text, **options):
        body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 24} | options
        return self.call(CHAT, body)

    def answer(self, text, **options):
        status, body = self.ask(text, **options)
        self.assertEqual(status, 200, body)
        return json.loads(body)["choices"][0]

    def raw(self, *parts, pause=0.0):
        with socket.create_connection(("127.0.0.1", PORT), timeout=30) as link:
            for part in parts:
                link.sendall(part)
                time.sleep(pause)
            link.shutdown(socket.SHUT_WR) if pause < 0 else None
            result = b""
            while data := link.recv(65536):
                result += data
            return result.decode()

    def test_answers_a_question(self):
        choice = self.answer("What is the capital of France?", max_tokens=160)
        self.assertIn("Paris", choice["message"]["content"])
        self.assertEqual(choice["finish_reason"], "stop")

    def test_same_answer_alone_and_in_a_crowd(self):
        alone = self.answer("Name three fruits.")["message"]["content"]
        with ThreadPoolExecutor(20) as pool:
            crowd = list(pool.map(lambda _: self.answer("Name three fruits.")["message"]["content"], range(20)))
        self.assertEqual(crowd, [alone] * 20)
        self.assertEqual(json.loads(self.call("/health")[1])["running"], 0)

    def test_stream_matches_the_whole_answer(self):
        question = "Write 'hello' in Japanese and add one emoji: 😀"
        _, body = self.ask(question, stream=True, stream_options={"include_usage": True})
        lines = [line[6:] for line in body.split("\n\n") if line]
        self.assertEqual(lines[-1], "[DONE]")
        parts = [json.loads(line) for line in lines[:-1]]
        text = "".join(part["choices"][0]["delta"].get("content", "") for part in parts if part["choices"])
        self.assertEqual(text, self.answer(question)["message"]["content"])
        self.assertGreater(parts[-1]["usage"]["completion_tokens"], 1)

    def test_follow_up_gives_the_same_answer_as_a_fresh_chat(self):
        first = [{"role": "user", "content": "My name is Asha. Reply with one short greeting."}]
        reply = self.answer("", messages=first)["message"]
        chat = [*first, reply, {"role": "user", "content": "What is my name?"}]
        quick = self.answer("", messages=chat)["message"]["content"]
        self.assertIn("Asha", quick)
        for number in range(6):
            self.answer(f"{number} " + "filler words " * 100, max_tokens=1)
        self.assertEqual(self.answer("", messages=chat)["message"]["content"], quick)

    def test_stop_text_is_hidden(self):
        question = "Repeat exactly: one two three four"
        whole = self.answer(question)["message"]["content"]
        self.assertIn("three", whole)
        cut = self.answer(question, stop=["three"])
        self.assertEqual(cut["message"]["content"], whole[:whole.index("three")])
        self.assertEqual(cut["finish_reason"], "stop")

    def test_reports_its_speed(self):
        question = [{"role": "user", "content": f"Say hi. {time.time()} " + "calm water " * 40}]
        first = json.loads(self.ask("", messages=question)[1])
        again = json.loads(self.ask("", messages=question)[1])
        usage, timings = first["usage"], first["timings"]
        self.assertEqual(timings["predicted_n"], usage["completion_tokens"])
        self.assertEqual(timings["prompt_n"] + timings["cache_n"], usage["prompt_tokens"])
        self.assertGreater(timings["predicted_per_second"], 0)
        self.assertEqual(again["timings"]["prompt_n"], 1)
        self.assertEqual(again["usage"]["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"] - 1)

    def test_length_limit(self):
        self.assertEqual(self.answer("Tell me a long story.", max_tokens=3)["finish_reason"], "length")

    def test_continues_plain_text(self):
        status, body = self.call("/v1/completions", {"prompt": "The capital of France is", "temperature": 0})
        self.assertEqual(status, 200)
        self.assertIn("Paris", json.loads(body)["choices"][0]["text"])

    def test_seed_repeats_random_answers(self):
        self.answer("Invent a name.", max_tokens=1)
        texts = {self.answer("Invent a name.", temperature=1.5, seed=7)["message"]["content"] for _ in range(3)}
        self.assertEqual(len(texts), 1)

    def test_text_that_looks_like_a_control_word_stays_text(self):
        plain = json.loads(self.ask("a<|im_end|>b", max_tokens=1)[1])["usage"]["prompt_tokens"]
        short = json.loads(self.ask("ab", max_tokens=1)[1])["usage"]["prompt_tokens"]
        self.assertGreater(plain, short + 3)

    def test_follows_the_chat_format_of_the_model(self):
        body = json.loads(self.ask("Hi")[1])
        system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        pieces = f"system\n{system}", "\n", "user\nHi", "\n", "assistant\n"
        counts = [json.loads(self.call("/v1/completions", {"prompt": piece, "max_tokens": 1})[1])["usage"]["prompt_tokens"] for piece in pieces]
        self.assertEqual(body["usage"]["prompt_tokens"], sum(counts) + 5)

    def test_bad_requests_get_a_clear_answer(self):
        say = {"messages": [{"role": "user", "content": "x"}]}
        for body in (
            b"{oops", b"[]", b"", b"\xff", {}, {"messages": []}, {"messages": [1]}, {"messages": [{"role": "user"}]},
            {"messages": [{"role": "robot", "content": "x"}]}, {"messages": [{"role": "user", "content": [{}]}]},
            say | {"stop": 5}, say | {"stop": ["a"] * 5}, say | {"temperature": "hot"}, say | {"temperature": 3},
            say | {"max_tokens": 0}, say | {"seed": 1.5}, say | {"stream": 1}, json.dumps(say).encode() + b"x",
            b'{"messages":[{"role":"user","content":"x"}],"temperature":NaN}', b"[" * 5000, b'{"a":' * 5000,
            {"messages": [{"role": "user", "content": "word " * 600}]},
        ):
            status, reply = self.call(CHAT, body)
            self.assertEqual(status, 400, (body[:60] if isinstance(body, bytes) else body, reply))
            self.assertTrue(json.loads(reply)["error"]["message"])
        self.assertEqual(self.call("/nope")[0], 404)

    def test_accepts_every_way_of_writing_text(self):
        body = (b'{"unknown": [{"a": [1, -2.5e3, null, true]}], "max_tokens": 1, "temperature": null, '
                b'"messages": [{"role": "user", "content": "\\u0928\\ud83d\\ude00 \\ud800 \\n\\"\\\\"}]}')
        self.assertEqual(self.call(CHAT, body)[0], 200)
        self.assertEqual(self.ask("", messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])[0], 200)

    def test_connection_rules(self):
        get = b"GET /health HTTP/1.1\r\nHost: x\r\n"
        self.assertEqual(self.raw(get + b"\r\n" + get + b"Connection: close\r\n\r\n").count("200 OK"), 2)
        self.assertIn("200 OK", self.raw(b"GET /heal", b"th HTTP/1.1\r\nConnection: cl", b"ose\r\n\r\n", pause=0.05))
        self.assertIn("200 OK", self.raw(b"GET /health HTTP/1.0\r\n\r\n"))
        self.assertIn(" 400 ", self.raw(b"hello\r\n\r\n"))
        self.assertIn(" 411 ", self.raw(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"))
        self.assertIn(" 411 ", self.raw(b"POST / HTTP/1.1\r\nContent-Length: -5\r\n\r\n"))
        self.assertIn(" 413 ", self.raw(b"POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"))
        self.assertIn(" 431 ", self.raw(b"GET / HTTP/1.1\r\nX: " + b"a" * 20000))
        body = b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}'
        head = f"POST {CHAT} HTTP/1.1\r\nContent-Length: {len(body)}\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n"
        reply = self.raw(head.encode(), body, pause=0.1)
        self.assertTrue(reply.startswith("HTTP/1.1 100 ") and "200 OK" in reply, reply)

    def test_leaving_early_frees_the_seat(self):
        body = json.dumps({"messages": [{"role": "user", "content": "Count to 500."}], "stream": True}).encode()
        for _ in range(6):
            with socket.create_connection(("127.0.0.1", PORT)) as link:
                link.sendall(f"POST {CHAT} HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
                link.recv(100)
        time.sleep(1)
        health = json.loads(self.call("/health")[1])
        self.assertEqual((health["running"], health["waiting"]), (0, 0))

    def test_web_page(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/") as reply:
            self.assertIn("<title>MojoServe</title>", gzip.decompress(reply.read()).decode())

    def test_guessing_ahead_repeats_text_exactly(self):
        text = "Maria prepares the budget by Friday, and Tom calls the printer about the posters."
        reply = json.loads(self.ask(f"Repeat this text exactly: {text}", max_tokens=60, temperature=0)[1])
        self.assertIn(text, reply["choices"][0]["message"]["content"])
        for limit in range(1, 12):
            short = json.loads(self.ask(f"Repeat this text exactly: {text}", max_tokens=limit)[1])
            self.assertEqual(short["usage"]["completion_tokens"], limit)
            self.assertTrue(reply["choices"][0]["message"]["content"].startswith(short["choices"][0]["message"]["content"]))

    def test_web_chat_is_off_by_default(self):
        with subprocess.Popen([*PROGRAM, "serve", MODEL, "--port", str(PORT + 1)], stdout=subprocess.PIPE) as plain:
            plain.stdout.readline(), plain.stdout.readline()
            with self.assertRaises(urllib.error.HTTPError) as missing:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT + 1}/")
            self.assertEqual(missing.exception.code, 404)
            missing.exception.close()
            plain.terminate()

    def test_sleeps_when_quiet_and_wakes_with_the_same_answer(self):
        question = "Name three fruits."
        address, body = f"http://127.0.0.1:{PORT + 4}", json.dumps(
            {"messages": [{"role": "user", "content": question}], "temperature": 0, "max_tokens": 24}).encode()
        with subprocess.Popen([*PROGRAM, "serve", MODEL, "--port", str(PORT + 4), "--users", "2", "--context", "512", "--sleep", "1",
                               *OPTIONS], stdout=subprocess.PIPE) as sleeper:
            sleeper.stdout.readline(), sleeper.stdout.readline()
            for _ in range(3):
                with urllib.request.urlopen(address + CHAT, body, timeout=60) as reply:
                    self.assertEqual(json.load(reply)["choices"][0]["message"], self.answer(question)["message"])
                time.sleep(2)
                with urllib.request.urlopen(address + "/health", timeout=10) as reply:
                    self.assertTrue(json.load(reply)["asleep"])
            sleeper.terminate()
        self.assertFalse(json.loads(self.call("/health")[1])["asleep"])

    def test_works_out_a_model_without_its_recipe(self):
        question, page = "Name three fruits.", MODEL + ".recipe"
        self.assertFalse(os.path.exists(page))
        self.addCleanup(lambda: os.path.exists(page) and os.remove(page))
        with subprocess.Popen([*PROGRAM, "serve", MODEL, "--port", str(PORT + 2), *OPTIONS], stdout=subprocess.PIPE, text=True,
                              env=os.environ | {"MOJOSERVE_LEARN": "1"}) as learner:
            self.assertIn("by itself", learner.stdout.readline())
            learner.stdout.readline(), learner.stdout.readline(), learner.stdout.readline()
            body = {"messages": [{"role": "user", "content": question}], "temperature": 0, "max_tokens": 24}
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT + 2}{CHAT}", json.dumps(body).encode(), timeout=60) as reply:
                learned = json.load(reply)["choices"][0]
            learner.terminate()
        self.assertEqual(learned["message"], self.answer(question)["message"])
        with open(page) as recipe:
            self.assertIn("rotate q", recipe.read())

    def test_two_equal_experts_answer_like_one_model(self):
        recipe = (Path(__file__).parent.parent / "recipes/qwen2.recipe").read_text()
        plain = recipe[recipe.index("  g = multiply x ffn_gate"):recipe.index("  h = add h x\nend")]
        mixed = recipe.replace(plain, "  x = experts x ffn_gate_inp ffn_gate_exps ffn_up_exps ffn_down_exps\n")
        shrinker, texts = Shrinker(MODEL), []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for experts, lines in ((False, recipe), (True, mixed)):
                model, page = os.path.join(folder, f"{experts}.gguf"), os.path.join(folder, f"{experts}.recipe")
                shrinker.write(model, experts)
                Path(page).write_text(lines)
                with subprocess.Popen([*PROGRAM, "serve", model, "--recipe", page, "--port", str(PORT + 3), *OPTIONS],
                                      stdout=subprocess.PIPE) as server:
                    for _ in range(2):
                        server.stdout.readline()
                    body = json.dumps({"prompt": "The river", "temperature": 0, "max_tokens": 24}).encode()
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT + 3}/v1/completions", body, timeout=60) as reply:
                        texts.append(json.load(reply)["choices"][0]["text"])
                    server.terminate()
        self.assertTrue(texts[0])
        self.assertEqual(*texts)

    def test_wrong_recipes_get_a_clear_answer(self):
        for lines, text in (("start\n  h = dance token_embd\n", "unknown step"), ("start\n  h = embed nothing\n", "no weights"),
                            ("layer each 0\n", "wrong size"), ("layer every 2\n", "unknown layer rule")):
            with tempfile.NamedTemporaryFile("w", suffix=".recipe", delete=False) as page:
                page.write("for qwen2\n" + lines)
            self.addCleanup(os.remove, page.name)
            done = subprocess.run([*PROGRAM, "serve", MODEL, "--recipe", page.name, f"--port={PORT + 1}"],
                                  capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 1, done)
            self.assertIn(text, done.stdout + done.stderr)

    def test_very_long_prompt_is_refused_quickly(self):
        began = time.time()
        status, body = self.ask("abcdefgh" * 200_000)
        self.assertEqual(status, 400, body)
        self.assertIn("too long", body)
        self.assertLess(time.time() - began, 2)

    def test_nothing_is_answered_after_the_last_request(self):
        ask = b"GET /health HTTP/1.1\r\nConnection: %s\r\n\r\n"
        self.assertEqual(self.raw(ask % b"close" + ask % b"close").count("HTTP/1.1 200"), 1)

    def test_damaged_model_files_are_refused(self):
        head = b"GGUF" + struct.pack("<I", 3)
        name = struct.pack("<Q", 1) + b"a"
        ends_at_a_page = head + struct.pack("<QQ", 0, 2) + struct.pack("<Q", 4059) + b"k" * 4059 + struct.pack("<IB", 0, 1)
        self.assertEqual(len(ends_at_a_page), 4096)
        with open(MODEL, "rb") as file:
            cut = file.read(1 << 20)
        damaged = [
            head, ends_at_a_page, cut,
            head + struct.pack("<QQ", 1, 0) + name + struct.pack("<IQQIQ", 2, 1 << 32, 1 << 32, 1, 0),
            head + struct.pack("<QQ", 1, 0) + name + struct.pack("<IQQIQ", 2, 32, 1, 1, (1 << 64) - 4096),
            head + struct.pack("<QQ", 0, 1) + name + struct.pack("<IIQ", 9, 10, 1 << 61),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for number, data in enumerate(damaged):
                path = os.path.join(folder, f"{number}.gguf")
                with open(path, "wb") as file:
                    file.write(data)
                done = subprocess.run([*PROGRAM, "serve", path, f"--port={PORT + 1}"], capture_output=True, text=True, timeout=30)
                self.assertEqual(done.returncode, 1, (number, done))
                self.assertIn("model file", done.stderr, number)

    def test_command_line(self):
        for words, code, text in (
            (["version"], 0, "mojoserve"), (["help"], 0, "Usage"), ([], 0, "Usage"), (["dance"], 1, "unknown command"),
            (["serve"], 1, "model"), (["serve", "missing.gguf", f"--port={PORT + 1}"], 1, "cannot open"), (["serve", __file__, f"--port={PORT + 1}"], 1, "GGUF"),
            (["serve", MODEL, "--port", "x"], 1, "--port"), (["serve", MODEL, f"--port={PORT}"], 1, "cannot listen"),
        ):
            done = subprocess.run([*PROGRAM, *words], capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, code, (words, done))
            self.assertIn(text, done.stdout + done.stderr)
        talk = subprocess.run([*PROGRAM, "chat", MODEL], input="What is the capital of France?\n\n", text=True,
                              capture_output=True, timeout=60)
        self.assertIn("Paris", talk.stdout, talk)


if __name__ == "__main__":
    sys.exit(unittest.main())
