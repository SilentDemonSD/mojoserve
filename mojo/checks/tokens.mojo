from std.sys import argv

from core.gguf import ModelFile
from core.text import Codec
from core.tokenizer import Tokenizer


def main() raises:
    var file = ModelFile(String(argv()[1]))
    var tokenizer = Tokenizer(file)
    var codec = Codec(
        tokenizer,
        file.texts["tokenizer.chat_template"],
        file.texts.get("tokenizer.ggml.pre", ""),
    )
    for text in open(String(argv()[2]), "r").read().split("\0"):
        var tokens = List[Int]()
        codec.splitter.encode(tokenizer, String(text), tokens)
        for token in tokens:
            print(token, end=" ")
        print()
