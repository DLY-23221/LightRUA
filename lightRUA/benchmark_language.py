"""Read-only Qwen3 CPU evaluation; never imports a robot adapter or sends text."""

import json, time, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / ".runtime/research/v3"
TESTS = [
    (
        "去绿植，再去白色大门旁边的灭火器，然后回来，再去一次灭火器，再回来并恢复初始朝向。",
        "go go return revisit return face",
    ),
    ("寻找一间会议室，找到后返回起点，再去一次刚才找到的会议室。", "go return revisit"),
    ("右转90度，然后去椅子附近，再返回起点。", "turn go return"),
    ("持续跟随穿灰色衣服的人。", "follow"),
    ("不用去门口，留在原地。", "help"),
]


def run():
    sys.path.append(str(ROOT / "eval"))
    from llama_cpp import Llama, LlamaGrammar

    model = Llama(
        model_path=str(ROOT / "qwen.gguf"),
        n_ctx=1024,
        n_threads=4,
        n_gpu_layers=0,
        verbose=False,
        seed=0,
    )
    rules = "把导航指令按顺序转换为技能数组。go 去目标，return 返回起点，revisit 重访，turn 独立转向，face 恢复朝向，follow 跟随，help 不执行或无法理解。不追加额外动作。"
    schema = {
        "type": "array",
        "items": {
            "type": "string",
            "enum": ["go", "return", "revisit", "turn", "face", "follow", "help"],
        },
        "minItems": 1,
        "maxItems": 12,
    }
    for i, (request, expected) in enumerate(TESTS):
        prompt = f"<|im_start|>system\n{rules}<|im_end|>\n<|im_start|>user\n{request} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        start = time.monotonic()
        reply = model(
            prompt,
            temperature=0,
            max_tokens=96,
            grammar=LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False),
        )
        raw = reply["choices"][0]["text"]
        try:
            actual = json.loads(raw)
        except ValueError:
            actual = []
        print(
            json.dumps(
                dict(
                    case=i,
                    ok=actual == expected.split(),
                    sequence=actual,
                    ms=round(1000 * (time.monotonic() - start)),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    run()
