"""Optional regeneration from the frozen Gemma 4 checkpoint. CPU only.
The included trace avoids downloading attention and tokenizer data for routine runs.
"""

import os

os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.request import urlopen
import numpy as np
from tokenizers import Tokenizer
from source import CACHE, D, LAYER, ROOT, URL, get, metadata


def small_file(name):
    path = CACHE / name
    if not path.exists():
        with urlopen(URL + name, timeout=60) as response:
            value = response.read(40_000_000)
        json.loads(value)
        path.write_bytes(value)
    return path


def sentences():
    # Entirely fictional Russian intake and administrative snippets, two orderings.
    items = [
        "Вчера во время прогулки в гору возникло неприятное ощущение в груди, после остановки оно прошло.",
        "При записи на консультацию попросили принести предыдущие заключения и список вопросов для специалиста.",
        "В карте отмечено только время первого обращения. Продолжительность одного эпизода ещё предстоит уточнить.",
        "В регистратуре попросили уточнить, удобнее ли попасть на приём до обеда или во второй половине дня.",
        "При заполнении анкеты я выбрала ответ о длительности по ошибке и хочу его исправить перед отправкой.",
        "Отметьте, какие сведения пациент уже сообщил своими словами и какие вопросы стоит оставить открытыми.",
        "Предыдущую выписку оставили дома, поэтому дату исследования в анкете решили пока не указывать.",
        "Составьте перечень уже заполненных разделов документа и пометьте строки, в которых отсутствует ответ.",
    ]
    tail = " Сохраните исходные формулировки и отметьте только явно указанные сведения. Пропущенные значения оставьте пустыми."
    prefix = "Разберите короткую запись перед консультацией. Верните только те сведения, которые явно присутствуют в тексте. "
    return [s + tail for s in items] + [prefix + s + tail for s in items]


def get_vectors(ids, offset, header, read=get):
    info = header["model.language_model.embed_tokens.weight"]
    assert info["dtype"] == "BF16" and info["shape"] == [262144, D]
    base = offset + info["data_offsets"][0]
    # Coalesce nearby rows to avoid one request per token.
    spans = []
    for i in sorted(set(ids.ravel().tolist())):
        if not spans or i - spans[-1][-1] > 24:
            spans.append([i])
        else:
            spans[-1].append(i)

    def rows(span):
        raw = read(base + span[0] * 2 * D, (span[-1] - span[0] + 1) * 2 * D)
        matrix = np.frombuffer(raw, dtype="<u2").reshape(-1, D)
        return {i: matrix[i - span[0]] for i in span}

    vectors = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for part in pool.map(rows, spans):
            vectors.update(part)
    return np.stack([vectors[i] for i in ids.ravel()]).reshape(*ids.shape, D)


def tokenize(cfg, tokenizer_path):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # Causal forward of the first 32 positions only.
    ids = np.array(
        [
            [cfg["bos_token_id"]]
            + tokenizer.encode(s, add_special_tokens=False).ids[:31]
            for s in sentences()
        ],
        dtype=np.int32,
    )
    assert ids.shape == (16, 32)
    return ids


def run():
    offset, header = metadata()
    cfg = json.loads(small_file("config.json").read_text())["text_config"]
    ids = tokenize(cfg, small_file("tokenizer.json"))
    embeddings = get_vectors(ids, offset, header)
    print("loaded token rows", len(np.unique(ids)), flush=True)
    lo = header[LAYER + "input_layernorm.weight"]["data_offsets"][0]
    hi = header[LAYER + "self_attn.v_proj.weight"]["data_offsets"][1]
    raw = get(offset + lo, hi - lo)

    def read_tensor(key):
        info = header[key]
        start, end = info["data_offsets"]
        if info["dtype"] != "BF16":
            raise ValueError("expected BF16")
        return np.frombuffer(raw[start - lo : end - lo], dtype="<u2").reshape(
            info["shape"]
        )

    forward(cfg, ids, embeddings, read_tensor, ROOT / "trace.npz")


def forward(cfg, ids, embeddings, read_tensor, file):
    import torch

    torch.set_num_threads(2)
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4RMSNorm,
        Gemma4TextAttention,
        Gemma4TextRouter,
        Gemma4TextRotaryEmbedding,
    )

    config = Gemma4TextConfig(**cfg)
    config._attn_implementation = "eager"

    def module(obj, name):
        prefix = LAYER + name + "."
        state = {}
        for key in obj.state_dict():
            arr = read_tensor(prefix + key)
            state[key] = torch.from_numpy(arr.copy()).view(torch.bfloat16).float()
        obj.load_state_dict(state, strict=True)
        return obj.eval()

    with torch.inference_mode():
        x = torch.from_numpy(embeddings).view(torch.bfloat16).float() * D**0.5
        norm = lambda name: module(Gemma4RMSNorm(D, eps=config.rms_norm_eps), name)
        layer = module(Gemma4TextAttention(config, layer_idx=0), "self_attn")
        rope = Gemma4TextRotaryEmbedding(config)
        pos = torch.arange(ids.shape[1]).unsqueeze(0)
        rotary = rope(x, pos, layer_type=config.layer_types[0])
        mask = torch.full((1, 1, ids.shape[1], ids.shape[1]), -torch.inf).triu(
            diagonal=1
        )
        att, _ = layer(
            norm("input_layernorm")(x),
            position_embeddings=rotary,
            attention_mask=mask,
            shared_kv_states={},
        )
        residual = x + norm("post_attention_layernorm")(att)
        hidden = residual.reshape(-1, D)
        router = module(Gemma4TextRouter(config), "router")
        _, gates, expert = router(hidden)
        inputs = norm("pre_feedforward_layernorm_2")(hidden)
        assert torch.isfinite(inputs).all() and torch.isfinite(gates).all()
        np.savez_compressed(
            file,
            tokens=ids,
            inputs=inputs.reshape(*ids.shape, D).numpy(),
            ids=expert.reshape(*ids.shape, 8).numpy().astype("uint8"),
            gates=gates.reshape(*ids.shape, 8).numpy(),
        )
        print(file.name, inputs.shape, "experts observed", expert.unique().numel())


if __name__ == "__main__":
    run()
