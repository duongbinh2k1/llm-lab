"""Chat requests that share a system prompt: how much of each prompt is already cached, and what eviction keeps."""

import random

from radix import RadixCache

rng = random.Random(0)
system_prompt = list(range(1000, 1400))  # 400 tokens shared by every request
cache = RadixCache()
hit = total = 0
conversations: list[list[int]] = []
for turn in range(60):
    if conversations and rng.random() < 0.6:
        history = rng.choice(conversations)  # a follow-up: the whole earlier conversation is the new prefix
    else:
        history = system_prompt + [rng.randrange(50_000) for _ in range(30)]
        conversations.append(history)
    prompt = history + [rng.randrange(50_000) for _ in range(20)]
    hit += cache.insert(prompt)
    total += len(prompt)
    history[:] = prompt
print(f"prompt tokens {total}, served from cache {hit} ({hit / total:.0%})")
print(f"cache holds {cache.total_tokens} tokens in {cache.node_count()} nodes")
freed = cache.evict(cache.total_tokens // 2)
print(
    f"evicted {freed} tokens; {cache.total_tokens} left; system prompt still cached: "
    f"{cache.match(system_prompt) == len(system_prompt)}"
)
