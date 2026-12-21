"""Count the writes a DynamicArray makes: per append, and when pushing and popping at a boundary."""

from buffer import Buffer
from dynarray import DynamicArray

for n in (1_000, 2_000, 4_000):
    array = DynamicArray()
    Buffer.writes = 0
    for i in range(n):
        array.append(i)
    print(f"{n:>5} appends: {Buffer.writes:>9} writes, {Buffer.writes / n:7.1f} per append, capacity {array.capacity}")

array = DynamicArray()
for i in range(1024):
    array.append(i)
Buffer.writes = 0
for _ in range(500):
    array.append(-1)
    array.pop()
print(f"1000 append/pop at size 1024: {Buffer.writes} writes, {Buffer.writes / 1000:.1f} per operation")
