"""Edit distance on characters, an alignment you can read, and the word error rate of a speech recognizer."""

from edits import align, distance, wer

print("kitten -> sitting:", distance("kitten", "sitting"))
for op in align("kitten", "sitting"):
    print(f"  {op.kind:<5} {op.a or '-'} -> {op.b or '-'}")

reference = "the cat sat on the mat"
hypothesis = "the cat sat on a hat today"
print(f"WER {wer(reference, hypothesis):.1%}")
marks = {"equal": " ", "sub": "S", "del": "D", "ins": "I"}
for op in align(reference.split(), hypothesis.split()):
    print(f"  {marks[op.kind]} {op.a or '***':<5} {op.b or '***'}")
