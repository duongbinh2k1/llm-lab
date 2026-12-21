"""Plan a small training pipeline, then show what a dependency cycle looks like."""

from scheduler import CycleError, Task, schedule, topological_order

pipeline = {
    "download": Task(30),
    "clean": Task(45, ("download",)),
    "train-tokenizer": Task(20, ("clean",)),
    "tokenize": Task(60, ("clean", "train-tokenizer")),
    "shard": Task(10, ("tokenize",)),
    "build-eval-set": Task(15, ("download",)),
    "pretrain": Task(600, ("shard",)),
    "eval": Task(25, ("pretrain", "build-eval-set")),
    "export": Task(5, ("pretrain",)),
    "report": Task(5, ("eval", "export")),
}

plan = schedule(pipeline)
print("order:", ", ".join(plan.order))
for name in plan.order:
    task = pipeline[name]
    print(f"  {name:<16} start {plan.start[name]:5.0f}  end {plan.start[name] + task.duration:5.0f}")
print(f"total time {plan.makespan:.0f} min; critical path: {' -> '.join(plan.critical_path)}")

try:
    topological_order({"pretrain": ["shard"], "shard": ["tokenize"], "tokenize": ["pretrain"], "report": ["pretrain"]})
except CycleError as error:
    print(error)
