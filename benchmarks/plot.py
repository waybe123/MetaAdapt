import json

import matplotlib.pyplot as plt

data = json.load(open("benchmarks/summary.json"))["rows"]
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
for k, v in data.items():
    shot, method = k.split("/")
    print(k, round(v["accuracy"], 3), round(v["macro_f1"], 3))
    if shot == "1":
        a.plot(
            [1, 5], [v["accuracy"], data["5/" + method]["accuracy"]], "o-", label=method
        )
    elif v["steps"]:
        b.plot(range(3), v["steps"], "o-", label=method)
for ax, x in [(a, "Support shots"), (b, "Inner updates (5-shot)")]:
    ax.legend(fontsize=8)
    ax.set_xlabel(x)
    ax.set_ylabel("Mean query accuracy")
fig.tight_layout()
fig.savefig("docs/adaptation.png")
