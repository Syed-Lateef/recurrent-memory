# Recurrent Network · Remembering the First Word

## Can a network remember the subject after five distracting words?

A sentence starts with cat or dog. Five adverbs and the same final verb intervene before the model must recall the first noun.

“Cat quietly often sometimes quickly often chases …” ends just before the answer could be inferred from the object.

## What data is available?

480 constructed training sequences in balanced pairs. The test uses 120 examples whose full sequences are absent from training. The four possible adverbs and both nouns appear during training.

[Source or background reading — Recurrent language models](https://www.fit.vut.cz/research/publication/9362/)

## How the experiment works

1. Read one token at a time. Add its learned vector to a transformed copy of the previous twelve memory values.
2. Use the final memory to predict which noun started the sequence.
3. Walk back through the seven steps to update the same shared weights. Clip large gradient norms.

The recurrence is h(t) = tanh(embedding + h(t−1) W). The network starts from zero. Each state must carry forward useful information while incorporating a new token.

At the last step the class error enters the memory. The backward pass multiplies by 1 − h² and W transposed, accumulating gradients at every step. Repeated multiplication explains why early words can be hard to retain.

## Run the code

Start with [analyse.py](analyse.py). The entry point builds the experiment, scores each setting and sends the measurements to [report.py](report.py). [Tests](test_analysis.py) check the method and the saved evidence offline.

The experiment runs offline after dependency installation. The recorded run used Python 3.14. Hardware and numerical libraries can change training results slightly.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python -m unittest -v
```

## How to read the results

- **Correct** — Correct subjects among 120 sequences.
- **Accuracy (%)** — Correct count divided by 120, as a percentage.
- **Test loss** — Mean negative log probability of the actual subject.

| Updates | Correct | Accuracy (%) | Test loss |
| --- | --- | --- | --- |
| 1 | 60 | 50.0 | 0.7144 |
| 20 | 120 | 100.0 | 0.0254 |
| 100 | 120 | 100.0 | 0.0016 |

**The network recalled all 120 subjects after 20 updates.** At the first update it got 60 right. The hidden-state image shows how one sequence changes the twelve memory values.

![Memory after each word](results/view-2.png)

Rows show the first example in reading order. The twelve hidden values update after each word. The missing final noun is never shown.

Compare figures — [1](results/view-0.png) · [20](results/view-1.png) · [100](results/view-2.png)

### Two examples at updates 100

**Example 1**  
cat quickly quickly quickly quietly sometimes chases …  
First word · cat · P(cat) 99.86%

**Example 2**  
dog quickly quickly quickly quietly sometimes chases …  
First word · dog · P(cat) 0.17%

[Full measurements](results/comparison.csv) · [Summary](results/summary.json) · [Examples, chart data and available training traces](results/evidence.json)

## Limits

The sequence length and grammar are fixed. A perfect score here says little about long documents or changing syntax.
