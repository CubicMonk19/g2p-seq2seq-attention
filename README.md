# g2p-seq2seq-attention

**Grapheme-to-phoneme conversion with a from-scratch LSTM encoder-decoder in PyTorch — a controlled study of the encoder bottleneck and how attention fixes it.**

Given a written word (`behaviorists`), the model predicts its pronunciation as a phoneme sequence (`B IH0 HH EY1 V Y ER0 IH0 S T S`). G2P is a core component of text-to-speech systems and a classic sequence-to-sequence problem. This project trains the same encoder-decoder under three decoder context strategies and isolates exactly where and why attention helps:

- **`none`** — the decoder sees only the encoder's final hidden state (the classic bottleneck baseline)
- **`fixed`** — the final encoder state is re-fed as a static context vector at every decoder step
- **`attn`** — dot-product attention computes a fresh context over all encoder outputs at every step

The LSTM cell itself (all gates, no `nn.LSTM`) is implemented from scratch, as are the attention mechanism, training loop with early stopping, and evaluation metrics.

## Headline results

Test-set performance on CMUdict with greedy decoding (PER = mean edit distance / reference length; word accuracy = exact-match rate over 11,554 test words):

| Decoder context | Test PER ↓ | Word accuracy ↑ |
|---|---|---|
| `none` (bottleneck) | 0.1287 | 56.5% |
| `fixed` | 0.1302 | 56.4% |
| `attn` | **0.1194** | **58.1%** |

Attention cuts test PER by **7.2% relative** and lifts word accuracy by **1.6 points** (~185 more words exactly correct). The fixed-context variant is statistically a tie with the bottleneck — re-feeding the *same* static vector at every step adds no information, which is precisely the point.

**The bottleneck bites hardest on long words.** Grouping test words by length shows attention's advantage growing with sequence length:

| Word length | n | `none` | `attn` | gain |
|---|---|---|---|---|
| 1–4 chars | 809 | 75.8% | 76.6% | +0.9 pt |
| 5–7 chars | 5,796 | 63.5% | 64.3% | +0.8 pt |
| 8–10 chars | 3,921 | 48.4% | 50.6% | +2.2 pt |
| 11+ chars | 1,028 | 32.8% | 37.3% | **+4.5 pt** |

A fixed-size vector summarises short words adequately; on longer words the bottleneck drops or corrupts phonemes toward the end, while attention can re-read the relevant characters at each step. Error analysis backs this up: 1,210 test words are wrong under the bottleneck but correct under attention, concentrated in longer words and proper names (`behaviorists`, `dworkin`, `sgambati`).

## How it works

Single-layer from-scratch LSTM encoder reads the character sequence; an autoregressive LSTM decoder emits phonemes until `<EOS>`. The decoder is one class with three switchable context modes — context enters every gate through a bias-free linear map, so the three setups differ *only* in where the context vector comes from. Attention scores are dot products between the decoder hidden state and all encoder outputs, softmaxed into a weighted sum.

Training: Adam, batch size 64, gradient clipping, early stopping (patience 5) on validation loss, all seeds fixed to 42. Hyperparameters were tuned by coordinate search on the baseline (`lr=1e-3`, `embed_dim=64`, `hidden_size=256`) and then held fixed across all three setups so the comparison is fair.

## Quick start

```bash
pip install torch numpy pandas matplotlib editdistance
jupyter notebook g2p.ipynb   # run all cells top-to-bottom
```

On a Colab T4 GPU the full notebook (all three training runs) takes ~30–60 minutes; on CPU expect 2–4 hours. The from-scratch LSTM uses a Python time-step loop, so GPUs help most via larger batches.

### Data

The notebook expects three CSVs in `data/`, each with columns `word,phonemes` (phonemes space-separated, ARPAbet):

```
data/g2p_train.csv
data/g2p_val.csv
data/g2p_test.csv
```

These are derived from [CMUdict](https://github.com/cmusphinx/cmudict), which is freely available — any train/val/test split in this format will work.

## Project structure

```
g2p.ipynb     # full pipeline: data → vocab → model → training → tuning → evaluation → analysis
README.md
data/         # CMUdict-derived CSV splits (not committed)
```

## What I learned / future work

- A fixed context vector re-fed at every step is *not* a cheap substitute for attention — it carries no new information and the results show it (within 0.5 pt of the baseline at every word length).
- Implementing the LSTM gates by hand makes the bottleneck tangible: everything the decoder knows about the input must squeeze through one `hidden_size` vector.
- Natural extensions: learned (additive/scaled) attention scores, a bidirectional or deeper encoder, and beam-search decoding.

## Acknowledgements

AI tools (ChatGPT) were used to help scaffold the notebook and assist with drafting and debugging. All design decisions, the from-scratch equation implementations, the experiments, and the analysis are my own.
