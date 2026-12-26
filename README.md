# 🌊 transformer-alternatives

![Families](https://img.shields.io/badge/families-4-06B6D4.svg)
![Type](https://img.shields.io/badge/type-learning%20notes-8B5CF6.svg)

![License](https://img.shields.io/badge/license-MIT-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange.svg)

<p align="center">
  <img src="assets/banner.svg" alt="transformer-alternatives, what takes over part of the attention when the KV cache gets too big" width="860">
</p>

---

## 📝 Project Description

Attention works very well, but it keeps every past token in a **KV cache**, so long contexts get slow and heavy. Several families of models try to do the same job with a small memory that never grows. So far they have only taken over **part of the work**, and most recent models still keep a few attention layers.

These notes come after [Original LLM](https://github.com/Thibault-GAREL/Language_Models) (the 2017 Transformer) and [Modern LLM](https://github.com/Thibault-GAREL/LLMs_modern_from_scratch) (what changed inside it since).

---

## 📊 The bill and the price

**The bill**, to read `n` tokens:

- **Full attention**: `O(n²)` time, `O(n)` memory
- **Sparse attention** (NSA): still `O(n²)` time but about 16 times fewer tokens read, `O(n)` memory
- **State space models** (Mamba): `O(n)` time, `O(1)` memory
- **Linear attention** (RetNet, DeltaNet, RWKV): `O(n)` time, `O(1)` memory
- **Hybrids**: the cost of full attention, but on 1 layer in 4

**The price** is recall. A memory of fixed size ends up full, and the model then forgets details that attention would have found.

---

## 🗺️ How it works

![Architecture Diagram](assets/architecture.svg)

Only the layer that mixes the tokens changes. The Transformer keeps every token, the recurrent block keeps one fixed state, and the hybrid uses both.

---

## 1️⃣ State space models

**The model reads one token at a time and updates a small memory.**

![State space models, what each variable means, the recurrence over four tokens, the step size drawn as an open or closed valve, and the parallel scan used for training](assets/ssm.svg)

> **Mamba's idea is to choose what to remember.** S4 treated every token the same way, Mamba looks at the token first.

<details>
<summary>📄 <b>Code · the recurrence and the parallel scan</b></summary>

```python
# Inference, one token at a time. h is the whole memory.
for t in range(seq_len):
    h = A[t] * h + B[t] * x[t]
    y[t] = C[t] @ h

# Training, same result but computed in parallel.
y = associative_scan(A, B, C, x)   # O(n) work, O(log n) depth
```

</details>

---

## 2️⃣ Linear attention and modern RNNs

**Remove the softmax, and the whole KV cache fits in one matrix.**

![Linear attention, what each variable means, how moving the brackets removes the cache, how the matrix S is written and read, and how each model forgets](assets/linear-attention.svg)

> **Without the softmax, attention becomes an RNN.** RWKV and xLSTM started from RNNs and ended up in almost the same place.

<details>
<summary>📄 <b>The bracket move, in two lines</b></summary>

```
attention          softmax(q · Kᵀ) · V      the softmax forces this order, O(n²)

linear attention   φ(q) · (φ(K)ᵀ · V)       the right part is a d × d matrix, updated at each token
```

</details>

---

## 3️⃣ The hybrids

**Keep a few attention layers, and make the others cheap.**

![The hybrids, one attention layer for three linear ones across 48 layers, two ways to mix them, and the effect on recall and memory](assets/hybrids.svg)

> **This is what recent models use.** Qwen3-Next has 36 linear layers and 12 attention layers, and those 12 are enough to find an exact detail again.

---

## 4️⃣ The outsiders

**These three ideas change something other than the mixing layer.**

![The outsiders, diffusion against autoregressive decoding, block sparse attention, and the memory of Titans that learns while it reads](assets/outsiders.svg)

- **Diffusion** writes a whole passage at once, then refines it in a few rounds.
- **Sparse attention** is still attention, it just reads fewer tokens. I wrote [separate notes on Native Sparse Attention](https://github.com/Thibault-GAREL/Native_Sparse_Attention).
- **Titans** has a small memory that keeps learning while the model reads, mostly from what surprises it.

---

## 🧠 What I keep in mind

1. The problem is the cache, not the attention itself.
2. A memory that never grows has to forget something.
3. These models only became useful once they could be trained in parallel.
4. For now the best answer is a mix, with about one attention layer in four.

---

<details>
<summary>📚 <b>My other learning notes</b></summary>

- [llm-harness](https://github.com/Thibault-GAREL/LLM_harness) (the agent loop that runs a trained model)
- [native-sparse-attention](https://github.com/Thibault-GAREL/Native_Sparse_Attention) (how DeepSeek makes attention read fewer tokens without losing quality)
- [types-of-generative-models](https://github.com/Thibault-GAREL/Type_of_Generative_models) (how the six families of generative models learn to create new data)
- [discrete-diffusion-error-correction](https://github.com/Thibault-GAREL/On_the-Error-Correcting_Effects_of_Stochasticity_in_Discrete_Diffusion_project) (why random back and forth moves repair the errors of discrete diffusion)

</details>

---

## 📖 Inspiration / Sources

The papers and projects behind these notes:

- [Mamba, Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (Gu and Dao, 2023)
- [Transformers are SSMs, state space duality](https://arxiv.org/abs/2405.21060) (Dao and Gu, 2024), which shows both families are closely related
- [Mamba-3, Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569) (ICLR 2026)
- [Simple linear attention language models balance the recall-throughput tradeoff](https://arxiv.org/abs/2402.18668) (Arora et al., 2024)
- [xLSTM, Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517) (Beck et al., 2024)
- [RWKV, Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048) (Peng et al., 2023)
- [Zoology, Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) (Arora et al., 2023), on why recall is the weak point, and where the MQAR test comes from
- [Original LLM](https://github.com/Thibault-GAREL/Language_Models) (where the series starts, a bigram model and a 2017 Transformer)
- [Modern LLM](https://github.com/Thibault-GAREL/LLMs_modern_from_scratch) (my own model, with everything that changed inside the block)

Notes written by me 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
