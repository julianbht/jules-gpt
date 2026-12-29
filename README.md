# Jules Gpt

Programming a generative pretrained transformer (GPT) from scratch, by hand, without AI. 

Inspired by Andrej Karpathy's [building from scratch series](https://www.youtube.com/watch?v=kCc8FmEb1nY).

## Repository Layout

- input.txt: all works of shakespeare concatenated into one text file
- tokenizer.py: character based encoding
- gpt.py: the transformer
- bigram.py: a bigram model that was altered step by step to become a transformer
- playground.py: for trying out stuff

## Illustrations

Here I put a couple of illustrations of important concepts that are relevant to the transformer architecture.

### Bigram Model Training Loop

![Illustration of the training loop of the bigram model](./assets/bigram-training-loop.svg)

1) the input is encoded with the tokenizer
2) get a (B,T) batch of the encoded text; an xb batch that we predict on and a yb batch with the correct results (shifted right by one)
3) for each (B,T) value the embedding is looked up
4) the result is a (B,T,C) tensor
5) reshape to (B*T,C) tensor (for the next step)
6) compute the negative log likelihood (cross entropy) with our predictions (logits) against the yb batch
7) backpropagation which updates the embeddings

### Single Head of Masked Self Attention

![Illustration of a single head of masked self attention](./assets/single-head-of-masked-self-attention.svg)

- Step 0) Different way to look at a 3D tensor in 2D. The first version illustrates the 3D tensor as a BxT table where each entry is a vector of size C. The later version illustrates the 3D tensor as a TxC table of which there are B. Both are equivalent. I find the first more intuitive, which is why the illustration starts here.
- Step 1+2) Take the embeddings and linearly transform them into the attention head space through a linear layer. Do it 3 times (with 3 separately learned layers) to produce the querie, key and value batches.
- Step 3) Transpose the Key batch so that it can be matrix multiplied with the query vectors.
- Step 4) Dot product of all queries and all keys (within a row of a batch) to produce a matrix of attention scores. The first entry in the first row of one batch represents the affinity of $\vec{q}_1$ to $\vec{k}_1$. Each row represents the affinity of one query to all keys within the sequence. (roughly, one row in the TxT is for one "token" the affinities to the other tokens in the sequence.)
- Step 5) The scores include keys ahead in the sequence (= the future). For each row, mask out the ones that are ahead in the sequence. Upper triangular masking.
- Step 6) Turn the affinities into usable attention weights through [softmax](../../../ML/DL/Softmax.md).
- Step 7) Finally use the attention weights we worked hard to acquire. For each token, take its row of attention weights and use them to mix the value vectors of the sequence. Each value vector gets weighted by how much the token attends to it. Then they get summed up. So, each output row is a weighted average of value vectors.
- Step 8) For each sequence, the result holds one new vector per token (in attention head space). It represents the information this token collected from itself and the tokens before it, picked by what it was looking for.

## Note

All code on the main branch was written by hand. There are some different branches, for example for the presentation of the project, that I ended up using AI for (to save some time).


