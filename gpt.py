from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from tokenizer import Tokenizer

torch.manual_seed(seed=1337)  # type: ignore
device = "cuda" if torch.cuda.is_available() else "cpu"
# torch.set_printoptions(profile="full", linewidth=150)  # type: ignore


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int  # (dim V) comes from the tokenizer at runtime
    block_size: int  # (dim T) max context_length for prediction
    n_embd: int  # (dim C) size of a token embedding, 512 in reference paper
    n_head: int  # number of independent attention heads
    n_layer: int  # number of stacked transformer blocks
    # dimension of the ffwd layer should be bigger than the embeddings.
    # the attention is all you need paper says by a factor of 4.
    ffwd_expansion: int
    # share weights that are randomly set to zero during training.
    # the attention is all you need paper uses 0.1.
    dropout: float

    # component switches for the ablation (see variants.py).
    # a switched off component is not created, so it adds no parameters.
    use_pos_emb: bool  # add positional embeddings to the token embeddings
    use_attention: bool  # multi-head self-attention in each block
    use_ffwd: bool  # feed forward network in each block
    use_residual: bool  # sublayers add to x instead of replacing it
    use_layernorm: bool  # layer norm after each sublayer

    # n_head must be a divisor of n_embd (see multi head attention)
    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int  # (dim B) independent sequences to process parallelly in one pass
    max_iters: int  # training iterations
    learning_rate: float
    eval_interval: int  # print the loss every eval_interval iterations
    eval_iters: int


class AttentionHead(nn.Module):
    """One head of masked (causal) self-attention"""

    def __init__(self, config: ModelConfig, head_size: int) -> None:
        super().__init__()
        # input: vectors of size C. output: vectors of size head_size.
        # "Typically, people dont use bias in these linear layers" (?)
        self.key = nn.Linear(
            in_features=config.n_embd, out_features=head_size, bias=False
        )
        self.query = nn.Linear(
            in_features=config.n_embd, out_features=head_size, bias=False
        )
        self.value = nn.Linear(
            in_features=config.n_embd, out_features=head_size, bias=False
        )

        # dont want to have to recreate the lower triangular for masking every use.
        # so it gets stored in a buffer.
        # a buffer is part of the module's state
        # but is not a parameter, so the optimizer doesn't train it
        self.register_buffer(
            name="tril",
            tensor=torch.tril(input=torch.ones(config.block_size, config.block_size)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)  # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        v = self.value(x)  # (B, T, hs)

        # attention scores (affinities), scaled by 1/sqrt(hs)
        # x^{-0.5} = 1/sqrt(x)
        # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5

        # hide (mask) the future.
        # tril is built once as TxT
        # but T can be shorter than block_size during generation.
        # so it has to be sliced up to T
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # attention weights
        weights = F.softmax(input=scores, dim=-1)  # (B, T, T)

        # each output row is a weighted average of the value vectors
        out = weights @ v  # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        # create a list of num_heads independent attention heads
        # the C of the attention heads have to add up to n_embd
        # because they get concatenated
        self.heads = nn.ModuleList(
            modules=[
                AttentionHead(config=config, head_size=config.n_embd // config.n_head)
                for _ in range(config.n_head)
            ]
        )

        # for mix attention slices
        # without it, each head could only write to its own feature slice of C
        self.mix_heads = nn.Linear(
            in_features=config.n_embd, out_features=config.n_embd
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # each head returns a vector of size  (B, T, hs)
        # concatenated along channels -> (B, T, num_heads * hs)
        # basically, the hs is smaller than n_embd
        # by concatening along C, the length increases to n_embd again
        x = torch.cat(tensors=[h(x) for h in self.heads], dim=-1)

        return self.mix_heads(x)  # (B,T,C)


class FeedFoward(nn.Module):
    """Linear, ReLU, Linear. Also called MLP.

    The idea: tokens have had enough time to communicate with each other (attention).
    But they havent had time to "think on" what they found from the other tokens.

    Attention is communcation. It moves information between positions.
    The feed-forward network is computation. It turns the collected information into new features.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(
                in_features=config.n_embd,
                out_features=config.ffwd_expansion * config.n_embd,
            ),
            nn.ReLU(),
            # ending on ReLU would only let it add to x, never subtract
            # so add another linear layer that turns
            # the output into an update that gets added to x.
            # similar to the mixing of attention heads with a final linear layer.
            nn.Linear(
                in_features=config.ffwd_expansion * config.n_embd,
                out_features=config.n_embd,
            ),
        )

    def forward(self, x):
        return self.net(x)


class GPTBlock(nn.Module):
    """One computation unit of a transformer.
    The transformer stacks communication (attention) layers
    with consequent computation (feedforward) layers.
    Together they form one block. These blocks are repeated
    many times to become a deep neural network.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.use_residual = config.use_residual

        # attention heads that run in parallel
        # = communication
        self.sa_heads: MultiHeadAttention | None = (
            MultiHeadAttention(config=config) if config.use_attention else None
        )  # (B,T,C)

        # feed forward network
        # = computation
        self.ffwd: FeedFoward | None = (
            FeedFoward(config) if config.use_ffwd else None
        )  # (B,T,C)

        # Resacels each embedding vector to have mean 0 and sd 1
        # Identity passes x through unchanged when layer norm is switched off
        self.lnorm1: nn.Module = (
            nn.LayerNorm(normalized_shape=config.n_embd)
            if config.use_layernorm
            else nn.Identity()
        )
        self.lnorm2: nn.Module = (
            nn.LayerNorm(normalized_shape=config.n_embd)
            if config.use_layernorm
            else nn.Identity()
        )

        # dropout randomly zeroes out weights during training
        self.dropout = nn.Dropout(p=config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # enrich embeddings with multi-head self-attention
        if self.sa_heads is not None:
            x = self.sublayer(x=x, layer=self.sa_heads, lnorm=self.lnorm1)  # (B,T,C)

        # enrich embeddings with feed forward network
        # all tokens go through it independently
        # they all try to enrich the attention data they gathered
        # about each other on their own
        if self.ffwd is not None:
            x = self.sublayer(x=x, layer=self.ffwd, lnorm=self.lnorm2)  # (B,T,C)
        return x

    def sublayer(
        self, x: torch.Tensor, layer: nn.Module, lnorm: nn.Module
    ) -> torch.Tensor:
        # dropout for regularziation
        update = self.dropout(layer(x))
        # adding to x is the residual connection.
        # without it, the layer output replaces x.
        x = x + update if self.use_residual else update
        # lnorm on embeddings to keep them from growing extreme values
        return lnorm(x)


class GPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.token_embedding_table: torch.nn.Embedding = nn.Embedding(
            num_embeddings=config.vocab_size, embedding_dim=config.n_embd
        )  # (V, C)
        # print("Embedding table:")
        # print(f"  {self.token_embedding_table}")
        # print(f"  {self.token_embedding_table.weight.detach()}")
        self.position_embedding_table: nn.Embedding | None = (
            nn.Embedding(num_embeddings=config.block_size, embedding_dim=config.n_embd)
            if config.use_pos_emb
            else None
        )  # (T,C)

        # aiayn also applies dropout to embeddings and pos encodings
        # zeroes out features of the embedding vectors
        self.embd_dropout = nn.Dropout(p=config.dropout)

        # the attention is all you need paper uses 6 blocks
        # each block maps (B,T,C) -> (B,T,C), so they can be chained
        self.blocks = nn.Sequential(
            *[GPTBlock(config=config) for _ in range(config.n_layer)]
        )  # n_layer x (B,T,C)

        self.lm_head = nn.Linear(
            in_features=config.n_embd, out_features=config.vocab_size
        )  # weight (V, C), maps C to V

        # store config in the model as well
        # proven to be helpful
        self.config = config

    def forward(
        self, xb: torch.Tensor, yb: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = xb.shape

        # integer array indexing to get embeddings
        tok_embd = self.token_embedding_table(xb)  # (B,T,C)

        x = tok_embd  # (B,T,C)
        if self.position_embedding_table is not None:
            # get position encodings
            pos_embd = self.position_embedding_table(
                torch.arange(end=T, device=xb.device)
            )  # T, C

            # enrich embeddings with positional encoding
            # now x holds not just the token identities (the token embeddings)
            # but also the positions at which they occur
            x = x + pos_embd  # (B,T,C) + (T,C) = (B,T,C)

        # aiayn also applies dropout to embeddings and pos encodings
        # zeroes out features of the embedding vectors
        x = self.embd_dropout(x)  # (B,T,C)

        # pass embeddings through the stack of sequentials blocks
        x = self.blocks(x)  # (B,T,C)

        # use linear layer to project embeddings to vocabulary space
        logits = self.lm_head(x)  # (B,T,V)

        # print(f"Logits: {logits}")
        if yb is None:
            loss = None
        else:
            # compute negative log likelihood loss
            # goal: return logits and loss
            # isuse: pytorch expects dimensions differently
            B, T, V = logits.shape
            # so we need to juggle them around
            # flatten logits and targets
            logits = logits.view(B * T, V)
            yb = yb.view(B * T)
            # result: blocks and batches concatenated into one
            # one batch has BxT training examples
            # cross entropy returns one loss for the entire batch (mean loss)
            loss = F.cross_entropy(input=logits, target=yb)
        return logits, loss

    def print_embeddings(self) -> None:
        for i, row in enumerate(iterable=self.token_embedding_table.weight.detach()):
            print(f"{i}: {row}")

    def generate(self, idcs: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Autoregressive loop
        Extend the B batches of size T by a new token one at a time.
        Continually generate across batches in the time dimension.
        From (B,T) to (B,T+1), then (B,T+2) and so on.
        """
        for _ in range(max_new_tokens):
            # the position table and the mask only cover block_size positions
            # so the model can only work with block_size tokens at a time
            idcs_cond = idcs[:, -self.config.block_size :]

            # do a prediction
            # calls the forward pass of the model
            # the returned logits are of shape (B,T,V)
            # they are essentialy scores for all possible next tokens
            logits, _ = self(idcs_cond)

            # get the last token from each block
            # it represents the prediction for the token that comes next
            # the earlier positions actually predict tokens we already have
            logits = logits[:, -1, :]

            # turn scores into nice probabilities
            probs = F.softmax(input=logits, dim=1)

            # sample a likely token from the prob distribution
            idx_next = torch.multinomial(input=probs, num_samples=1)

            # append the token to the end of the sequence
            idcs = torch.cat(tensors=(idcs, idx_next), dim=1)

        return idcs


def train(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    block_size: int,
) -> list[dict[str, float]]:
    """Train the model and return the loss history: one entry per evaluation.

    When training ends, the model holds the weights of the evaluation with
    the lowest val loss, so a model that starts to overfit is not kept.
    """
    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    for i in range(config.max_iters):
        # evaluate loss every couple of epochs
        # also evaluate after the last iteration to get the final loss
        if i % config.eval_interval == 0 or i == config.max_iters - 1:
            losses = estimate_loss(
                splits={"train": train_data, "val": val_data},
                model=model,
                config=config,
                block_size=block_size,
            )
            history.append({"step": i, **losses})
            if losses["val"] < best_val:
                best_val = losses["val"]
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
            print(
                f"Step {i:>5}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )

        xb, yb = get_batch(
            data=train_data, block_size=block_size, batch_size=config.batch_size
        )
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)  # reset gradients
        loss.backward()  # compute gradients
        optimizer.step()  # adjust weights using gradients
    model.load_state_dict(best_state)
    return history


@torch.no_grad()  # no backprop needed
def estimate_loss(
    splits: dict[str, torch.Tensor],
    model: nn.Module,
    config: TrainConfig,
    block_size: int,
) -> dict[str, float]:
    """Estimate loss by averaging over a number of batches from train and val splits.

    Draw eval_iters many batches for test and val split.
    For each batch, calculate the loss by running the model on the batch.
    At the end, average the loss of all eval_iters batches by split.
    Gives a less noisy estimate of the loss.
    """
    # some pytorch features (e.g. dropoff) behave differently in eval / train
    # so we have to turn it on / off explicitly
    model.eval()

    # dict of train / val losses
    losses: dict[str, float] = {}

    # for train and val split, draw some batches
    # run the model on it and average their loss by split
    for name, data in splits.items():
        batch_losses = torch.zeros(config.eval_iters)
        for i in range(config.eval_iters):
            xb, yb = get_batch(
                data=data, block_size=block_size, batch_size=config.batch_size
            )
            _, loss = model(xb, yb)
            batch_losses[i] = loss.item()
        losses[name] = batch_losses.mean().item()

    model.train()
    return losses


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(low=0, high=len(data) - block_size, size=(batch_size,))
    # print(f"Starting indeces for current batch: {ix}")
    x = torch.stack(tensors=[data[i : i + block_size] for i in ix])
    y = torch.stack(tensors=[data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


def main() -> None:
    with open(file="input.txt", mode="r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = Tokenizer(text)

    # Set up model HP
    model_config = ModelConfig(
        vocab_size=len(tokenizer.vocab),
        block_size=8,
        n_embd=32,
        n_head=4,
        n_layer=6,
        ffwd_expansion=4,
        dropout=0.1,
        use_pos_emb=True,
        use_attention=True,
        use_ffwd=True,
        use_residual=True,
        use_layernorm=True,
    )
    print(model_config)

    # Set up train HP
    train_config = TrainConfig(
        batch_size=32,
        max_iters=5000,
        learning_rate=1e-3,
        eval_interval=300,
        eval_iters=200,
    )
    print(train_config)

    # encoding = tokenizer.encode(s="Hello World")
    # decoding = tokenizer.decode(encoding)
    # print(f"Encoded 'Hello World': {encoding}")
    # print(f"Decoded 'Hello World': {decoding}")
    print(f"Device: {device}")
    data = torch.tensor(data=tokenizer.encode(s=text), dtype=torch.long, device=device)
    # print(f"Data shape: {data.shape} Data Type: {data.dtype}")
    # n_chars = 6
    # print(f"First {n_chars} characters: {data[:n_chars]}")

    print("Splitting dataset: ")
    split_n = int(0.9 * len(data))
    train_data = data[:split_n]
    val_data = data[split_n:]
    print(f"  Test: 1 - {len(train_data):_}")
    print(f"  Val: {len(train_data) + 1:_} - {len(data):_}")

    # x = train_data[: model_config.block_size]
    # y = train_data[1 : model_config.block_size + 1]  # offset by one

    # xb, yb = get_batch(
    #     data=train_data,
    #     block_size=model_config.block_size,
    #     batch_size=train_config.batch_size,
    # )
    # print("Example input:")
    # print(f"  {xb.size()}")
    # print(f"  {xb}")
    # print("Decoded input:")
    # for row in xb.tolist():
    #     print(f"  {tokenizer.decode(row)!r}")
    # print("Example target:")
    # print(f"  {yb.size()}")
    # print(f"  {yb}")
    # print("Decoded target:")
    # for row in yb.tolist():
    #     print(f"  {tokenizer.decode(row)!r}")

    # moves all parameters and buffers (e.g. tril) to the device.
    # the pytorch docs advise to do this before creating the optimizer.
    m = GPT(config=model_config).to(device)
    # logits, loss = m(xb, yb)  # calls m.forward()
    # print("GPT:")
    # print(f"  Logits shape: {logits.shape}")
    # print(f"  Loss: {loss}")

    # print("Example generation before train:")
    # start = torch.zeros(
    #     size=(1, 1), dtype=torch.long
    # )  # need to make this a 64, because for us 64 is \n
    # tokens = m.generate(idcs=start, max_new_tokens=100)[0]
    # print(f"  {tokenizer.decode(tokens.tolist())!r}")
    # m.print_embeddings()

    # -- do training loop --
    optimizer = torch.optim.AdamW(params=m.parameters(), lr=train_config.learning_rate)
    print(f"Starting training loop with {train_config.max_iters} iterations...")
    train(
        train_data=train_data,
        val_data=val_data,
        model=m,
        optimizer=optimizer,
        config=train_config,
        block_size=model_config.block_size,
    )
    print("Training finished.")

    # -- do prediction --
    # start from a newline, so the model begins like a new line of the play.
    # shape (1, 1): one batch with one token.
    start = torch.tensor(
        data=[tokenizer.encode(s="\n")], dtype=torch.long, device=device
    )
    print("Generation after training: ")
    # eval mode turns dropout off
    # add it here so that generation uses the full NN
    m.eval()
    tokens = m.generate(idcs=start, max_new_tokens=200)[0]
    print(f"  {tokenizer.decode(tokens.tolist())!r}")


if __name__ == "__main__":
    main()
