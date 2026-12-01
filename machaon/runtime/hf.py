"""A thin runtime over a Hugging Face causal LM.

Deliberately small: this module knows how to find a layer, read and write one
weight as float64, and produce logits or NLL.  It does not know what an edit is.

Layer discovery covers the common families, so the same code paths work from a
randomly initialised 40k-parameter model up to an 8B checkpoint.
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

# Ordered from most to least specific.  First match wins.
LAYER_PATHS = (
    "model.language_model.layers",  # Qwen3.5/3.6 multimodal wrapper
    "model.layers",        # Llama, Qwen, Mistral, Gemma, Phi
    "transformer.h",       # GPT-2, GPT-J style
    "gpt_neox.layers",     # GPT-NeoX, Pythia
    "model.decoder.layers",# OPT
    "transformer.blocks",  # MPT
)


def _resolve(model: Any, dotted: str) -> Any:
    cur = model
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def load_pretrained(model_path: str, **kwargs) -> Any:
    """Load a text or multimodal checkpoint through the right AutoModel.

    Qwen3.5/3.6 wrappers expose a language model under
    ``model.language_model`` and use ``AutoModelForImageTextToText``. Text-only
    causal models keep the ordinary ``AutoModelForCausalLM`` path.
    """
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    config = AutoConfig.from_pretrained(model_path)
    architectures = tuple(getattr(config, "architectures", ()) or ())
    multimodal = bool(getattr(config, "vision_config", None))
    multimodal = multimodal or any(
        "ConditionalGeneration" in name for name in architectures)
    loader = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    if "dtype" in kwargs:
        try:
            import transformers

            parts = transformers.__version__.split(".")
            recent = (int(parts[0]), int(parts[1])) >= (4, 56)
        except (ImportError, ValueError, IndexError):
            recent = False
        if not recent:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
    return loader.from_pretrained(model_path, **kwargs)


def declared_dtype(model_path: str) -> Any:
    """Return the checkpoint's declared floating dtype, if it has one.

    ``auto`` used to mean "let Transformers choose", which silently loaded
    float32 even when the checkpoint declared bfloat16.  An edit solved in
    float32 and then written back to bfloat16 storage can lose its margin, so
    ``auto`` must mean the dtype a normal loader would use.
    """
    import torch
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path)
    value = getattr(config, "dtype", None)
    if value is None:
        value = getattr(config, "torch_dtype", None)
    if isinstance(value, str):
        value = getattr(torch, value, None)
    if isinstance(value, torch.dtype) and value.is_floating_point:
        return value
    return None


def layer_container(model: Any) -> tuple:
    """Return ``(container, dotted_path)`` for the decoder blocks."""
    for path in LAYER_PATHS:
        try:
            return _resolve(model, path), path
        except AttributeError:
            continue
    raise AttributeError(
        "could not find decoder layers; tried %s. "
        "Add your architecture to machaon.runtime.hf.LAYER_PATHS." % (LAYER_PATHS,)
    )


class HFModel:
    """A causal LM plus the few operations weight editing needs."""

    def __init__(self, model: Any, tokenizer: Any = None, device: Any = None) -> None:
        import torch

        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self._torch = torch

    # -- structure ------------------------------------------------------

    @property
    def layers(self) -> List[Any]:
        return list(layer_container(self.model)[0])

    @property
    def layer_path(self) -> str:
        return layer_container(self.model)[1]

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def resolve(self, dotted: str) -> Any:
        return _resolve(self.model, dotted)

    def module_names(self, suffix: Optional[str] = None) -> List[str]:
        names = [name for name, _ in self.model.named_modules() if name]
        if suffix:
            names = [n for n in names if n.endswith(suffix)]
        return names

    def edit_target(self, layer: int, suffix: str = "mlp.down_proj") -> str:
        """Dotted name of ``layers[layer].<suffix>`` for this architecture.

        ``mlp.down_proj`` on Llama-family models; GPT-2 names the same matrix
        ``mlp.c_proj``.  Callers can pass either and get the right one.
        """
        candidates = [suffix]
        if suffix.endswith("down_proj"):
            candidates.append(suffix.replace("down_proj", "c_proj"))
        elif suffix.endswith("c_proj"):
            candidates.append(suffix.replace("c_proj", "down_proj"))
        prefix = "%s.%d" % (self.layer_path, int(layer))
        for candidate in candidates:
            name = "%s.%s.weight" % (prefix, candidate)
            try:
                self.resolve(name)
                return name
            except AttributeError:
                continue
        raise AttributeError(
            "no %r under %s; available: %s"
            % (suffix, prefix, self.module_names()[:0] or "see model.named_modules()")
        )

    # -- weights --------------------------------------------------------

    @staticmethod
    def _stores_weight_transposed(module: Any) -> bool:
        """True when ``module.weight`` is ``(in, out)`` instead of ``(out, in)``.

        ``transformers.Conv1D`` (GPT-2 style) stores ``(nx, nf)`` and computes
        ``x @ W``; ``nn.Linear`` stores ``(out, in)`` and computes ``x @ W.T``.
        The rest of this project speaks one language: ``W`` is ``(d_out, d_in)``.
        """
        return module.__class__.__name__ == "Conv1D"

    def weight_shape(self, name: str) -> tuple:
        """Canonical ``(d_out, d_in)`` of a weight, whatever the module stores."""
        module = self._module_holding(name)
        param = getattr(module, name.rsplit(".", 1)[-1])
        shape = tuple(param.shape)
        return tuple(reversed(shape)) if self._stores_weight_transposed(module) else shape

    def _densify_module(self, path: str) -> bool:
        import torch

        module = self.resolve(path)
        weight = getattr(module, "weight", None)
        if weight is None:
            return False
        quantised = (
            type(module).__name__ == "QLinear"
            or "QBytes" in type(weight).__name__
            or "QTensor" in type(weight).__name__
        )
        if not quantised:
            return False

        grand_path, _, module_attr = path.rpartition(".")
        grandparent = self.resolve(grand_path) if grand_path else self.model
        dense_weight = weight.detach().float().cpu()
        bias = getattr(module, "bias", None)
        linear = torch.nn.Linear(
            dense_weight.shape[1], dense_weight.shape[0],
            bias=bias is not None, dtype=torch.float32,
        )
        with torch.no_grad():
            linear.weight.copy_(dense_weight)
            if bias is not None:
                linear.bias.copy_(bias.detach().float().cpu())
        setattr(grandparent, module_attr, linear.to(self.device))
        return True

    def densify_layer(self, layer: int) -> int:
        """Replace every quantised linear in one decoder block with float32."""
        prefix = "%s.%d." % (self.layer_path, layer)
        names = [n for n, _ in self.model.named_modules() if n.startswith(prefix)]
        return sum(1 for n in names if self._densify_module(n))

    def densify_from(self, layer: int) -> int:
        """Densify ``layer`` and every layer after it.

        This is what makes a gradient solve affordable at 7B: backward only
        traverses the blocks after the edit point, so only they need to be
        differentiable. The quantised layers before it stay frozen and cheap.
        """
        return sum(self.densify_layer(i) for i in range(int(layer), self.n_layers))

    def densify(self, name: str) -> bool:
        """Replace a quantised linear holding ``name`` with a float32 copy.

        Quantised weights (quanto, bitsandbytes) do not accept an in-place
        write: ``copy_`` rounds the delta away or is a no-op. Replacing just the
        edited layer keeps the rest of the model quantised, so memory stays low
        while the edit path stays exactly the same.
        """

        parent_path, _, _attr = name.rpartition(".")
        return self._densify_module(parent_path)

    def read(self, name: str) -> np.ndarray:
        """Read one weight as float64, always in ``(d_out, d_in)`` orientation."""
        tensor = self.resolve(name)
        if not hasattr(tensor, "detach"):
            raise TypeError("%s is not a parameter or buffer" % name)
        array = tensor.detach().float().cpu().numpy()
        if self._stores_weight_transposed(self._module_holding(name)):
            array = array.T
        return np.ascontiguousarray(array, dtype=np.float64)

    def write(self, name: str, values: np.ndarray) -> None:
        """Write one weight given in ``(d_out, d_in)`` orientation."""
        module = self._module_holding(name)
        param = getattr(module, name.rsplit(".", 1)[-1])
        array = np.ascontiguousarray(values, dtype=np.float32)
        expected = self.weight_shape(name)
        if array.shape != expected:
            raise ValueError(
                "shape %r does not match %s %r" % (array.shape, name, expected)
            )
        if self._stores_weight_transposed(module):
            array = np.ascontiguousarray(array.T)
        with self._torch.no_grad():
            param.copy_(self._torch.from_numpy(array).to(device=param.device, dtype=param.dtype))

    def stored_values(self, name: str, values: np.ndarray) -> np.ndarray:
        """Convert canonical ``(d_out, d_in)`` values to the checkpoint layout.

        This is the bridge for checkpoint writers: ``read`` and ``write`` always
        speak the canonical orientation, while a GPT-2 ``Conv1D`` stores
        ``(d_in, d_out)``.  A saved tensor must use the stored orientation.
        """
        array = np.asarray(values)
        if self._stores_weight_transposed(self._module_holding(name)):
            array = array.T
        return np.ascontiguousarray(array)

    def _module_holding(self, name: str) -> Any:
        parent, _, attr = name.rpartition(".")
        return _resolve(self.model, parent) if parent else self.model

    # -- inference ------------------------------------------------------

    def encode(self, texts: Sequence[str]):
        """Tokenise and right-pad. Returns ``(input_ids, attention_mask)``.

        Padded manually because several tokenizers (GPT-2 among them) ship
        without a pad token; we never mutate the caller's tokenizer.
        """
        import torch

        if self.tokenizer is None:
            raise RuntimeError("this runtime has no tokenizer; use *_ids methods")
        sequences = [self.tokenizer(text)["input_ids"] for text in texts]
        if not sequences:
            raise ValueError("no texts to encode")
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        width = max(len(seq) for seq in sequences)
        ids = np.full((len(sequences), width), pad_id, dtype=np.int64)
        mask = np.zeros((len(sequences), width), dtype=np.int64)
        for row, seq in enumerate(sequences):
            ids[row, : len(seq)] = seq
            mask[row, : len(seq)] = 1
        return (
            torch.as_tensor(ids, device=self.device),
            torch.as_tensor(mask, device=self.device),
        )

    def _ids_tensor(self, value: Any):
        """Move token-id arrays or tensors to the runtime device safely."""
        import torch

        if hasattr(value, "detach"):
            return value.detach().to(device=self.device, dtype=torch.long)
        return torch.as_tensor(
            np.asarray(value), dtype=torch.long, device=self.device
        )

    def next_logits_ids(self, input_ids: Any, attention_mask: Any = None) -> np.ndarray:
        """Next-token logits at the last *real* position, as ``(n, vocab)``."""
        import torch

        ids = self._ids_tensor(input_ids)
        mask = None
        if attention_mask is not None:
            mask = self._ids_tensor(attention_mask)
        with torch.no_grad():
            out = self.model(ids, attention_mask=mask)
        if mask is None:
            return out.logits[:, -1, :].float().cpu().numpy()
        rows = torch.arange(ids.shape[0], device=self.device)
        last = mask.sum(dim=-1) - 1
        return out.logits[rows, last, :].float().cpu().numpy()

    def _to_ids(self, items: Sequence[Any]):
        """Accept either a list of prompts or a list of 1-D token-id sequences."""
        items = list(items)
        if items and isinstance(items[0], str):
            if self.tokenizer is None:
                raise RuntimeError("text input requires a tokenizer; pass token ids")
            return self.encode(items)
        rows = []
        for item in items:
            if hasattr(item, "detach"):
                item = item.detach().cpu().numpy()
            array = np.asarray(item, dtype=np.int64)
            if array.ndim == 1:
                rows.append(array)
            elif array.ndim == 2:
                rows.extend(list(array))
            else:
                raise ValueError("token ids must be 1-D or 2-D, got %r" % (array.shape,))
        if not rows:
            raise ValueError("no token ids to score")
        lengths = {len(row) for row in rows}
        if len(lengths) != 1:
            raise ValueError(
                "token id rows have different lengths; pad them yourself or pass text"
            )
        return np.asarray(rows, dtype=np.int64)

    def next_logits(self, items: Sequence[Any]) -> np.ndarray:
        items = list(items)
        if items and isinstance(items[0], str):
            ids, mask = self.encode(items)
            return self.next_logits_ids(ids, mask)
        return self.next_logits_ids(self._to_ids(items))

    def capture_module_input(self, name: str, input_ids: Any, position: int = -1) -> np.ndarray:
        """The tensor entering module ``name`` at one position.

        This is the ROME "key": the input the edited matrix actually sees, not
        the residual stream before the final layer norm.
        """
        import torch

        module = self.resolve(name)
        ids = self._ids_tensor(input_ids)
        box = {}

        def hook(_module, inputs):
            box["x"] = inputs[0].detach()

        handle = module.register_forward_pre_hook(hook)
        try:
            with torch.no_grad():
                self.model(ids)
        finally:
            handle.remove()
        if "x" not in box:
            raise RuntimeError("module %s was never called" % name)
        return box["x"][:, position, :].float().cpu().numpy().astype(np.float64)

    def nll_ids(self, input_ids: Any, attention_mask: Any = None) -> np.ndarray:
        """Mean negative log-likelihood per real token, as ``(n,)`` float64."""
        import torch

        ids = self._ids_tensor(input_ids)
        if ids.ndim != 2 or ids.shape[1] < 2:
            raise ValueError("NLL needs at least two tokens per row")
        mask = None
        if attention_mask is not None:
            mask = self._ids_tensor(attention_mask)
        with torch.no_grad():
            logits = self.model(ids, attention_mask=mask).logits.float()
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        targets = ids[:, 1:]
        gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if mask is None:
            return (-gathered.mean(dim=-1)).float().cpu().numpy().astype(np.float64)
        weights = mask[:, 1:].float()
        total = -(gathered.float() * weights).sum(dim=-1)
        return (
            total / weights.sum(dim=-1).clamp(min=1.0)
        ).float().cpu().numpy().astype(np.float64)

    def nll(self, items: Sequence[Any]) -> np.ndarray:
        items = list(items)
        if items and isinstance(items[0], str):
            ids, mask = self.encode(items)
            return self.nll_ids(ids, mask)
        return self.nll_ids(self._to_ids(items))

    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
    ) -> list:
        """Greedy, deterministic generation. One prompt at a time.

        Batched generation needs left padding, which several tokenizers do not
        configure; correctness beats throughput for an evaluation harness.
        Sampling arguments are opt-in and are passed straight through to the
        model, which makes them usable as a WSP headroom baseline.
        """
        records = self.generate_records(
            prompts,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seed=seed,
        )
        return [record["text"] for record in records]

    def generate_records(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
    ) -> list:
        """Generate text plus the stop trace used by mechanism metrics.

        Each record includes ``generated_tokens``, ``hit_token_limit`` and
        ``stopped_on_eos``. The last two are deliberately separate: a model can
        emit EOS exactly at the budget boundary, which is not a truncation.
        """
        import torch

        if self.tokenizer is None:
            raise RuntimeError("generate needs a tokenizer")
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        outputs = []
        for prompt in prompts:
            ids, mask = self.encode([prompt])
            if seed is not None:
                torch.manual_seed(int(seed))
            gen_kwargs = {
                "input_ids": ids,
                "attention_mask": mask,
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(do_sample),
                "pad_token_id": pad_id,
            }
            if do_sample:
                gen_kwargs.update({
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "top_k": int(top_k),
                    "repetition_penalty": float(repetition_penalty),
                })
            with torch.no_grad():
                generated = self.model.generate(**gen_kwargs)
            new_tokens = generated[0, ids.shape[1]:]
            count = int(new_tokens.shape[0])
            eos_ids = self.tokenizer.eos_token_id
            if isinstance(eos_ids, (list, tuple)):
                eos_ids = {int(value) for value in eos_ids}
            elif eos_ids is None:
                eos_ids = set()
            else:
                eos_ids = {int(eos_ids)}
            stopped_on_eos = bool(
                count > 0
                and int(new_tokens[-1].item()) in eos_ids
            )
            outputs.append({
                "text": self.tokenizer.decode(new_tokens, skip_special_tokens=True),
                "generated_tokens": count,
                "hit_token_limit": bool(count >= int(max_new_tokens) and not stopped_on_eos),
                "stopped_on_eos": stopped_on_eos,
            })
        return outputs

    def score_continuations(self, pairs: Sequence[tuple]) -> np.ndarray:
        """Mean log-probability of each continuation given its prompt.

        Tokenises prompt and continuation separately so the boundary is exact;
        used for multiple-choice scoring and answer-level edit metrics.
        """
        import torch

        if self.tokenizer is None:
            raise RuntimeError("this runtime has no tokenizer")
        scores = []
        for prompt, continuation in pairs:
            prefix = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            suffix = self.tokenizer(continuation, add_special_tokens=False)["input_ids"]
            if not suffix:
                raise ValueError("empty continuation")
            ids = torch.as_tensor([prefix + suffix], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.model(ids).logits.float()
            log_probs = torch.log_softmax(logits[0, :-1, :], dim=-1)
            targets = ids[0, 1:]
            start = len(prefix) - 1
            picked = log_probs[start:, :].gather(
                -1, targets[start:].unsqueeze(-1)
            ).squeeze(-1)
            scores.append(float(picked.mean()))
        return np.asarray(scores, dtype=np.float64)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))
