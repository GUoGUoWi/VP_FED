"""High-level convenience API for running federated learning experiments."""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vp.callback.base import Callback, CallbackList
from vp.comm.simulated import SimulatedCommunicator
from vp.core.node import ClientNode, ServerNode
from vp.core.graph import FederatedGraph
from vp.data.partitioner import IIDPartitioner, Partitioner
from vp.privacy.base import PrivacyModule
from vp.runner.centralized_runner import CentralizedRunner
from vp.strategy.base import Strategy, get_strategy
from vp.trainer.classic_trainer import ClassicTrainer

logger = logging.getLogger("vp.api")


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_partitioner(partitioner: str | Partitioner) -> Partitioner:
    if isinstance(partitioner, Partitioner):
        return partitioner
    name = partitioner.lower()
    if name == "iid":
        return IIDPartitioner()
    # Lazy imports to avoid pulling in optional partitioners at module level
    from vp.data.partitioner import DirichletPartitioner, PathologicalPartitioner
    if name == "dirichlet":
        return DirichletPartitioner()
    if name == "pathological":
        return PathologicalPartitioner()
    raise ValueError(f"Unknown partitioner '{partitioner}'. Use 'iid', 'dirichlet', 'pathological', or a Partitioner instance.")


def run(
    strategy: str | Strategy = "fedavg",
    model: nn.Module | None = None,
    dataset: Dataset | None = None,
    num_clients: int = 5,
    num_rounds: int = 10,
    partitioner: str | Partitioner = "iid",
    lr: float = 0.01,
    local_epochs: int = 5,
    batch_size: int = 64,
    device: str = "auto",
    privacy: PrivacyModule | None = None,
    callbacks: list[Callback] | None = None,
    **strategy_kwargs: Any,
) -> dict[str, Any]:
    """Run a federated learning experiment with minimal boilerplate.

    Parameters
    ----------
    strategy : str or Strategy
        Strategy name (e.g. ``"fedavg"``, ``"fedprox"``) or instance.
    model : nn.Module
        The global model architecture. Each client gets a deep copy.
    dataset : Dataset
        Full training dataset to be partitioned across clients.
    num_clients : int
        Number of federated clients.
    num_rounds : int
        Number of communication rounds.
    partitioner : str or Partitioner
        Data partitioning scheme (``"iid"``, ``"dirichlet"``, ``"pathological"``
        or a :class:`Partitioner` instance).
    lr : float
        Client learning rate.
    local_epochs : int
        Number of local training epochs per round.
    batch_size : int
        Client batch size.
    device : str
        ``"auto"``, ``"cpu"``, or ``"cuda"``.
    privacy : PrivacyModule, optional
        Privacy mechanism applied during training.
    callbacks : list[Callback], optional
        Callbacks for the training loop.
    **strategy_kwargs
        Extra keyword arguments forwarded to the strategy constructor
        (e.g. ``mu=0.01`` for FedProx).

    Returns
    -------
    dict
        ``{"history": [...], "server": ServerNode}``
    """
    if model is None:
        raise ValueError("model is required")
    if dataset is None:
        raise ValueError("dataset is required")

    dev = _resolve_device(device)

    # 1. Resolve strategy
    if isinstance(strategy, str):
        strat = get_strategy(strategy, **strategy_kwargs)
    else:
        strat = strategy

    # 2. Partition data
    part = _resolve_partitioner(partitioner)
    subsets = part.partition(dataset, num_clients)

    # 3. Create client nodes
    clients: list[ClientNode] = []
    for i, subset in enumerate(subsets):
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
        trainer = ClassicTrainer(
            model=model,
            lr=lr,
            local_epochs=local_epochs,
            data_loader=loader,
            device=str(dev),
            strategy=strat,
        )
        clients.append(ClientNode(node_id=f"client_{i}", trainer=trainer))

    # 4. Build graph
    server = ServerNode(node_id="server", strategy=strat)
    graph = FederatedGraph.star(server, clients)

    # 5. Run
    cb_list = CallbackList(callbacks) if callbacks else CallbackList()
    comm = SimulatedCommunicator()
    runner = CentralizedRunner(
        graph=graph,
        comm=comm,
        num_rounds=num_rounds,
        callbacks=cb_list,
        privacy=privacy,
    )
    result = runner.run()
    result["server"] = server
    return result


def infer(
    model_name_or_path: str,
    prompts: list[str],
    *,
    adapter_path: str | None = None,
    adapter_params: dict[str, Any] | None = None,
    engine: str = "auto",
    sampling_params: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run LLM inference with optional LoRA adapter.

    Parameters
    ----------
    model_name_or_path : str
        HuggingFace model name or local path.
    prompts : list[str]
        Prompts for text generation.
    adapter_path : str, optional
        Path to a PEFT/LoRA adapter directory on disk.
    adapter_params : dict, optional
        In-memory LoRA state-dict (e.g. from federated aggregation).
    engine : str
        ``"auto"`` (try vLLM first, fall back to HF), ``"vllm"``, or ``"hf"``.
    sampling_params : dict, optional
        Sampling parameters (``max_tokens``, ``temperature``, etc.).
    **kwargs
        Extra arguments forwarded to ``engine.load_model()``.

    Returns
    -------
    dict
        ``{"generated_texts": [...], "metrics": {...}}``
    """
    from vp.inference.base import SamplingParams as SP
    from vp.inference.hf_engine import HFEngine
    from vp.inference.vllm_engine import VLLMEngine

    # Resolve engine
    eng = None
    if engine == "vllm":
        eng = VLLMEngine()
    elif engine == "hf":
        eng = HFEngine()
    else:  # auto
        try:
            eng = VLLMEngine()
            eng.load_model(
                model_name_or_path,
                adapter_path=adapter_path,
                adapter_params=adapter_params,
                **kwargs,
            )
        except ImportError:
            logger.info("vLLM not available, falling back to HuggingFace engine")
            eng = HFEngine()
        except Exception:
            logger.info("vLLM init failed, falling back to HuggingFace engine")
            eng = HFEngine()

    # Load model if not already loaded (auto path may have loaded it above)
    if not hasattr(eng, "_llm") or (hasattr(eng, "_llm") and eng._llm is None):
        if not hasattr(eng, "_model") or (hasattr(eng, "_model") and eng._model is None):
            eng.load_model(
                model_name_or_path,
                adapter_path=adapter_path,
                adapter_params=adapter_params,
                **kwargs,
            )

    # Build sampling params
    sp = SP(**(sampling_params or {}))

    try:
        result = eng.generate(prompts, sp)
        return {
            "generated_texts": result.generated_texts,
            "metrics": result.metrics,
        }
    finally:
        eng.shutdown()
