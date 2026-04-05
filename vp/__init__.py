"""VP: A graph-centric federated learning framework."""

from vp.core.config import VPConfig, NodeConfig, TrainResult, EvalResult, RoundConfig
from vp.core.node import Node, ServerNode, ClientNode, PeerNode
from vp.core.graph import FederatedGraph
from vp.comm.base import Communicator
from vp.comm.simulated import SimulatedCommunicator
from vp.strategy.base import Strategy, get_strategy, list_strategies, register_strategy

# ── Strategies (all importable as vp.XxxYyy) ──
from vp.strategy.fedavg import FedAvg
from vp.strategy.fedprox import FedProx
from vp.strategy.gossip import GossipAvg
from vp.strategy.fedadamw import FedAdamW
from vp.strategy.fedmkt import FedMKT, FedMKTTrainer
from vp.strategy.fedhssl import FedHSSL, FedHSSLTrainer
from vp.strategy.bppvfl import BPPVFL, AdaptiveDPNoise, BiometricAuthenticator
from vp.strategy.fedufa import FedUFA, FedUFATrainer
from vp.strategy.fedqclip import FedQClip
from vp.strategy.krum import Krum
from vp.strategy.median import CoordinateMedian, TrimmedMean
from vp.strategy.rfa import RFA
from vp.strategy.signsgd import SignSGD
from vp.strategy.fedpaq import FedPAQ
from vp.strategy.fetchsgd import FetchSGD
from vp.strategy.scaffold import SCAFFOLD
from vp.strategy.fednova import FedNova
from vp.strategy.fedopt import FedAdam, FedYogi, FedAdagrad
from vp.strategy.feddyn import FedDyn
from vp.strategy.moon import MOON
from vp.strategy.afl import AFL
from vp.strategy.qffl import qFFL
from vp.strategy.ditto import Ditto
from vp.strategy.cffl import CFFL
from vp.strategy.splitnn import SplitNN, SplitNNTrainer
from vp.strategy.fedbcd import FedBCD
from vp.strategy.blindfl import BlindFL
from vp.strategy.fedpara import FedPara, FedParaLayer
from vp.strategy.ffa_lora import FFALoRA, FrozenLoRALinear
from vp.strategy.fedit import FedIT
from vp.strategy.fedbuff import FedBuff
from vp.strategy.fedma import FedMA
from vp.strategy.dp_fedavg import DPFedAvg
from vp.strategy.fed_shapley import FedShapley

# ── Trainer ──
from vp.trainer.base import Trainer
from vp.trainer.classic_trainer import ClassicTrainer

# ── Callback ──
from vp.callback.base import Callback, CallbackList, LoggingCallback, EarlyStoppingCallback
from vp.callback.inference_callback import InferenceCallback

# ── Runner ──
from vp.runner.centralized_runner import CentralizedRunner
from vp.runner.decentralized_runner import DecentralizedRunner

# ── Privacy ──
from vp.privacy.base import PrivacyModule
from vp.privacy.dp import DifferentialPrivacy
from vp.privacy.secure_agg import SecureAggregation

# ── Utils ──
from vp.utils.logging import setup_logging

# ── Inference ──
from vp.inference.base import InferenceEngine, SamplingParams, InferenceResult
from vp.inference.vllm_engine import VLLMEngine
from vp.inference.hf_engine import HFEngine

# ── High-level API ──
from vp.api import run, infer

__version__ = "0.1.0"
