"""G0-C/D 单测：001-g0-fail-closed 的 FR-104 / FR-105 / FR-106（vLLM 连接器）。

纯 Python + 轻量 stub（本机无 vllm/torch/safetensors 安装），覆盖：
- FR-104: file_connector / ring_connector 的 preempt/resume 元数据：
  new_req 正常、resumed(cached) 被包含、未调度/零 token 请求保留待下次、
  只 pop 已发出条目、块数不足 fail-closed。
- FR-105: model_id 派生规则 + HcpFileConnector 握手
  一致通过 / 篡改报错 / 缺失报错。
- FR-106: decode-ring 默认路径无 P2P transport 时的 fail-fast
  (consumer-side WORKER init 报 ValueError; start_load_kv 防御检查)。

运行（hcp-vllm-plugin 仓根）::

    python3 -m unittest discover -s tests -p 'test_*.py' -v
"""

import json
import logging
import os
import sys
import tempfile
import types
import unittest

# ---------------------------------------------------------------------------
# sys.modules 最小 stub（必须先于 hcp_vllm_plugin.* 导入）
# ---------------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, data, dtype=None):
        self.data = list(data)
        self.dtype = dtype
        self.shape = (len(self.data),)

    def __len__(self):
        return len(self.data)

    def to(self, device):
        return self

    def numel(self):
        return len(self.data)


def _ensure_pkg(name, **attrs):
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        mod = sys.modules.get(sub)
        if mod is None:
            mod = types.ModuleType(sub)
            if i < len(parts):
                mod.__path__ = []
            sys.modules[sub] = mod
            if i > 1:
                parent = sys.modules[".".join(parts[: i - 1])]
                setattr(parent, parts[i - 1], mod)
    leaf = sys.modules[name]
    for k, v in attrs.items():
        setattr(leaf, k, v)
    return leaf


def _slot_values(tensor):
    """Flattened slot list from our FakeTensor or a real torch tensor."""
    if hasattr(tensor, "tolist"):
        try:
            return tensor.tolist()
        except Exception:
            pass
    return list(tensor.data)


def _install_ring_backend_stub():
    """ring_backend 会拖入 triton/vllm attention 重型依赖；用最小 stub 顶替。

    先 import 真实包（其 __init__ 只需上面的 vllm stub），再挂子模块 stub，
    避免 _ensure_pkg 创建假 hcp_vllm_plugin 包遮蔽真实包。
    """
    import hcp_vllm_plugin as _pkg

    rb = types.ModuleType("hcp_vllm_plugin.ring_backend")
    rb.PEER_KV_STAGING = {}
    rb.clear_decode_ring = lambda *a, **k: None
    rb.drop_chunk_kv = lambda *a, **k: 0
    rb.map_request_peer = lambda *a, **k: None
    rb.register_decode_ring = lambda *a, **k: None
    rb.set_staging_release_fn = lambda *a, **k: None
    rb.stage_peer_kv = lambda *a, **k: None
    rb.unmap_request_peer = lambda *a, **k: None
    sys.modules["hcp_vllm_plugin.ring_backend"] = rb
    _pkg.ring_backend = rb


def _install_stubs():
    try:
        import torch  # noqa: F401
        import safetensors.torch  # noqa: F401
        import vllm  # noqa: F401
    except Exception:
        pass
    else:
        # 真依赖可用：不覆盖，仅 stub ring_backend（避开 triton）。
        _install_ring_backend_stub()
        return

    torch_mod = _ensure_pkg("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.long = "torch.long"
    torch_mod.float32 = "torch.float32"
    torch_mod.tensor = lambda data, dtype=None: _FakeTensor(data, dtype)
    torch_mod.empty = lambda n, dtype=None: _FakeTensor([0] * int(n), dtype)
    torch_mod.is_tensor = lambda x: isinstance(x, _FakeTensor)

    _ensure_pkg(
        "safetensors.torch",
        load_file=lambda *a, **k: {},
        save_file=lambda *a, **k: None,
    )

    class KVConnectorMetadata:
        pass

    class KVConnectorRole:
        SCHEDULER = "scheduler"
        WORKER = "worker"

    class KVConnectorBase_V1:
        def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
            self._vllm_config = vllm_config
            self._kv_transfer_config = getattr(
                vllm_config, "kv_transfer_config", None
            )
            self._role = role
            self._connector_metadata = None

        def _get_connector_metadata(self):
            return self._connector_metadata

        def bind_connector_metadata(self, meta):
            self._connector_metadata = meta

    class KVConnectorFactory:
        @staticmethod
        def register_connector(*args, **kwargs):
            return None

    class AttentionBackendEnum:
        CUSTOM = "CUSTOM"

    class AttentionMetadata:
        pass

    class SchedulerOutput:
        pass

    class VllmConfig:
        pass

    _ensure_pkg(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorBase_V1=KVConnectorBase_V1,
        KVConnectorMetadata=KVConnectorMetadata,
        KVConnectorRole=KVConnectorRole,
    )
    _ensure_pkg(
        "vllm.distributed.kv_transfer.kv_connector.factory",
        KVConnectorFactory=KVConnectorFactory,
    )
    _ensure_pkg(
        "vllm.v1.attention.backend",
        AttentionMetadata=AttentionMetadata,
    )
    _ensure_pkg(
        "vllm.v1.attention.backends.registry",
        AttentionBackendEnum=AttentionBackendEnum,
        register_backend=lambda *a, **k: None,
    )
    _ensure_pkg("vllm.v1.core.sched.output", SchedulerOutput=SchedulerOutput)
    _ensure_pkg("vllm.config", VllmConfig=VllmConfig)
    _ensure_pkg("vllm.logger", init_logger=lambda name: logging.getLogger(name))
    _install_ring_backend_stub()


_install_stubs()

import hcp_vllm_plugin  # noqa: E402
import hcp_vllm_plugin.file_connector as file_connector  # noqa: E402
import hcp_vllm_plugin.model_identity as model_identity  # noqa: E402
import hcp_vllm_plugin.ring_connector as ring_connector  # noqa: E402

KVConnectorRole = sys.modules[
    "vllm.distributed.kv_transfer.kv_connector.v1.base"
].KVConnectorRole

_TEST_ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Fake 配置 / 请求 / KVCacheBlocks / SchedulerOutput
# ---------------------------------------------------------------------------


class _FakeHFConfig:
    model_type = "qwen2"
    num_hidden_layers = 24
    hidden_size = 896
    num_attention_heads = 14
    num_key_value_heads = 2
    rope_theta = 1000000.0


class _FakeHFConfigMissingRope:
    model_type = "qwen2"
    num_hidden_layers = 24
    hidden_size = 896
    num_attention_heads = 14
    num_key_value_heads = 2


class _FakeModelConfig:
    def __init__(self, hf_config=None, dtype="float32"):
        self.hf_config = hf_config or _FakeHFConfig()
        self.dtype = dtype


class _FakeCacheConfig:
    def __init__(self, block_size=4):
        self.block_size = block_size


class _FakeKVTransferConfig:
    def __init__(self, extra):
        self.extra = dict(extra)

    def get_from_extra_config(self, key, default=None):
        return self.extra.get(key, default)


class _FakeVllmConfig:
    def __init__(self, extra, hf_config=None, block_size=4):
        self.cache_config = _FakeCacheConfig(block_size)
        self.model_config = _FakeModelConfig(hf_config=hf_config)
        self.kv_transfer_config = _FakeKVTransferConfig(extra)


class _BlockObj:
    def __init__(self, block_id):
        self.block_id = block_id


class _FakeBlocks:
    """KVCacheBlocks-like: get_block_ids() -> tuple[list[int], ...]."""

    def __init__(self, ids):
        self._ids = list(ids)

    def get_block_ids(self):
        return (list(self._ids),)


class _FakeBlocksAttrOnly:
    """KVCacheBlocks-like without get_block_ids (`.blocks` fallback)."""

    def __init__(self, ids):
        self.blocks = (tuple(_BlockObj(i) for i in ids),)


class _FakeRequest:
    def __init__(self, req_id, prompt_token_ids, kv_transfer_params=None,
                 sampling_params=None):
        self.request_id = req_id
        self.prompt_token_ids = list(prompt_token_ids)
        self.kv_transfer_params = kv_transfer_params
        self.sampling_params = sampling_params


class _FakeNewReq:
    def __init__(self, req_id, prompt_token_ids=(), block_ids=(),
                 sampling_params=None):
        self.req_id = req_id
        self.prompt_token_ids = list(prompt_token_ids)
        self.block_ids = block_ids
        self.sampling_params = sampling_params


class _FakeCachedReqs:
    def __init__(self, req_ids, resumed_req_ids=()):
        self.req_ids = list(req_ids)
        self.resumed_req_ids = set(resumed_req_ids)


class _FakeSchedulerOutput:
    def __init__(self, new_reqs=(), cached=None, num_scheduled_tokens=None,
                 finished_req_ids=()):
        self.scheduled_new_reqs = list(new_reqs)
        self.scheduled_cached_reqs = cached
        self.num_scheduled_tokens = dict(num_scheduled_tokens or {})
        self.finished_req_ids = set(finished_req_ids)


def _default_meta(**overrides):
    meta = {
        "format": "hcp-kv-v1",
        "model_id": "qwen2:24:896:14:2:1000000",
        "model_dir": "/models/Qwen2-0.5B",
        "prompt_token_ids": list(range(10)),
        "seq_len": 10,
        "num_layers": 24,
        "num_kv_heads": 2,
        "head_dim": 64,
        "dtype": "float32",
        "golden_token_ids": [1, 2, 3],
        "golden_text": "x",
    }
    meta.update(overrides)
    return meta


def _write_meta(root, meta):
    kv_dir = os.path.join(root, "kv")
    os.makedirs(kv_dir, exist_ok=True)
    with open(os.path.join(kv_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    return kv_dir


class _TmpCase(unittest.TestCase):
    def setUp(self):
        # 临时目录放在 repo 内（避免受限环境无法写 /tmp），tearDown 清理
        self._tmp = tempfile.TemporaryDirectory(
            prefix=".g0_tmp_", dir=_TEST_ROOT
        )
        self.addCleanup(self._tmp.cleanup)
        self._orig_env = {
            k: os.environ.get(k)
            for k in ("HCP_RING_DECODE_TRANSPORT", "HCP_RING_DECODE_RING")
        }

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# FR-105: model_id 派生 + 握手
# ---------------------------------------------------------------------------


class ModelIdentityTest(_TmpCase):
    def _make_file_connector(self, meta=None, hf_config=None):
        kv_dir = _write_meta(self._tmp.name, meta or _default_meta())
        vllm_config = _FakeVllmConfig(
            {"hcp_kv_dir": kv_dir}, hf_config=hf_config
        )
        return file_connector.HcpFileConnector(
            vllm_config=vllm_config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=None,
        )

    def test_model_identity_rule_qwen2(self):
        self.assertEqual(
            model_identity.model_identity_from_hf_config(_FakeHFConfig()),
            "qwen2:24:896:14:2:1000000",
        )

    def test_model_identity_accepts_dict(self):
        cfg = {
            "model_type": "qwen2",
            "num_hidden_layers": 24,
            "hidden_size": 896,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "rope_theta": 1000000,
        }
        self.assertEqual(
            model_identity.model_identity_from_hf_config(cfg),
            "qwen2:24:896:14:2:1000000",
        )
        # num_key_value_heads missing -> fallback num_attention_heads
        cfg.pop("num_key_value_heads")
        self.assertEqual(
            model_identity.model_identity_from_hf_config(cfg),
            "qwen2:24:896:14:14:1000000",
        )

    def test_model_identity_non_integer_rope_theta(self):
        self.assertEqual(
            model_identity._format_rope_theta(1000000.5), "1000000.5"
        )

    def test_model_identity_missing_field_raises(self):
        with self.assertRaises(ValueError):
            model_identity.model_identity_from_hf_config(_FakeHFConfigMissingRope())
        with self.assertRaises(ValueError):
            model_identity.model_identity_from_hf_config({"model_type": "qwen2"})

    def test_fr105_matching_model_id_constructs(self):
        conn = self._make_file_connector()
        self.assertEqual(
            conn._meta["model_id"], "qwen2:24:896:14:2:1000000"
        )

    def test_fr105_tampered_model_id_rejected(self):
        meta = _default_meta(model_id="qwen2:24:896:14:4:1000000")
        with self.assertRaises(ValueError) as cm:
            self._make_file_connector(meta=meta)
        self.assertIn("model_id mismatch", str(cm.exception))

    def test_fr105_missing_model_id_rejected(self):
        meta = _default_meta()
        meta.pop("model_id")
        with self.assertRaises(ValueError) as cm:
            self._make_file_connector(meta=meta)
        self.assertIn("missing 'model_id'", str(cm.exception))

    def test_fr105_missing_hf_field_rejected(self):
        kv_dir = _write_meta(self._tmp.name, _default_meta())
        vllm_config = _FakeVllmConfig(
            {"hcp_kv_dir": kv_dir}, hf_config=_FakeHFConfigMissingRope()
        )
        with self.assertRaises(ValueError):
            file_connector.HcpFileConnector(
                vllm_config=vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=None,
            )


# ---------------------------------------------------------------------------
# FR-104: file_connector 元数据
# ---------------------------------------------------------------------------


class FileConnectorMetadataTest(_TmpCase):
    def _make_connector(self):
        kv_dir = _write_meta(self._tmp.name, _default_meta())
        vllm_config = _FakeVllmConfig({"hcp_kv_dir": kv_dir})
        return file_connector.HcpFileConnector(
            vllm_config=vllm_config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=None,
        )

    def test_fr104_new_request_emits_meta(self):
        conn = self._make_connector()
        req = _FakeRequest("r1", list(range(10)))
        conn.update_state_after_alloc(req, _FakeBlocks([5, 6, 7]), 8)
        sched = _FakeSchedulerOutput(
            new_reqs=[_FakeNewReq("r1", list(range(10)), ([5, 6, 7],))],
            cached=_FakeCachedReqs([]),
            num_scheduled_tokens={"r1": 10},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(len(meta.requests), 1)
        rm = meta.requests[0]
        self.assertEqual(rm.n_tokens, 8)  # align_down(10-1, 4)
        self.assertEqual(
            _slot_values(rm.slot_mapping), list(range(20, 28))  # blocks 5,6 -> 20..27
        )
        self.assertEqual(conn._requests_need_load, {})

    def test_fr104_resumed_cached_request_emits_meta(self):
        conn = self._make_connector()
        req = _FakeRequest("r2", list(range(10)))
        conn.update_state_after_alloc(req, _FakeBlocks([9, 10]), 8)
        sched = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["r2"], resumed_req_ids={"r2"}),
            num_scheduled_tokens={"r2": 2},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(len(meta.requests), 1)
        rm = meta.requests[0]
        self.assertEqual(rm.n_tokens, 8)
        self.assertEqual(
            _slot_values(rm.slot_mapping), list(range(36, 44))  # blocks 9,10 -> 36..43
        )
        self.assertEqual(conn._requests_need_load, {})

    def test_fr104_unscheduled_pending_is_retained(self):
        conn = self._make_connector()
        req_a = _FakeRequest("rA", list(range(10)))
        req_b = _FakeRequest("rB", list(range(10)))
        conn.update_state_after_alloc(req_a, _FakeBlocks([1, 2]), 8)
        conn.update_state_after_alloc(req_b, _FakeBlocks([3, 4]), 8)

        # Step 1: only rA is in scheduler output; rB must stay pending.
        sched1 = _FakeSchedulerOutput(
            new_reqs=[_FakeNewReq("rA", list(range(10)), ([1, 2],))],
            cached=_FakeCachedReqs([]),
            num_scheduled_tokens={"rA": 10},
        )
        meta1 = conn.build_connector_meta(sched1)
        self.assertEqual(len(meta1.requests), 1)
        self.assertEqual(set(conn._requests_need_load), {"rB"})
        self.assertEqual(conn._requests_need_load["rB"].block_ids, [3, 4])

        # Step 2: rB resurfaces as a resumed cached request -> emitted.
        sched2 = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["rB"], resumed_req_ids={"rB"}),
            num_scheduled_tokens={"rB": 3},
        )
        meta2 = conn.build_connector_meta(sched2)
        self.assertEqual(len(meta2.requests), 1)
        self.assertEqual(
            _slot_values(meta2.requests[0].slot_mapping), list(range(12, 20))
        )
        self.assertEqual(conn._requests_need_load, {})

    def test_fr104_zero_scheduled_tokens_keeps_pending(self):
        conn = self._make_connector()
        req = _FakeRequest("rC", list(range(10)))
        conn.update_state_after_alloc(req, _FakeBlocks([5, 6]), 8)
        sched = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["rC"]),
            num_scheduled_tokens={"rC": 0},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(meta.requests, [])
        self.assertIn("rC", conn._requests_need_load)

        sched_next = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["rC"]),
            num_scheduled_tokens={"rC": 1},
        )
        meta_next = conn.build_connector_meta(sched_next)
        self.assertEqual(len(meta_next.requests), 1)
        self.assertEqual(conn._requests_need_load, {})

    def test_fr104_zero_external_tokens_not_pending(self):
        conn = self._make_connector()
        req = _FakeRequest("r0", list(range(10)))
        conn.update_state_after_alloc(req, _FakeBlocks([1]), 0)
        self.assertEqual(conn._requests_need_load, {})
        meta = conn.build_connector_meta(
            _FakeSchedulerOutput(
                new_reqs=[_FakeNewReq("r0")],
                cached=_FakeCachedReqs([]),
                num_scheduled_tokens={"r0": 10},
            )
        )
        self.assertEqual(meta.requests, [])

    def test_fr104_blocks_attr_fallback(self):
        conn = self._make_connector()
        req = _FakeRequest("r1", list(range(8)))
        conn.update_state_after_alloc(req, _FakeBlocksAttrOnly([6]), 4)
        meta = conn.build_connector_meta(
            _FakeSchedulerOutput(
                new_reqs=[_FakeNewReq("r1")],
                cached=_FakeCachedReqs([]),
                num_scheduled_tokens={"r1": 8},
            )
        )
        # align_down(8-1, 4) = 4 -> one block (id 6) -> slots 24..27
        self.assertEqual(meta.requests[0].n_tokens, 4)
        self.assertEqual(
            _slot_values(meta.requests[0].slot_mapping), [24, 25, 26, 27]
        )

    def test_fr104_too_few_blocks_fail_closed(self):
        conn = self._make_connector()
        req = _FakeRequest("r1", list(range(10)))
        conn.update_state_after_alloc(req, _FakeBlocks([5]), 8)
        sched = _FakeSchedulerOutput(
            new_reqs=[_FakeNewReq("r1")],
            cached=_FakeCachedReqs([]),
            num_scheduled_tokens={"r1": 10},
        )
        with self.assertRaises(ValueError):
            conn.build_connector_meta(sched)

    def test_fr104_finished_request_pruned(self):
        conn = self._make_connector()
        req = _FakeRequest("rF", list(range(10)))
        conn.update_state_after_alloc(req, _FakeBlocks([5, 6]), 8)
        meta = conn.build_connector_meta(
            _FakeSchedulerOutput(
                new_reqs=[],
                cached=_FakeCachedReqs([]),
                num_scheduled_tokens={},
                finished_req_ids={"rF"},
            )
        )
        self.assertEqual(meta.requests, [])
        self.assertEqual(conn._requests_need_load, {})


# ---------------------------------------------------------------------------
# FR-104: ring_connector 元数据（consumer load / producer store）
# ---------------------------------------------------------------------------


class RingConnectorMetadataTest(_TmpCase):
    def _make_connector(self, role_name, extra=None):
        cfg = {
            "ring_role": role_name,
            "ring_shared_path": self._tmp.name,
            "ring_run_id": "run_test",
            "ring_chunk_id": "chunk0",
            "ring_serve_port": 0,
        }
        cfg.update(extra or {})
        vllm_config = _FakeVllmConfig(cfg)
        return ring_connector.HcpRingKvConnector(
            vllm_config=vllm_config,
            role=KVConnectorRole.SCHEDULER,
            kv_cache_config=None,
        )

    def _consumer_req(self, req_id, n_tokens=10):
        return _FakeRequest(
            req_id,
            list(range(n_tokens)),
            kv_transfer_params={
                "hcp_ring": {
                    "chunk_ids": ["c0"],
                    "peer_urls": ["http://peer:1"],
                    "prefix_len": 8,
                }
            },
        )

    def test_fr104_consumer_new_request_emits_load_meta(self):
        conn = self._make_connector(
            "consumer",
            {
                "ring_prefix_chunk_ids": "c0",
                "ring_peer_url": "http://127.0.0.1:9",
                "ring_prefix_len": 8,
            },
        )
        req = self._consumer_req("r1")
        conn.update_state_after_alloc(req, _FakeBlocks([3, 4]), 8)
        sched = _FakeSchedulerOutput(
            new_reqs=[_FakeNewReq("r1")],
            cached=_FakeCachedReqs([]),
            num_scheduled_tokens={"r1": 10},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(len(meta.requests), 1)
        rm = meta.requests[0]
        self.assertFalse(rm.is_store)
        self.assertEqual(rm.req_id, "r1")
        self.assertEqual(rm.first_block_id, 3)
        self.assertEqual(rm.chunk_keys, ["c0"])
        self.assertEqual(rm.peer_urls, ["http://peer:1"])
        self.assertEqual(rm.prefix_len, 8)
        self.assertEqual(conn._requests_need_load, {})

    def test_fr104_consumer_resumed_cached_request_emits_load_meta(self):
        conn = self._make_connector(
            "consumer",
            {
                "ring_prefix_chunk_ids": "c0",
                "ring_peer_url": "http://127.0.0.1:9",
                "ring_prefix_len": 8,
            },
        )
        req = self._consumer_req("r2")
        conn.update_state_after_alloc(req, _FakeBlocks([7, 8]), 8)
        sched = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["r2"], resumed_req_ids={"r2"}),
            num_scheduled_tokens={"r2": 4},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(len(meta.requests), 1)
        rm = meta.requests[0]
        self.assertFalse(rm.is_store)
        self.assertEqual(rm.req_id, "r2")
        self.assertEqual(rm.first_block_id, 7)
        self.assertEqual(rm.prefix_len, 8)
        self.assertEqual(conn._requests_need_load, {})

    def test_fr104_consumer_unscheduled_pending_retained(self):
        conn = self._make_connector(
            "consumer",
            {
                "ring_prefix_chunk_ids": "c0",
                "ring_peer_url": "http://127.0.0.1:9",
                "ring_prefix_len": 8,
            },
        )
        req_a = self._consumer_req("rA")
        req_b = self._consumer_req("rB")
        conn.update_state_after_alloc(req_a, _FakeBlocks([1, 2]), 8)
        conn.update_state_after_alloc(req_b, _FakeBlocks([3, 4]), 8)

        sched1 = _FakeSchedulerOutput(
            new_reqs=[_FakeNewReq("rA")],
            cached=_FakeCachedReqs([]),
            num_scheduled_tokens={"rA": 10},
        )
        meta1 = conn.build_connector_meta(sched1)
        self.assertEqual(len(meta1.requests), 1)
        self.assertEqual(set(conn._requests_need_load), {"rB"})

        sched2 = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["rB"], resumed_req_ids={"rB"}),
            num_scheduled_tokens={"rB": 2},
        )
        meta2 = conn.build_connector_meta(sched2)
        self.assertEqual(len(meta2.requests), 1)
        self.assertEqual(meta2.requests[0].req_id, "rB")
        self.assertEqual(meta2.requests[0].first_block_id, 3)
        self.assertEqual(conn._requests_need_load, {})

    def test_fr104_consumer_zero_tokens_keeps_pending(self):
        conn = self._make_connector(
            "consumer",
            {
                "ring_prefix_chunk_ids": "c0",
                "ring_peer_url": "http://127.0.0.1:9",
                "ring_prefix_len": 8,
            },
        )
        req = self._consumer_req("rC")
        conn.update_state_after_alloc(req, _FakeBlocks([5, 6]), 8)
        meta = conn.build_connector_meta(
            _FakeSchedulerOutput(
                new_reqs=[],
                cached=_FakeCachedReqs(["rC"]),
                num_scheduled_tokens={"rC": 0},
            )
        )
        self.assertEqual(meta.requests, [])
        self.assertIn("rC", conn._requests_need_load)

    def test_fr104_consumer_missing_blocks_fail_closed(self):
        conn = self._make_connector(
            "consumer",
            {
                "ring_prefix_chunk_ids": "c0",
                "ring_peer_url": "http://127.0.0.1:9",
                "ring_prefix_len": 8,
            },
        )
        req = self._consumer_req("rE")
        with self.assertRaises(ValueError):
            conn.update_state_after_alloc(req, _FakeBlocks([]), 8)

    def test_fr104_producer_store_meta_once(self):
        conn = self._make_connector("producer")
        req = _FakeRequest("p1", list(range(8)))
        conn.update_state_after_alloc(req, _FakeBlocks([2, 3]), 0)
        self.assertIn("p1", conn._producer_pending)

        sched = _FakeSchedulerOutput(
            new_reqs=[_FakeNewReq("p1", list(range(8)), ([2, 3],))],
            cached=_FakeCachedReqs([]),
            num_scheduled_tokens={"p1": 8},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(len(meta.requests), 1)
        rm = meta.requests[0]
        self.assertTrue(rm.is_store)
        self.assertEqual(rm.chunk_key, "chunk0")
        self.assertEqual(_slot_values(rm.slot_mapping), list(range(8, 16)))
        self.assertEqual(conn._producer_pending, {})

        # Decode step: cached request must NOT re-emit store metadata.
        sched_decode = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["p1"]),
            num_scheduled_tokens={"p1": 1},
        )
        meta_decode = conn.build_connector_meta(sched_decode)
        self.assertEqual(meta_decode.requests, [])

    def test_fr104_producer_resumed_reemits_store_meta(self):
        conn = self._make_connector("producer")
        req = _FakeRequest("p2", list(range(8)))
        # Preempted -> resumed: scheduler calls update_state_after_alloc again.
        conn.update_state_after_alloc(req, _FakeBlocks([4, 5]), 0)
        sched = _FakeSchedulerOutput(
            new_reqs=[],
            cached=_FakeCachedReqs(["p2"], resumed_req_ids={"p2"}),
            num_scheduled_tokens={"p2": 8},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(len(meta.requests), 1)
        self.assertTrue(meta.requests[0].is_store)
        self.assertEqual(
            _slot_values(meta.requests[0].slot_mapping), list(range(16, 24))
        )

    def test_fr104_ring_role_emits_both_load_and_store(self):
        conn = self._make_connector(
            "ring",
            {
                "ring_order": "c0@http://p:1,chunk0@http://p:2",
                "ring_my_chunk": "chunk0",
            },
        )
        # ring role: consumer prefix derived from ring_order (c0 @ http://p:1)
        req = _FakeRequest(
            "rr1",
            list(range(16)),
            kv_transfer_params={"hcp_ring": {"prefix_len": 8}},
        )
        conn.update_state_after_alloc(req, _FakeBlocks([11, 12, 13, 14]), 8)
        sched = _FakeSchedulerOutput(
            new_reqs=[_FakeNewReq("rr1")],
            cached=_FakeCachedReqs([]),
            num_scheduled_tokens={"rr1": 16},
        )
        meta = conn.build_connector_meta(sched)
        self.assertEqual(len(meta.requests), 2)
        load_metas = [r for r in meta.requests if not r.is_store]
        store_metas = [r for r in meta.requests if r.is_store]
        self.assertEqual(len(load_metas), 1)
        self.assertEqual(len(store_metas), 1)
        lm = load_metas[0]
        self.assertEqual(lm.req_id, "rr1")
        self.assertEqual(lm.first_block_id, 11)
        self.assertEqual(lm.chunk_keys, ["c0"])
        self.assertEqual(lm.peer_urls, ["http://p:1"])
        self.assertEqual(lm.prefix_len, 8)
        sm = store_metas[0]
        self.assertEqual(sm.chunk_key, "chunk0")
        # skip = align_down(8, 4) = 8 -> blocks 13,14 -> slots 52..59
        self.assertEqual(_slot_values(sm.slot_mapping), list(range(52, 60)))
        self.assertEqual(conn._requests_need_load, {})
        self.assertEqual(conn._producer_pending, {})

    def test_fr104_ring_pending_cleanup_on_finished(self):
        conn = self._make_connector(
            "ring",
            {
                "ring_order": "c0@http://p:1,chunk0@http://p:2",
                "ring_my_chunk": "chunk0",
            },
        )
        req = _FakeRequest(
            "rr2",
            list(range(16)),
            kv_transfer_params={"hcp_ring": {"prefix_len": 8}},
        )
        conn.update_state_after_alloc(req, _FakeBlocks([1, 2, 3, 4]), 8)
        self.assertIn("rr2", conn._requests_need_load)
        self.assertIn("rr2", conn._producer_pending)
        meta = conn.build_connector_meta(
            _FakeSchedulerOutput(
                new_reqs=[],
                cached=_FakeCachedReqs([]),
                num_scheduled_tokens={},
                finished_req_ids={"rr2"},
            )
        )
        self.assertEqual(meta.requests, [])
        self.assertEqual(conn._requests_need_load, {})
        self.assertEqual(conn._producer_pending, {})
        self.assertEqual(meta.finished_req_ids, ["rr2"])

    def test_make_slot_mapping_matches_old_formula(self):
        conn = self._make_connector("producer")
        # token 10, block_size 4 -> n=8; skip=0 -> blocks[0:2] -> slots
        sm = conn._make_slot_mapping(list(range(10)), [3, 7, 9])
        self.assertEqual(
            _slot_values(sm), [12, 13, 14, 15, 28, 29, 30, 31]
        )
        # skip=4 -> start block index 1 (block 7) -> slots 28..31
        sm2 = conn._make_slot_mapping(list(range(10)), [3, 7, 9], skip=4)
        self.assertEqual(_slot_values(sm2), [28, 29, 30, 31])
        # empty block slice -> empty tensor
        sm3 = conn._make_slot_mapping([], [])
        self.assertEqual(_slot_values(sm3), [])


class RingP2pFailFastTest(_TmpCase):
    """FR-106: decode-ring 默认需要 P2P transport，缺失即 fail-fast。"""

    def _make_connector(self, role_name, extra=None):
        cfg = {
            "ring_role": role_name,
            "ring_shared_path": self._tmp.name,
            "ring_run_id": "run_fr106",
            "ring_chunk_id": "chunk0",
            "ring_serve_port": 0,
        }
        cfg.update(extra or {})
        return ring_connector.HcpRingKvConnector(
            vllm_config=_FakeVllmConfig(cfg),
            role=KVConnectorRole.WORKER,
            kv_cache_config=None,
        )

    def test_fr106_consumer_side_roles_fail_fast_without_transport(self):
        os.environ.pop("HCP_RING_DECODE_RING", None)  # default "1"
        os.environ.pop("HCP_RING_DECODE_TRANSPORT", None)
        for role_name in ("consumer", "relay", "ring"):
            with self.subTest(role=role_name):
                with self.assertRaises(ValueError) as cm:
                    self._make_connector(role_name)
                msg = str(cm.exception)
                self.assertIn("ring_decode_order", msg)
                self.assertIn("HCP_RING_DECODE_RING=0", msg)

    def test_fr106_legacy_env_consumer_init_ok(self):
        os.environ["HCP_RING_DECODE_RING"] = "0"
        conn = self._make_connector("consumer")
        self.assertIsNone(conn._ring_transport)

    def test_fr106_producer_only_needs_no_transport(self):
        os.environ.pop("HCP_RING_DECODE_RING", None)
        conn = self._make_connector("producer")
        self.assertIsNone(conn._ring_transport)

    def test_fr106_configured_decode_order_starts_transport(self):
        os.environ.pop("HCP_RING_DECODE_RING", None)
        import hcp_vllm_plugin as pkg

        rt = types.ModuleType("hcp_vllm_plugin.ring_transport")
        fake_transport = object()
        init_calls = []

        def _init_ring_transport(addrs, idx):
            init_calls.append((list(addrs), idx))
            return fake_transport

        rt.init_ring_transport = _init_ring_transport
        rd = types.ModuleType("hcp_vllm_plugin.ring_decode")

        class _FakeRingDecodeNode:
            def __init__(self, run_dir, partial_chunks, my_index):
                self.run_dir = run_dir
                self.partial_chunks = partial_chunks
                self.my_index = my_index
                self.relay_started = False

            def start_relay(self, transport):
                self.relay_started = True

        rd.RingDecodeNode = _FakeRingDecodeNode
        saved = {
            name: sys.modules.get(name)
            for name in (
                "hcp_vllm_plugin.ring_transport",
                "hcp_vllm_plugin.ring_decode",
            )
        }
        saved_attrs = {
            name: getattr(pkg, name, None)
            for name in ("ring_transport", "ring_decode")
        }
        sys.modules["hcp_vllm_plugin.ring_transport"] = rt
        pkg.ring_transport = rt
        sys.modules["hcp_vllm_plugin.ring_decode"] = rd
        pkg.ring_decode = rd

        def _restore():
            for name, mod in (
                ("hcp_vllm_plugin.ring_transport", rt),
                ("hcp_vllm_plugin.ring_decode", rd),
            ):
                if saved.get(name) is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = saved[name]
                attr = name.rsplit(".", 1)[1]
                if saved_attrs.get(attr) is None:
                    if getattr(pkg, attr, None) is mod:
                        delattr(pkg, attr)
                else:
                    setattr(pkg, attr, saved_attrs[attr])

        self.addCleanup(_restore)

        conn = self._make_connector(
            "consumer",
            {
                "ring_decode_order": "127.0.0.1:18500,127.0.0.1:18501",
                "ring_decode_index": "0",
            },
        )
        self.assertIs(conn._ring_transport, fake_transport)
        self.assertIsNotNone(conn._ring_node)
        self.assertEqual(
            init_calls,
            [([("127.0.0.1", 18500), ("127.0.0.1", 18501)], 0)],
        )

    def test_fr106_start_load_kv_fails_before_side_effects(self):
        os.environ["HCP_RING_DECODE_RING"] = "0"
        conn = self._make_connector("producer")  # no transport started
        os.environ["HCP_RING_DECODE_RING"] = "1"  # flipped after init
        meta = ring_connector.HcpRingConnectorMetadata(
            requests=[
                ring_connector.RingReqMeta(
                    is_store=False,
                    chunk_key="",
                    req_id="r1",
                    first_block_id=3,
                    chunk_keys=["c0"],
                    peer_urls=["http://peer:1"],
                    prefix_len=8,
                )
            ]
        )
        conn.bind_connector_metadata(meta)

        class _FakeForwardContext:
            no_compile_layers = {}

        with self.assertRaises(RuntimeError) as cm:
            conn.start_load_kv(_FakeForwardContext())
        self.assertIn("ring_decode_order", str(cm.exception))
        self.assertEqual(conn._live, {})
        self.assertEqual(conn._chunk_refs, {})
        self.assertEqual(conn._ring_blocks, {})
        self.assertEqual(conn._streams, {})


if __name__ == "__main__":
    unittest.main()
