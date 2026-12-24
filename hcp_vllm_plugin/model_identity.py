"""模型身份（model_id）派生规则 —— HCP 文件式 KV 握手用（消费端）。

生产端在 hetero-cp-ringattn/python/hcp_model_identity.py（被
hcp_pd_export.py 调用写入 meta.json），消费端即本模块（被
HcpFileConnector 握手校验调用）。两侧必须使用完全相同的规则；
修改任一侧时必须同步另一侧并更新两侧单测。

派生格式（6 段，冒号分隔）::

    <model_type>:<num_hidden_layers>:<hidden_size>:<num_attention_heads>:<num_key_value_heads>:<rope_theta>

示例（Qwen2-0.5B）::

    qwen2:24:896:14:2:1000000

规则细节：
- ``num_key_value_heads`` 缺失时回退到 ``num_attention_heads``（MHA 模型）。
- ``rope_theta`` 为整数值（如 1000000.0）时输出整数串，避免
  "1000000" 与 "1000000.0" 的字符串漂移；非整数用 repr。
- 任一必需字段缺失 / 为 None / 无法解析 → ValueError（fail-closed，
  不允许「身份未知」通过握手）。
- hf_config 可为 HuggingFace config 对象或 dict。
"""

from __future__ import annotations

from typing import Any


def _get_field(hf_config: Any, name: str) -> Any:
    if isinstance(hf_config, dict):
        return hf_config.get(name, None)
    return getattr(hf_config, name, None)


def _as_int(value: Any, name: str) -> int:
    if value is None or isinstance(value, bool):
        raise ValueError(f"HCP model identity: missing/invalid {name}={value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"HCP model identity: missing/invalid {name}={value!r}"
        ) from exc


def _format_rope_theta(value: Any) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError(
            f"HCP model identity: missing/invalid rope_theta={value!r}"
        )
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"HCP model identity: missing/invalid rope_theta={value!r}"
        ) from exc
    if f.is_integer():
        return str(int(f))
    return repr(f)


def model_identity_from_hf_config(hf_config: Any) -> str:
    """Derive the canonical model identity string from an HF config."""
    model_type = _get_field(hf_config, "model_type")
    if not model_type:
        raise ValueError("HCP model identity: missing model_type")
    num_hidden_layers = _as_int(
        _get_field(hf_config, "num_hidden_layers"), "num_hidden_layers"
    )
    hidden_size = _as_int(_get_field(hf_config, "hidden_size"), "hidden_size")
    num_attention_heads = _as_int(
        _get_field(hf_config, "num_attention_heads"), "num_attention_heads"
    )
    num_kv_heads = _get_field(hf_config, "num_key_value_heads")
    if num_kv_heads is None:
        num_kv_heads = num_attention_heads
    else:
        num_kv_heads = _as_int(num_kv_heads, "num_key_value_heads")
    rope_theta = _format_rope_theta(_get_field(hf_config, "rope_theta"))
    return (
        f"{model_type}:{num_hidden_layers}:{hidden_size}:"
        f"{num_attention_heads}:{num_kv_heads}:{rope_theta}"
    )
