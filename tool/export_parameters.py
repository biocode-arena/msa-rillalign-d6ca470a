"""Reproduce the numeric CPU data from the published ESM-2 and structure checkpoints.

Usage: python export_parameters.py model.safetensors structure_module_only.pt output_dir
The benchmark build reads the bundled data directly.
"""
import collections
import io
import json
import pickle
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np


def dense(stream, weights, bias):
    """Write 16 output channels interleaved in groups of four input channels."""
    count, width = weights.shape
    padding = (-count) % 16
    if padding:
        weights = np.pad(weights, ((0, padding), (0, 0)))
        bias = np.pad(bias, (0, padding))
    scale = np.maximum(np.max(np.abs(weights), axis=1) / 127, 1e-12)
    q = np.rint(weights / scale[:, None]).clip(-127, 127).astype("i1")
    scale.astype("<f4").tofile(stream)
    bias.astype("<f4").tofile(stream)
    (-64 * q.sum(axis=1)).astype("<i4").tofile(stream)
    q.reshape(-1, 16, width // 4, 4).transpose(0, 2, 1, 3).tofile(stream)


def write_float(stream, array):
    array.astype("<f4", copy=False).tofile(stream)


def write_norm(stream, pair):
    for param in pair:
        write_float(stream, param)


def export_encoder(path, dest):
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        meta = json.loads(stream.read(length))

    def get(name):
        spec = meta[name]
        if spec["dtype"] != "F32":
            raise ValueError(f"expected float32 for {name}")
        return np.memmap(path, dtype="<f4", mode="r", offset=8 + length + spec["data_offsets"][0],
                         shape=tuple(spec["shape"]))

    def linear(name):
        return get(name + ".weight"), get(name + ".bias")

    tokens = get("esm.embeddings.word_embeddings.weight")
    layers = sum(k.endswith(".attention.self.query.weight") for k in meta)
    contact = linear("esm.contact_head.regression")
    with dest.open("wb") as stream:
        stream.write(struct.pack("<3i", tokens.shape[1], layers, contact[0].size // layers))
        for values in (tokens, contact[1], contact[0]):
            write_float(stream, values)
        write_norm(stream, linear("esm.encoder.emb_layer_norm_after"))
        for k in range(layers):
            layer = f"esm.encoder.layer.{k}."
            write_norm(stream, linear(layer + "attention.LayerNorm"))
            qkv = [linear(layer + "attention.self." + term) for term in ("query", "key", "value")]
            dense(stream, *(np.concatenate(group) for group in zip(*qkv)))
            dense(stream, *linear(layer + "attention.output.dense"))
            write_norm(stream, linear(layer + "LayerNorm"))
            dense(stream, *linear(layer + "intermediate.dense"))
            dense(stream, *linear(layer + "output.dense"))
        dense(stream, *linear("lm_head.dense"))
        write_norm(stream, linear("lm_head.layer_norm"))
        write_float(stream, get("lm_head.bias"))


class ConfigValue:
    pass


def tensor_spec(storage, offset, shape, stride, *unused):
    return storage, offset, shape, stride


class CheckpointReader(pickle.Unpickler):
    def persistent_load(self, identifier):
        return identifier

    def find_class(self, module, name):
        if module == "collections" and name in ("OrderedDict", "defaultdict"):
            return getattr(collections, name)
        if module == "torch" and name in ("FloatStorage", "LongStorage", "HalfStorage"):
            return name
        if module == "torch._utils" and name.startswith("_rebuild_tensor"):
            return tensor_spec
        if module.startswith("omegaconf.") or (module, name) in (("typing", "Any"), ("argparse", "Namespace")):
            return ConfigValue
        if (module, name) == ("__builtin__", "dict"):
            return dict
        raise ValueError(f"unknown checkpoint metadata type {module}.{name}")


def export_readouts(archive, dest):
    index = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
    state = CheckpointReader(io.BytesIO(archive.read(index))).load()["model"]

    def get(key):
        storage, offset, shape, stride = state[key]
        dtype = np.dtype({"HalfStorage": "<f2", "FloatStorage": "<f4", "LongStorage": "<i8"}[storage[1]])
        raw = archive.read(index[:-8] + "data/" + str(storage[2]))
        arr = np.ndarray(shape, dtype=dtype, buffer=raw, offset=offset * dtype.itemsize,
                         strides=tuple(step * dtype.itemsize for step in stride))
        return arr.astype(np.float32)

    def linear(key):
        return get(key + ".weight"), get(key + ".bias")

    with (dest / "probe.dat").open("wb") as stream:
        layer = get("esm_s_combine")
        channels = len(get("esm_z_mlp.0.weight"))
        stream.write(struct.pack("<3i", len(get("esm_s_mlp.0.weight")), len(layer) - 1, channels))
        mix = np.exp(layer - layer.max())
        write_float(stream, mix / mix.sum())
        write_norm(stream, linear("esm_s_mlp.0"))
        dense(stream, *linear("esm_s_mlp.1"))
        w, bias = linear("esm_s_mlp.3")
        project, offset = linear("trunk.trunk2sm_s")
        dense(stream, project @ w, project @ (bias + get("trunk.recycle_s_norm.bias")) + offset)
        write_float(stream, get("embedding.weight")[:21] @ project.T)
        write_norm(stream, linear("trunk.structure_module.layer_norm_s"))
        w, bias = linear("esm_z_mlp.1")
        scale, shift = linear("esm_z_mlp.0")
        padded = np.pad(w * scale, ((0, 0), (0, (-channels) % 16)))
        dense(stream, padded, w @ shift + bias)
        w, bias = linear("esm_z_mlp.3")
        project, offset = linear("distogram_head")
        dense(stream, project @ w, project @ (bias + get("trunk.recycle_z_norm.bias") +
                                               get("trunk.recycle_disto.weight")[0]) + offset)
        positions = get("trunk.pairwise_positional_embedding.embedding.weight")
        write_float(stream, ((positions[33:] + positions[33::-1][:33]) * .5) @ project.T)

    prefix = "trunk.structure_module."
    with (dest / "frame.dat").open("wb") as stream:
        w, bias = linear("esm_z_mlp.3")
        project, offset = linear("trunk.trunk2sm_z")
        dense(stream, project @ w, project @ (bias + get("trunk.recycle_z_norm.bias") +
                                               get("trunk.recycle_disto.weight")[0]) + offset)
        write_float(stream, positions[1:] @ project.T)
        write_norm(stream, linear(prefix + "layer_norm_z"))
        dense(stream, *linear(prefix + "ipa.linear_b"))
        dense(stream, *linear(prefix + "linear_in"))
        terms = [linear(prefix + "ipa." + name) for name in
                 ("linear_q", "linear_kv", "linear_q_points", "linear_kv_points")]
        dense(stream, *(np.concatenate(group) for group in zip(*terms)))
        write_float(stream, get(prefix + "ipa.head_weights"))
        dense(stream, *linear(prefix + "ipa.linear_out"))
        write_norm(stream, linear(prefix + "layer_norm_ipa"))
        for k in range(1, 4):
            dense(stream, *linear(prefix + f"transition.layers.0.linear_{k}"))
        write_norm(stream, linear(prefix + "transition.layer_norm"))
        dense(stream, *linear(prefix + "bb_update.linear"))

    with (dest / "confidence.dat").open("wb") as stream:
        write_norm(stream, linear("lddt_head.0"))
        weights, bias = linear("lddt_head.1")
        for k in (2, 3):
            w, b = linear(f"lddt_head.{k}")
            if k == 3:
                w, b = w[50:100], b[50:100]
            weights, bias = w @ weights, w @ bias + b
        write_float(stream, weights)
        write_float(stream, bias)


if __name__ == "__main__":
    encoder, structure, output = map(Path, sys.argv[1:])
    output.mkdir(exist_ok=True, parents=True)
    export_encoder(encoder, output / "encoder.dat")
    with zipfile.ZipFile(structure) as archive:
        export_readouts(archive, output)
