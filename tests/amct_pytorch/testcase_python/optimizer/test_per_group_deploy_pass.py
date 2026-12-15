#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
import unittest

import numpy as np
import torch
from onnx import onnx_pb

from amct_pytorch.classic.graph_based.amct_pytorch.common.utils.onnx_node_util import (
    AttributeProtoHelper,
)
from amct_pytorch.classic.graph_based.amct_pytorch.graph.graph import Graph
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.convert_anti_quant_offset_for_deploy_pass import (
    ConvertAntiQuantOffsetForDeployPass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.decompose_gemm_per_group_pass import (
    DecomposeGemmPerGroupPass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.insert_dequant_pass import (
    InsertDequantPass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.insert_fakequant_linear_pass import (
    InsertFakequantLinearPass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.rename_per_group_dequant_pass import (
    RenamePerGroupDequantPass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.set_matmul_group_size_pass import (
    SetMatMulGroupSizePass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.update_per_group_dequant_param_pass import (
    UpdatePerGroupDequantParamPass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.optimizer.weight_fakequant_pass import (
    WeightFakequantPass,
)
from amct_pytorch.classic.graph_based.amct_pytorch.utils.onnx_initializer_util import (
    TensorProtoHelper,
)


def _add_initializer(graph_proto, name, data, data_type_name='FLOAT'):
    tensor = graph_proto.initializer.add()
    tensor.name = name
    helper = TensorProtoHelper(tensor)
    helper.set_data(
        np.asarray(data).reshape(-1).tolist(),
        data_type_name,
        list(np.asarray(data).shape),
    )


def _build_gemm_model(k=32, n=8, with_bias=True):
    model = onnx_pb.ModelProto()
    graph_proto = model.graph
    data0 = graph_proto.input.add()
    data0.name = 'data0'
    data0.type.tensor_type.shape.dim.add().dim_value = 1
    data0.type.tensor_type.shape.dim.add().dim_value = k

    rng = np.random.RandomState(0)
    _add_initializer(graph_proto, 'fc.weights', rng.randn(k, n).astype(np.float32))
    if with_bias:
        _add_initializer(graph_proto, 'fc.bias', rng.randn(n).astype(np.float32))

    gemm = graph_proto.node.add()
    gemm.name = 'fc'
    gemm.op_type = 'Gemm'
    # An omitted optional Gemm input (bias C) is represented as an empty string.
    gemm.input[:] = (
        ['data0', 'fc.weights', 'fc.bias'] if with_bias else ['data0', 'fc.weights', '']
    )
    gemm.output[:] = ['output']
    trans_b = gemm.attribute.add()
    trans_b.name = 'transB'
    trans_b.type = onnx_pb.AttributeProto.AttributeType.INT
    trans_b.i = 0

    output = graph_proto.output.add()
    output.name = 'output'
    output.type.tensor_type.shape.dim.add().dim_value = 1
    output.type.tensor_type.shape.dim.add().dim_value = n
    return model


def _build_anti_quant_with_constant_offset(n=8):
    """AscendAntiQuantV2 whose int32 offset is carried by a Constant node."""
    model = onnx_pb.ModelProto()
    graph_proto = model.graph
    _add_initializer(graph_proto, 'w', np.zeros((4, n), np.float32), 'FLOAT')
    _add_initializer(graph_proto, 'scale', np.ones((1, n), np.float32), 'FLOAT')

    off = graph_proto.node.add()
    off.name = 'off_const'
    off.op_type = 'Constant'
    off.output[:] = ['off_const']
    attr = off.attribute.add()
    attr.name = 'value'
    attr.type = onnx_pb.AttributeProto.AttributeType.TENSOR
    TensorProtoHelper(attr.t).set_data([1, 2, 3, 4], 'INT32', dims=[4])

    anti = graph_proto.node.add()
    anti.name = 'anti'
    anti.op_type = 'AscendAntiQuantV2'
    anti.input[:] = ['w', 'scale', 'off_const']
    anti.output[:] = ['y']

    out = graph_proto.output.add()
    out.name = 'y'
    return model


def _build_matmul_transpose_model(m=1, k=32, n=8):
    """MatMul(data0[M,K], Transpose(weights[N,K])) -> [M,N]."""
    model = onnx_pb.ModelProto()
    graph_proto = model.graph
    data0 = graph_proto.input.add()
    data0.name = 'data0'
    data0.type.tensor_type.shape.dim.add().dim_value = m
    data0.type.tensor_type.shape.dim.add().dim_value = k
    rng = np.random.RandomState(0)
    _add_initializer(graph_proto, 'fc.weights', rng.randn(n, k).astype(np.float32))

    tr = graph_proto.node.add()
    tr.name = 'fc.weights.transpose'
    tr.op_type = 'Transpose'
    tr.input[:] = ['fc.weights']
    tr.output[:] = ['fc.weights.t']
    perm = tr.attribute.add()
    perm.name = 'perm'
    perm.type = onnx_pb.AttributeProto.AttributeType.INTS
    perm.ints.extend([1, 0])

    mm = graph_proto.node.add()
    mm.name = 'fc'
    mm.op_type = 'MatMul'
    mm.input[:] = ['data0', 'fc.weights.t']
    mm.output[:] = ['output']

    out = graph_proto.output.add()
    out.name = 'output'
    out.type.tensor_type.shape.dim.add().dim_value = m
    out.type.tensor_type.shape.dim.add().dim_value = n
    return model


class TestPerGroupDeployPass(unittest.TestCase):
    def setUp(self):
        self.k = 32
        self.n = 8
        self.group_size = 64
        # scale/offset follow the record layout [N, S]
        self.weight_scale = np.arange(1, self.n + 1, dtype=np.float32).reshape(
            self.n, 1
        )
        self.weight_offset = np.zeros((self.n, 1), dtype=np.int32)

    def _output_record(self):
        return {
            'quantization_strategy': 'PER_GROUP',
            'group_size': self.group_size,
            'weight_compress_only': False,
            'data_scale': np.array([0.5], dtype=np.float32),
            'data_offset': np.array([0], dtype=np.int32),
            'weight_scale': self.weight_scale,
            'weight_offset': self.weight_offset,
        }

    def _weight_record(self):
        return {
            'quantization_strategy': 'PER_GROUP',
            'group_size': self.group_size,
            'weight_compress_only': True,
            'weight_scale': self.weight_scale,
            'weight_offset': self.weight_offset,
        }

    def test_decompose_per_group_gemm(self):
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._output_record()}
        node = graph.get_node_by_name('fc')
        pass_ = DecomposeGemmPerGroupPass(records)
        self.assertTrue(pass_.match_pattern(node))
        pass_.do_pass(graph, node)
        self.assertEqual(graph.get_node_by_name('fc').type, 'MatMul')
        self.assertEqual(graph.get_node_by_name('fc.add').type, 'Add')

    def test_decompose_per_group_gemm_empty_bias_input(self):
        # Gemm with the optional bias input omitted (empty string). Must not be
        # treated as having a bias and must not crash on get_producer(2).
        graph = Graph(_build_gemm_model(self.k, self.n, with_bias=False))
        records = {'fc': self._output_record()}
        node = graph.get_node_by_name('fc')
        pass_ = DecomposeGemmPerGroupPass(records)
        self.assertTrue(pass_.match_pattern(node))
        pass_.do_pass(graph, node)
        matmul = graph.get_node_by_name('fc')
        self.assertEqual(matmul.type, 'MatMul')
        # No bias Add => the original output is produced directly by MatMul.
        self.assertEqual(matmul.get_output_anchor(0).name, 'output')

    def test_a16w4_not_decomposed(self):
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._weight_record()}
        self.assertFalse(
            DecomposeGemmPerGroupPass(records).match_pattern(
                graph.get_node_by_name('fc')
            )
        )

    def test_per_group_output_dequant(self):
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._output_record()}
        node = graph.get_node_by_name('fc')
        DecomposeGemmPerGroupPass(records).do_pass(graph, node)
        matmul = graph.get_node_by_name('fc')
        dequant_pass = InsertDequantPass(records)
        self.assertTrue(dequant_pass.match_pattern(matmul))
        dequant_pass.do_pass(graph, matmul)

        dequant = graph.get_node_by_name('fc.dequant')
        self.assertEqual(dequant.type, 'AscendDequantV2')
        param_node = graph.get_node_by_name('fc.dequant.param')
        helper = TensorProtoHelper(param_node.proto, param_node.model_path)
        param = helper.get_data()
        self.assertEqual(list(param.shape), [1, self.n])
        expected = (self.weight_scale * 0.5).transpose(1, 0)
        np.testing.assert_allclose(param.reshape(expected.shape), expected, rtol=1e-6)
        # dequant must run before the float bias Add
        add_node = graph.get_node_by_name('fc.add')
        producer, _ = add_node.get_producer(0)
        self.assertEqual(producer.type, 'AscendDequantV2')

        SetMatMulGroupSizePass(records).do_pass(graph, graph.get_node_by_name('fc'))
        self.assertEqual(
            AttributeProtoHelper(graph.get_node_by_name('fc').proto).get_attr_value(
                'group_size'
            ),
            self.group_size,
        )
        RenamePerGroupDequantPass().do_pass(graph, graph.get_node_by_name('fc.dequant'))
        self.assertEqual(graph.get_node_by_name('fc.dequant').type, 'AscendDequant')

    def test_per_group_dequant_per_channel_data_scale(self):
        graph = Graph(_build_gemm_model(self.k, self.n))
        record = self._output_record()
        per_channel = np.arange(1, self.n + 1, dtype=np.float32)
        record['data_scale'] = per_channel  # [N] per-channel activation scale
        records = {'fc': record}
        node = graph.get_node_by_name('fc')
        DecomposeGemmPerGroupPass(records).do_pass(graph, node)
        InsertDequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))
        param_node = graph.get_node_by_name('fc.dequant.param')
        param = TensorProtoHelper(param_node.proto, param_node.model_path).get_data()
        expected = (self.weight_scale * per_channel.reshape(self.n, 1)).transpose(1, 0)
        self.assertEqual(list(np.asarray(param).shape), list(expected.shape))
        np.testing.assert_allclose(
            np.asarray(param).reshape(expected.shape), expected, rtol=1e-6
        )

    def test_update_fakequant_dequant_param(self):
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._output_record()}
        node = graph.get_node_by_name('fc')
        DecomposeGemmPerGroupPass(records).do_pass(graph, node)
        InsertDequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))
        UpdatePerGroupDequantParamPass(records).do_pass(
            graph, graph.get_node_by_name('fc.dequant')
        )
        param_node = graph.get_node_by_name('fc.dequant.param')
        param = TensorProtoHelper(param_node.proto, param_node.model_path).get_data()
        np.testing.assert_allclose(
            np.asarray(param).reshape(-1), records['fc']['data_scale'], rtol=1e-6
        )

    def test_a8w4_weight_fakequant(self):
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._output_record()}
        weight_node = graph.get_node_by_name('fc.weights')
        codes = np.zeros((self.k, self.n), np.int8)
        codes[:, :] = 2
        TensorProtoHelper(weight_node.proto, weight_node.model_path).clear_data()
        TensorProtoHelper(weight_node.proto, weight_node.model_path).set_data(
            codes.reshape(-1), 'INT8', dims=[self.k, self.n]
        )
        WeightFakequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))
        weight = TensorProtoHelper(weight_node.proto, weight_node.model_path).get_data()
        expected = codes.astype(np.float32).reshape(
            self.k, self.n
        ) * self.weight_scale.transpose(1, 0)
        np.testing.assert_allclose(
            np.asarray(weight).reshape(self.k, self.n), expected, rtol=1e-6
        )

    def test_a16w4_weight_fakequant_dequantizes(self):
        # A16W4 fakequant now writes back the dequantized float weight
        # (q - offset) * scale so the fakequant model has no custom op and can
        # run on a plain ONNX Runtime.
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._weight_record()}
        weight_node = graph.get_node_by_name('fc.weights')
        codes = np.zeros((self.k, self.n), np.int8)
        codes[:, :] = -3
        TensorProtoHelper(weight_node.proto, weight_node.model_path).clear_data()
        TensorProtoHelper(weight_node.proto, weight_node.model_path).set_data(
            codes.reshape(-1), 'INT8', dims=[self.k, self.n]
        )
        WeightFakequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))
        weight = TensorProtoHelper(weight_node.proto, weight_node.model_path).get_data()
        scale_per_channel = self.weight_scale[:, 0]  # [N]
        expected = codes.astype(np.float32) * scale_per_channel.reshape(1, self.n)
        np.testing.assert_allclose(
            np.asarray(weight).reshape(self.k, self.n),
            expected,
            rtol=1e-6,
        )

    def test_a16w4_fakequant_bypasses_anti_quant(self):
        # deploy path first inserts AscendAntiQuantV2 on the weight; the fakequant
        # pass must then dequantize the weight, remove the anti node and its
        # scale/offset initializers, and connect the float weight directly.
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._weight_record()}
        InsertDequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))
        self.assertEqual(
            graph.get_node_by_name('fc.anti_quant').type, 'AscendAntiQuantV2'
        )

        weight_node = graph.get_node_by_name('fc.weights')
        codes = np.full((self.k, self.n), -3, np.int8)
        TensorProtoHelper(weight_node.proto, weight_node.model_path).clear_data()
        TensorProtoHelper(weight_node.proto, weight_node.model_path).set_data(
            codes.reshape(-1), 'INT8', dims=[self.k, self.n]
        )

        WeightFakequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))

        for gone in ('fc.anti_quant', 'fc.anti_quant.scale', 'fc.anti_quant.offset'):
            with self.assertRaises(RuntimeError):
                graph.get_node_by_name(gone)
        producer, _ = graph.get_node_by_name('fc').get_producer(1)
        self.assertEqual(producer.type, 'initializer')
        weight = TensorProtoHelper(weight_node.proto, weight_node.model_path).get_data()
        scale_per_channel = self.weight_scale[:, 0]
        expected = codes.astype(np.float32) * scale_per_channel.reshape(1, self.n)
        np.testing.assert_allclose(
            np.asarray(weight).reshape(self.k, self.n), expected, rtol=1e-6
        )

    def test_a16w4_fakequant_after_transpose(self):
        # weight reached through Transpose: fakequant must follow the Transpose
        # to the [N,K] initializer, dequantize it, and remove the anti node while
        # keeping the Transpose so MatMul still receives [K,N].
        graph = Graph(_build_matmul_transpose_model(self.k, self.n))
        records = {'fc': self._weight_record()}
        InsertDequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))
        anti = graph.get_node_by_name('fc.anti_quant')
        producer, _ = anti.get_producer(0)
        self.assertEqual(producer.type, 'Transpose')

        weight_node = graph.get_node_by_name('fc.weights')
        codes = np.full((self.n, self.k), -3, np.int8)
        TensorProtoHelper(weight_node.proto, weight_node.model_path).clear_data()
        TensorProtoHelper(weight_node.proto, weight_node.model_path).set_data(
            codes.reshape(-1), 'INT8', dims=[self.n, self.k]
        )

        WeightFakequantPass(records).do_pass(graph, graph.get_node_by_name('fc'))

        with self.assertRaises(RuntimeError):
            graph.get_node_by_name('fc.anti_quant')
        matmul = graph.get_node_by_name('fc')
        wproducer, _ = matmul.get_producer(1)
        self.assertEqual(wproducer.type, 'Transpose')
        self.assertTrue(
            matmul.has_attr('with_weights_trans')
            and matmul.get_attr('with_weights_trans')
        )
        weight = TensorProtoHelper(weight_node.proto, weight_node.model_path).get_data()
        scale_per_channel = self.weight_scale[:, 0]
        expected = codes.astype(np.float32) * scale_per_channel.reshape(self.n, 1)
        np.testing.assert_allclose(
            np.asarray(weight).reshape(self.n, self.k), expected, rtol=1e-6
        )

    def test_a16w4_anti_quant(self):
        graph = Graph(_build_gemm_model(self.k, self.n))
        records = {'fc': self._weight_record()}
        node = graph.get_node_by_name('fc')
        dequant_pass = InsertDequantPass(records)
        self.assertTrue(dequant_pass.match_pattern(node))
        dequant_pass.do_pass(graph, node)

        anti = graph.get_node_by_name('fc.anti_quant')
        self.assertEqual(anti.type, 'AscendAntiQuantV2')
        self.assertEqual(
            AttributeProtoHelper(anti.proto).get_attr_value('group_size'),
            self.group_size,
        )
        scale_node, _ = anti.get_producer(1)
        offset_node, _ = anti.get_producer(2)
        scale = TensorProtoHelper(scale_node.proto, scale_node.model_path).get_data()
        offset = TensorProtoHelper(offset_node.proto, offset_node.model_path).get_data()
        self.assertEqual(list(scale.shape), [1, self.n])
        self.assertEqual(list(offset.shape), [1, self.n])

        ConvertAntiQuantOffsetForDeployPass().do_pass(graph, anti)
        converted = TensorProtoHelper(
            offset_node.proto, offset_node.model_path
        ).get_data()
        self.assertTrue(np.issubdtype(np.asarray(converted).dtype, np.floating))

    def test_module_fakequant_supports_per_group(self):
        from amct_pytorch.classic.graph_based.amct_pytorch.custom_op.fake_quant.fake_quantized_linear import (
            FakeQuantizedLinear,
        )

        class _Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(64, 8)

        model = _Model()
        record = {
            'quantization_strategy': 'PER_GROUP',
            'group_size': 64,
            'weight_compress_only': False,
            'data_scale': np.array([0.5], dtype=np.float32),
            'data_offset': np.array([0], dtype=np.int32),
            'weight_scale': np.ones((8, 1), dtype=np.float32),
            'weight_offset': np.zeros((8, 1), dtype=np.int32),
        }
        InsertFakequantLinearPass({'fc': record}, 8).do_pass(model, model.fc, 'fc')
        self.assertIsInstance(model.fc, FakeQuantizedLinear)
        self.assertTrue(model.fc.is_per_group)
        out = model.fc(torch.randn(3, 64))
        self.assertEqual(tuple(out.shape), (3, 8))

    def test_a16w4_anti_quant_after_transpose(self):
        # weight reaches MatMul through a Transpose; the anti-quant must be
        # inserted on the Transpose output ([K,N]) without corrupting the graph.
        graph = Graph(_build_matmul_transpose_model(self.k, self.n))
        records = {'fc': self._weight_record()}
        node = graph.get_node_by_name('fc')
        InsertDequantPass(records).do_pass(graph, node)
        anti = graph.get_node_by_name('fc.anti_quant')
        self.assertEqual(anti.type, 'AscendAntiQuantV2')
        producer, _ = anti.get_producer(0)
        self.assertEqual(producer.type, 'Transpose')
        wprod, _ = graph.get_node_by_name('fc').get_producer(1)
        self.assertEqual(wprod.type, 'AscendAntiQuantV2')

    def test_convert_anti_quant_offset_constant(self):
        # The A16W4 offset may be carried by a Constant node (NodeProto with the
        # tensor in its 'value' attribute), not an initializer. The pass must
        # rewrite it to float32 without confusing NodeProto with TensorProto.
        graph = Graph(_build_anti_quant_with_constant_offset(self.n))
        anti = graph.get_node_by_name('anti')
        ConvertAntiQuantOffsetForDeployPass().do_pass(graph, anti)
        const = graph.get_node_by_name('off_const')
        tensor = const.proto.attribute[0].t
        self.assertEqual(tensor.data_type, onnx_pb.TensorProto.FLOAT)
        values = TensorProtoHelper(tensor).get_data()
        np.testing.assert_allclose(np.asarray(values), [1, 2, 3, 4])


if __name__ == '__main__':
    unittest.main()
