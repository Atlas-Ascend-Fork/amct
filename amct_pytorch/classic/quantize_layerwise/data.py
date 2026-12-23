# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

import os

from amct_pytorch.classic.quantize_layerwise.config import LayerwiseConfigError

__all__ = ['load_calibration_samples']


def _load_local_dataset(dataset):
    try:
        from datasets import load_from_disk
    except ImportError as error:  # pragma: no cover - environment dependent
        raise LayerwiseConfigError(
            'calibrating from a local dataset needs the "datasets" package: {}'.format(
                error
            )
        ) from error
    return load_from_disk(dataset)


def load_calibration_samples(layerwise_config, tokenizer, seed=None):
    """Return ``num_samples`` tokenized calibration tensors of ``seq_len`` tokens."""
    if seed is None:
        seed = layerwise_config.seed
    from amct_pytorch.common.datasets.preproc import get_pileval, pileval_awq

    dataset = layerwise_config.dataset
    if dataset is None:
        return get_pileval(
            tokenizer,
            layerwise_config.num_samples,
            seq_len=layerwise_config.seq_len,
            seed=seed,
        )

    if not isinstance(dataset, str) or not dataset.strip():
        raise LayerwiseConfigError(
            'config.dataset must be None or a dataset directory path, got {!r}.'.format(
                dataset
            )
        )
    if not os.path.isdir(dataset):
        raise LayerwiseConfigError(
            "config.dataset '{}' is not an existing directory; save the dataset "
            'with Dataset.save_to_disk() first.'.format(dataset)
        )
    return pileval_awq(
        _load_local_dataset(dataset),
        tokenizer,
        layerwise_config.num_samples,
        layerwise_config.seq_len,
        seed=seed,
    )
