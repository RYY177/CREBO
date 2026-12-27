# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Prepare modality placeholders for environment-driven agent rollouts.
"""

import os
import datasets

from verl.utils.hdfs_io import copy, makedirs
import argparse


def make_text_placeholders(split, size):
    """Text environments supply observations and rewards, not Geometry3k.

    Keep the legacy parquet schema, including its unused ``answer`` column,
    while creating the modality, split and row indices entirely offline.
    """
    if size < 0:
        raise ValueError('placeholder dataset size must be nonnegative')
    features = datasets.Features({
        'answer': datasets.Value('string'),
        'data_source': datasets.Value('string'),
        'prompt': [{'role': datasets.Value('string'), 'content': datasets.Value('string')}],
        'ability': datasets.Value('string'),
        'extra_info': {'split': datasets.Value('string'), 'index': datasets.Value('int64')},
    })
    return datasets.Dataset.from_dict({
        'answer': [''] * size,
        'data_source': ['text'] * size,
        'prompt': [[{'role': 'user', 'content': ''}] for _ in range(size)],
        'ability': ['agent'] * size,
        'extra_info': [{'split': split, 'index': idx} for idx in range(size)],
    }, features=features)


def prepare_datasets(mode, train_data_size, val_data_size):
    if mode == 'text':
        return (make_text_placeholders('train', train_data_size),
                make_text_placeholders('test', val_data_size))

    # Preserve the existing visual placeholder preparation, including images.
    data_source = 'hiyouga/geometry3k'
    """
    **NOTE**: This is a frequently asked question.
    We do NOT use the data in 'hiyouga/geometry3k', instead we only use it to indicate the modality and the data size.
    See details: https://github.com/langfengQ/verl-agent?tab=readme-ov-file#2-data-preparation
    """

    dataset = datasets.load_dataset(data_source)

    train_dataset = dataset['train'].select(range(train_data_size))
    test_dataset = dataset['test'].select(range(val_data_size))

    instruction_following = {
        "visual": "<image>",
        "text": "",
        }

    # add a row to each data item that represents a unique id
    def make_map_fn(split):

        def process_fn(example, idx):
            problem = example.pop('problem')
            prompt = instruction_following[mode]
            # answer = example.pop('answer')
            images = example.pop('images')

            if mode == 'visual':
                data = {
                    "data_source": mode,
                    "prompt": [{
                        "role": "user",
                        "content": prompt,
                    }],
                    "images": images,
                    "ability": "agent",
                    "extra_info": {
                        'split': split,
                        'index': idx,
                    }
                }
            else:
                data = {
                    "data_source": mode,
                    "prompt": [{
                        "role": "user",
                        "content": prompt,
                    }],
                    "ability": "agent",
                    "extra_info": {
                        'split': split,
                        'index': idx,
                    }
                }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True, num_proc=8)
    test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True, num_proc=8)
    return train_dataset, test_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default='visual', choices=['visual', 'text'])
    parser.add_argument('--local_dir', default='~/data/verl-agent/')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--train_data_size', default=256, type=int)
    parser.add_argument('--val_data_size', default=256, type=int)

    args = parser.parse_args()
    print(f"processing data for mode: {args.mode}")
    train_dataset, test_dataset = prepare_datasets(args.mode, args.train_data_size, args.val_data_size)

    local_dir = os.path.join(args.local_dir, args.mode)
    hdfs_dir = args.hdfs_dir

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)


if __name__ == '__main__':
    main()
