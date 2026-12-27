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

# setup.py is the fallback installation script when pyproject.toml does not work
import os
from pathlib import Path

from setuptools import find_namespace_packages, setup

version_folder = os.path.dirname(os.path.join(os.path.abspath(__file__)))

with open(os.path.join(version_folder, "verl/version/version")) as f:
    __version__ = f.read().strip()

install_requires = [
    "accelerate",
    "codetiming",
    "datasets==5.0.0",
    "dill",
    "hydra-core",
    "numpy",
    "pandas",
    "peft",
    "pyarrow>=19.0.0",
    "pybind11",
    "pylatexenc",
    "ray[default]>=2.41.0,<=2.50.0",
    "torchdata",
    "tensordict>=0.8.0,<=0.10.0,!=0.9.0",
    "transformers<=4.57.3",
    "wandb",
    "packaging>=20.0",
    "qwen-vl-utils",
    "networkx",
    "matplotlib",
]

# Install one environment extra per virtual environment. The text simulators
# and their corresponding rollout stacks use different dependency versions.
extras_require = {
    "alfworld": [
        "vllm==0.11.0", "transformers==4.57.3", "peft==0.19.1",
        "alfworld==0.4.2", "textworld==1.7.0", "gymnasium==0.29.1", "gym==0.26.2",
    ],
    "webshop": [
        "vllm==0.8.2", "transformers==4.51.1", "peft==0.17.0",
        "numpy==1.26.4", "gym==0.24.0", "pyserini==0.17.0",
        "beautifulsoup4==4.11.1", "cleantext==1.1.4", "Flask==2.1.2",
        "Werkzeug==2.1.0", "rank-bm25==0.2.2", "selenium==4.2.0",
        "spacy==3.7.5", "thefuzz==0.19.0", "gdown",
    ],
}

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="verl",
    version=__version__,
    package_dir={"": "."},
    packages=find_namespace_packages(include=["verl", "verl.*", "recipe", "recipe.*",
                                            "agent_system", "agent_system.*",
                                            "examples", "examples.data_preprocess"]),
    url="https://github.com/volcengine/verl",
    license="Apache 2.0",
    author="Bytedance - Seed - MLSys",
    author_email="zhangchi.usc1992@bytedance.com, gmsheng@connect.hku.hk",
    description="verl: Volcano Engine Reinforcement Learning for LLM",
    install_requires=install_requires,
    extras_require=extras_require,
    package_data={
        "": ["version/*", "*.yaml", "*.html", "*.css", "*.pddl", "*.twl2",
             "LICENSE", "LICENSE.md", "rewards.json", "no-image-available.png"],
        "verl": ["trainer/config/*.yaml"],
        "agent_system.environments.env_package.webshop.webshop": [
            "*.sh", "requirements*.txt", "search_engine/*.sh",
        ],
    },
    include_package_data=True,
    long_description=long_description,
    long_description_content_type="text/markdown",
)
