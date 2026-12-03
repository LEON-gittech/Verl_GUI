# Copyright 2025 Verl-GUI / BEPA Authors (MIT License; see LICENSE)
# Built upon veRL (https://github.com/volcengine/verl) and EasyR1 (https://github.com/hiyouga/EasyR1) (Apache-2.0).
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

from setuptools import find_packages, setup


def get_requires() -> list[str]:
    with open("requirements.txt", encoding="utf-8") as f:
        file_content = f.read()
        lines = [
            line.strip()
            for line in file_content.strip().split("\n")
            if line.strip() and not line.strip().startswith("#")
        ]
        return lines


extra_require = {
    "dev": ["pre-commit", "ruff", "pytest"],
}


def main():
    setup(
        name="verl-gui",
        version="0.1.0",
        description="Verl-GUI & BEPA: Distributed RL Framework for Vision-Language GUI Agents",
        long_description=open("README.md", encoding="utf-8").read(),
        long_description_content_type="text/markdown",
        author="Zezhou Wang et al.",
        license="MIT",
        url="https://github.com/LEON-gittech/Verl_GUI",
        package_dir={"": "."},
        packages=find_packages(where=".", include=["verl*", "azcopy_wrapper*"]),
        python_requires=">=3.9.0",
        install_requires=get_requires(),
        extras_require=extra_require,
    )


if __name__ == "__main__":
    main()
