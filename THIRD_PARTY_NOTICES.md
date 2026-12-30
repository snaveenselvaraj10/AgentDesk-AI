# Third-party acknowledgments

AgentDesk AI uses the following software and model. Their respective rights holders retain their rights. The [project copyright notice](LICENSE) does not replace or restrict any upstream license.

| Component | License |
| --- | --- |
| Google Agent Development Kit (`google-adk`) and Google Gen AI SDK (`google-genai`) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Streamlit and ChromaDB | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| OpenTelemetry API, SDK and Semantic Conventions | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Sentence Transformers and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Model Context Protocol Python SDK (`mcp`) | [MIT](https://opensource.org/license/mit) |
| LangChain Core, Community and Text Splitters | [MIT](https://opensource.org/license/mit) |
| python-dotenv and HTTPX | [BSD 3-Clause](https://opensource.org/license/bsd-3-clause) |
| PyTorch CPU distribution | [PyTorch license and component notices](https://github.com/pytorch/pytorch/blob/main/LICENSE). The installed wheel includes additional license files for bundled components. |

The Sentence Transformers notice credits the UKP Lab at Technische Universität Darmstadt (2019–2025) and Hugging Face, Inc. (2025–present).

## Redistribution

The repository references dependencies in [requirements.txt](requirements.txt). It does not bundle the installed Python environment or model weights. This summary covers the listed components and does not replace their license texts.

If distributing a build with third-party components, check the exact versions supplied, including transitive dependencies, bundled assets and model files. Preserve upstream license texts, copyright notices and disclaimers.

- **Apache 2.0** — Include the license, mark modified files and reproduce applicable attribution notices from upstream `NOTICE` files.
- **MIT** — Include the copyright and permission notices with copies or substantial portions.
- **BSD 3-Clause** — Retain the copyright notice, conditions and disclaimer in source distributions. Reproduce them in documentation or other materials for binary distributions. Observe the restriction on endorsement.
- **PyTorch** — Retain the wheel’s component-specific notices and follow each applicable license. The top-level license alone does not describe every bundled component.

Use `python -m pip show -f PACKAGE_NAME` to locate installed package files. Check the upstream release for any notices absent from the installed package.
