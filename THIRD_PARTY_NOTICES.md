# Third-party notices

The code of this repository is MIT licensed (LICENSE). The samples under `data/samples/` and the benchmarks under `vendor/` belong to their authors and keep their licenses, listed here and beside each file in its folder's `manifest.json`.

## Vendored code and data

- `vendor/tau2-bench/`: τ²-bench by Sierra Research, MIT license, at commit 768f3d8fe8528b4f32a5096f9ed008ae50f48ead, https://github.com/sierra-research/tau2-bench (chapters 5, 11 and 27).
- `vendor/m3tooleval/`: the M3ToolEval tasks from CodeAct by Xingyao Wang and others, MIT license, https://github.com/xingyaoww/code-act (chapter 7).

## Samples, by chapter

- **ch01, BANKING77**: CC BY 4.0 (PolyAI-LDN/task-specific-datasets LICENSE). Sources: https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master.
- **ch02, CORD v2**: CC BY 4.0. Sources: https://datasets-server.huggingface.co/cached-assets/naver-clova-ix/cord-v2, https://huggingface.co/datasets/naver-clova-ix/cord-v2.
- **ch03, CUAD**: CC BY 4.0. Sources: https://huggingface.co/datasets/umarbutler/better-cuad, https://raw.githubusercontent.com/TheAtticusProject/cuad/main.
- **ch04, HelpSteer3**: CC BY 4.0. Sources: https://huggingface.co/datasets/nvidia/HelpSteer3.
- **ch06, BIRD Mini-Dev**: CC BY-SA 4.0. Sources: https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip, https://huggingface.co/datasets/birdsql/bird_mini_dev.
- **ch07, M3ToolEval from CodeAct**: MIT. Sources: https://github.com/xingyaoww/code-act/tree.
- **ch08, the Berkeley Function Calling Leaderboard (Gorilla)**: Apache-2.0. Sources: https://raw.githubusercontent.com/ShishirPatil/gorilla/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000.
- **ch09, TravelPlanner**: CC BY 4.0. Sources: https://huggingface.co/datasets/osunlp/TravelPlanner.
- **ch10, OptiGuide's what-if questions**: MIT. Sources: https://raw.githubusercontent.com/microsoft/OptiGuide/3da334a48c68af9f82035d6dece9e952a46626a9.
- **ch12, IFEval**: Apache-2.0. Sources: https://raw.githubusercontent.com/google-research/google-research/master.
- **ch13, HumanEvalPack and HumanEval+**: Apache-2.0; MIT. Sources: https://huggingface.co/datasets/bigcode/humanevalpack, https://huggingface.co/datasets/evalplus/humanevalplus.
- **ch14, boltons**: BSD (see LICENSE in the archive); BSD-3-Clause. Sources: https://files.pythonhosted.org/packages/source/b.
- **ch15, bottle**: MIT; see the package. Sources: https://codeload.github.com/bottlepy/bottle/tar.gz, https://files.pythonhosted.org/packages/3b/e7, https://files.pythonhosted.org/packages/6d/a0.
- **ch16, more-itertools, its issues and pull requests**: GitHub public API data; the texts belong to their authors; MIT; MIT (code); issue texts belong to their authors. Sources: https://api.github.com/repos/more-itertools/more-itertools, https://github.com/more-itertools/more-itertools.
- **ch17, ObliQA**: Apache-2.0 (dataset card on Hugging Face, RegNLP/ObliQA). Sources: https://raw.githubusercontent.com/RegNLP/ObliQADataset/main.
- **ch18, 2WikiMultiHopQA**: Apache-2.0 (the original repository, Alab-NII/2wikimultihop). Sources: https://huggingface.co/datasets/framolfese/2WikiMultihopQA.
- **ch19, English Wikipedia and Wikidata**: CC BY-SA 4.0; CC0-1.0. Sources: https://en.wikipedia.org/w/api.php, https://query.wikidata.org/sparql.
- **ch20, ACI-Bench**: CC BY 4.0; CC BY 4.0 (data, per the README). Sources: https://raw.githubusercontent.com/wyim/aci-bench/main.
- **ch21, ABCD**: MIT. Sources: https://github.com/asappresearch/abcd, https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97.
- **ch22, MathDial**: CC BY 4.0. Sources: https://huggingface.co/datasets/eth-nlped/mathdial.
- **ch23, CaSiNo**: CC BY 4.0. Sources: https://huggingface.co/datasets/kchawla123/casino.
- **ch24, LongMemEval**: MIT. Sources: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned.
- **ch25, CodiEsp**: CC BY 4.0. Sources: https://zenodo.org/api/records/3837305.
- **ch26, InjecAgent**: MIT. Sources: https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/f19c9f2c79a41046eb13c03c51a24c567a8ffa07.
- **ch28, Aegis 2.0**: CC BY 4.0. Sources: https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0.
- **ch29, RCAEval**: MIT; MIT (dataset card). Sources: https://huggingface.co/datasets/phamquiluan/RCAEval.
- **ch30, CISA's Known Exploited Vulnerabilities catalog, NVD and endoflife.date**: CC0 1.0; CC0 1.0 / MIT / public domain; MIT; public domain (NVD); This product uses the NVD API but is not endorsed or certified by the NVD.. Sources: https://endoflife.date/api/v1/products, https://github.com/cisagov/kev-data/commits, https://services.nvd.nist.gov/rest/json/cves.

## Notices the sources ask for

- **NVD (chapter 30):** This product uses the NVD API but is not endorsed or certified by the NVD.
- **OptiGuide (chapter 10):** its README forbids training on the repository's data; this course only evaluates with it.
- **GitHub issue and pull request texts (chapter 16):** they belong to their authors and are kept as the public API returned them.
- **more-itertools (chapter 16):** `data/samples/ch16/more-itertools.bundle` holds the project's git history, MIT license, https://github.com/more-itertools/more-itertools.
