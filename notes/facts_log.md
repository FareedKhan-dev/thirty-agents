# Facts log

Every outside fact the notebook uses, with where it was read and when (UTC dates). Production facts from the plan's evidence tables are re-read on their pages in each chapter's Stage 0 and added here with the URL and the quote before use.

## Claude API (read Nov 30 2026 in the bundled Claude API reference, `shared/models.md`, `model-migration.md`, `tool-use-concepts.md`, `managed-agents-multiagent.md`, `managed-agents-core.md`)

### Prices and limits

| Model | Price | Other facts |
|---|---|---|
| Claude Haiku 5.5 | $0.10 / $0.50 per MTok when the prompt is 100K tokens or fewer, $0.50 / $2.50 above | 1M context, 128K max output |
| Claude Sonnet 5.5 | $2 / $10, cache reads $0.10 | `thinking: {type: "disabled"}` returns a 400; send `between_tools` at effort high or below |
| Claude Opus 5.5 | $4 / $20, cache reads $0.20 | thinking cannot be disabled; effort default medium |
| Claude Opus 4.8 | $5 / $25 ("Opus 4.8's pricing") | 1M context at standard pricing |

### Claude Haiku 5.5 behaviour

- Adaptive thinking is on by default and effort defaults to `medium`. `{type: "disabled"}` is accepted at effort `high` or below.
- With thinking off and JSON output, "the model can skip a tool call it needs".
- Thinking text is omitted by default.
- Sampling parameters and prefill return a 400.
- A newer tokenizer counts the same text as about 30% more tokens.
- Threshold and on-demand compaction are supported: "New on Claude Haiku 5.5: ... threshold and on-demand compaction, programmatic tool calling, tool search". The compaction trigger defaults to 150K and has a minimum of 50,000.
- History editing: a thinking block sent back after a change to `system`, `tools` or earlier `messages` returns a 400. This is enforced by default for accounts created on or after Aug 31 2026.

### Advisor tool

- For an executor `claude-haiku-5-5`, valid advisors include `claude-opus-5-5`, `claude-opus-4-8`, `claude-opus-4-7`, `claude-sonnet-5-5`, `claude-sonnet-5` and `claude-haiku-5-5`.
- Payloads: `advisor_result` (plain text) comes "e.g. Opus 4.8". `advisor_redacted_result` (encrypted) comes from Opus 5.5, Opus 5, Fable, Mythos, Sonnet 5.5 and Haiku 5.5.

### Managed Agents

- At most 25 child threads per session, idle ones included. A dynamic workflow's threads are exempt.
- "Tasks with more pieces than a session's 25 child threads can hold at once always call for one."
- List cost is model tokens, plus web searches at $10 per 1,000, plus session running time at $0.08 per hour.

### Usage reporting

- `usage.output_tokens_details.thinking_tokens` meters thinking.
- Server-side steps are itemized under `usage.iterations`; sum the iterations.

## Probe, Nov 30 2026 (`scripts/probe_basic.py`, `runs/probes/probe_basic.json`)

- **Both keys work:** Claude Haiku 5.5 and Qwen3.8-27B each answered the probe question correctly ("8").
- **Haiku 5.5 thinking on an easy question:** 3 output tokens and 0 thinking tokens at effort low with thinking disabled, low adaptive, and medium adaptive. Harder prompts are measured per role in each pilot.
- **The usage dict carries:** `cache_creation`, `cache_creation_input_tokens`, `cache_read_input_tokens`, `inference_geo`, `input_tokens`, `output_tokens`, `output_tokens_details`, `service_tier`, `speed`.
- **count_tokens for the same question:** 49, equal to the input tokens billed in the adaptive calls. The call is recorded at no charge.
- **Qwen:** 0.2 credits for the call, as listed.

## Chapter 1 (intent router)

- **Read on its page, Nov 30 2026:** https://arxiv.org/abs/2410.01627, "Intent Detection in the Age of LLMs".
  - Authors: Gaurav Arora, Shreya Jain, Srujana Merugu.
  - Comments field: "Accepted at EMNLP 2024 Industry Track".
  - Abstract: a hybrid system with an "uncertainty based routing strategy" reaches "within 2% of native LLM accuracy with 50% less latency".
- **Read on its page, Nov 30 2026:** https://www.venturebeat.com/ai/wells-fargos-ai-assistant-just-crossed-245-million-interactions-with-zero-humans-in-the-loop-and-zero-pii-to-the-llm (Matt Marshall, April 8, 2025).
  - The bare `venturebeat.com` host failed DNS; the `www` host loaded.
  - Volume: "handled 245.4 million interactions in 2024", "from 21.3 million interactions in 2023 to more than 245 million in 2024", and "over 336 million cumulative interactions since launch".
  - The LLM's role: "Only then is a call made to Google's Flash 2.0 model to extract the user's intent and relevant entities." Wells Fargo CIO Chintan Mehta: "The only thing the model does, he explained, is determine the intent and entity based on the phrase a user submits."
  - PII: the text is "scrubbed and tokenized by Wells Fargo's internal systems", including "a small language model (SLM) for personally identifiable information (PII) detection", and "No sensitive data ever reaches the model."
  - Mehta: "We're the filters in front and behind." The bank's APIs: "none of them pass through the LLM."

## Chapter 5 (customer service agent with rules in code)

- **Read Nov 30 2026: https://openai.com/index/klarna** (OpenAI's write-up of Klarna's figures; Klarna's own press page refused the fetch with HTTP 403; no date on the page).
  - "Within the first month of being live:" ... "The AI assistant has had 2.3 million conversations, two-thirds of Klarna's customer service chats".
  - "Customers now resolve their errands in less than 2 mins compared to 11 mins previously".
- **Read Nov 30 2026: https://trailhead.salesforce.com/content/learn/modules/agent-script-basics/route-and-gate-conversations-with-agent-script**
  - "When the condition of an available when clause is false, the tool disappears entirely from what the LLM can read."
  - "The LLM can't pick it, and most importantly—a persuasive customer can't talk the LLM into using it either."
  - "Prompt instructions are guidance the LLM usually follows. An available when clause is a hard gate it can't cross."
  - NOT on the page: that the condition is re-checked every turn, so the notebook does not claim it.
- **Read Nov 30 2026: https://sierra.ai/customers/weightwatchers**
  - Stat box: "Resolution rate with Sierra" "~70%", and "CSAT" "4.6".
  - Body: "With Sierra, WeightWatchers AI agent was able to contain nearly 70% of all cases within the first week".
  - Body: containment is "the rate at which a chatbot can address queries and issues without the need for human intervention."

## Chapter 2 (prompt chain with gates)

- **Read Nov 30 2026: https://www.uber.com/blog/advancing-invoice-document-processing-using-genai/** ("April 17, 2025"; by Rohit Subudhi, Rakesh Vagvala and Sushil Kumar Jain Devichand).
  - "It has an impressive overall accuracy rate of 90%."
  - "We've seen a 2x reduction in manual invoicing."
  - "The solution reduced the average handling time of invoice processing by 70%."
  - "They have also resulted in a 25-30% cost saving compared to the manual process."
  - Human review: "Includes HITL validation for critical reviews and corrections." and "It validates the information, enriches the extracted data, and makes it ready for human review."
  - Secondary coverage (InfoQ) words the 90% as an improvement; the page itself says "overall accuracy rate of 90%", which is what the notebook quotes.
- **Read Nov 30 2026: https://www.uberfreight.com/en-US/blog/from-paper-to-payment-how-ai-is-automating-uber-freights-core-payment** (datePublished 2026-03-10 in the page's metadata). The page reader's network could not resolve the host; the page was read from the laptop instead (HTTP 200).
  - "Validate against truth: Compare the extracted data against the guaranteed shipment data in our system."
  - ">99% extraction accuracy DocAI extracts critical data (PO#, Delivery Time, Signatures) with near-perfect precision."
  - "50% reduction in disputes AI catches billing errors before the invoice is generated, cutting downstream disputes in half."
- **CORD v2:** https://huggingface.co/datasets/naver-clova-ix/cord-v2, card `license: cc-by-4.0`. Park and others, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing" (2019).

## Chapter 30 (scheduled watch agent)

- **KEV:** CISA's feed (https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json) and its mirror https://github.com/cisagov/kev-data (branch `develop`). The mirror's LICENSE: "The KEV database is distributed under the Creative Commons 0 1.0 License."
- **endoflife.date:** https://github.com/endoflife-date/endoflife.date, LICENSE "Copyright 2020 endoflife.date contributors" (MIT). Product descriptions taken from Wikipedia are not used.
- **NVD:** the CVE API 2.0 with `hasKev` and `kevStartDate`/`kevEndDate` (at most 120 days per query). Its notice: "This product uses the NVD API but is not endorsed or certified by the NVD." The notebook prints it.
- **Still to read before the chapter 30 section is written:** Qualys Agent Sophia and Microsoft's Threat Intelligence Briefing Agent, on their own pages.

## Chapter 3 (parallel sectioning over a playbook)

**Harvey, "Rebuilding playbook review as a multi-agent system"**, by Maharshi Patel, Pablo Felgueres and Zach Huang, Sep 2 2026, https://www.harvey.ai/blog/rebuilding-playbook-review-as-a-multi-agent-system (read Nov 30 2026). Quotes:
- "It spawns a team of subagents to review each playbook rule, running up to dozens in parallel."
- "collisions of two rules touching the same text are escalated for the lead agent to resolve"
- The results table: "Risk classification | 59% | 77% | +18%", "Redline rubric | 53% | 87% | +34%", "Average latency (minutes) | 2.6 | 3.8 | +47%".
- Measurement: "we set up an evaluation framework that uses LLM judges to score against these rubrics", and "We then used a committee of three frontier models to score independently and aggregate the votes."
- The earlier design was already one call per rule: "Every rule was evaluated independently, so two rules could propose contradictory edits to the same sentence".
- The comparison table rates a "Single agent reviewer" as "Excellent" in quality and "Unacceptable" in latency, and the "Orchestrator agent with subagents" as "Excellent", "Good" and "High" (quality, latency, complexity). "Often the best way to improve on latency is to find ways to parallelize work."
- Caching: "However, each rule reviews much of the same underlying document." "We used that fact to redesign our prompts to optimize for prefix cache hits." "That helped reduce model cost by a significant amount and improved latency."
- What this means for the chapter: Harvey's gain came with agents that draft redlines and a lead agent that settles conflicts, against a fixed pipeline of independent calls. Its own table rates a single agent's quality as excellent and splits the work for latency. The page does not compare one call for the whole playbook against one call per rule on detection alone, which is what chapter 3 measures.

**CUAD**, Hendrycks, Burns, Chen and Ball, "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review", arXiv 2103.06268 (abstract read Nov 30 2026 through the arXiv API): "CUAD was created with dozens of legal experts from The Atticus Project and consists of over 13,000 annotations." "The task is to highlight salient portions of a contract that are important for a human to review."
- The copy we read, `umarbutler/better-cuad` on Hugging Face, has `license: cc-by-4.0` on its card and "preserves the Contract Understanding Atticus Dataset (CUAD)", with each contract's full text and annotations joined in one row.
- Counted by our own code: 510 contracts; 41 categories in CUAD's `category_descriptions.csv`, 31 of them answered yes or no.

## Chapter 4 (judge panel)

**Elsevier, "LLMs as a jury: bringing quality to quantity in GenAI-aided R&D"**, by Ann-Marie Roche, July 18 2025, https://www.elsevier.com/connect/llms-as-a-jury-bringing-quality-to-quantity-in-genai-aided-r-and-d (read Nov 30 2026). Quotes:
- "The new system has reduced the workload of human subject matter experts by over 80% for search evaluations"
- "The jury system asks both models to rate responses on accuracy, relevance and other factors using a 1-5 scale."
- "When both models agree, they accept the rating." "When they disagree or face complex questions, a human steps in to make the final decision". "There is also human spot-checking on the agreed cases."
- "LLMs work similarly: two models agreeing on an evaluation are more reliable than one."
- The cost before: "In early 2024, Elsevier wanted to compare four generative AI models". "It required 45 subject matter experts working for four weeks."
- Where: "We implemented it for Reaxys R&D search, then moved to Embase, using it for the deep pre-launch evaluation of Embase AI."
- The page gives no agreement rate between the jury and the experts, and says nothing about position bias or self-preference.

**HelpSteer3**, Wang and others, 2025, arXiv 2505.11475; the card at https://huggingface.co/datasets/nvidia/HelpSteer3 (read Nov 30 2026): "HelpSteer3 is an open-source dataset (CC-BY-4.0)". The preference score is an "Integer from -3 to 3", from "-3: Response 1 is much better than Response 2" through "0: Response 1 is about the same as Response 2" to "3: Response 2 is much better than Response 1"; 2 and -2 read "better", 1 and -1 "slightly better". Each annotator's score comes with a written "reasoning".

## Chapter 28 (policy-as-input guardrail)

**OpenAI, "Introducing gpt-oss-safeguard"**, October 29 2025, https://openai.com/index/introducing-gpt-oss-safeguard/ (read Nov 30 2026). Quotes:
- "the policy is provided during inference, rather than being trained into the model"; the models "use reasoning to directly interpret a developer-provided policy at inference time".
- When it helps: "The potential harm is emerging or evolving, and policies need to adapt quickly." "Developers don’t have enough samples to train a high-quality classifier for each risk on their platform." The usual way infers "a decision boundary from a large number of labeled examples", and "updating or changing the policy requires re-training the classifier."
- In production: "Safety Reasoner enables us to dynamically update our safety policies in production", "in less time than it would take to retrain a classifier." "Safety Reasoner has become a core component of our safety stack." "the fraction of total compute devoted to safety reasoning has ranged as high as 16%."
- Partners: "We’ve iterated on gpt-oss-safeguard with trust and safety specialists at SafetyKit, ROOST, Tomoro, and Discord".
- Limits: "classifiers trained on tens of thousands of high-quality labeled samples can still perform better" "at classifying content than gpt-oss-safeguard does when reasoning directly from the policy." "gpt-oss-safeguard can be time and compute-intensive, which makes it challenging to scale across all platform content." "Traditional classifiers can have high performance, with low latency and operating cost."
- No accuracy numbers on the page, only comparisons.

**Aegis 2.0 (Nemotron Content Safety Dataset V2)**, NVIDIA, https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (card read Nov 30 2026): `license: cc-by-4.0`; "`33,416` annotated interactions between humans and LLMs, split into `30,007` training samples, `1,445` va..." (cut in our read); "prompt: the first user turn. This will say "REDACTED" if an ID exists in the `reconstruction_id_if_redacted` column"; "response: the first assistant turn. `null` if prompt-only example."; "prompt_label_source: always `human` annotated"; "violated_categories: comma-separated list of categories in order of frequency of annotations." The taxonomy lists two non-unsafe categories (Safe, Needs Caution), 12 core unsafe categories and 9 fine-grained ones. Files: train.json 22,705,956 bytes, test.json 1,731,373 bytes.

## Chapter 6 (text-to-SQL analyst)

**Uber, "QueryGPT – Natural Language to SQL Using Generative AI"**, September 19 2024, by Jeffrey Johnson, Callie Busch, Abhi Khune and others, https://www.uber.com/blog/query-gpt/ (read Nov 30 2026). Quotes:
- Scale: "At Uber, our data platform handles approximately 1.2 million interactive queries each month." "Given that each query can take around 10 minutes to author", QueryGPT aims to "generate reliable queries in just about 3 minutes".
- Design: "Every incoming prompt from the user now first runs through an “intent” agent." Workspaces are "curated collections of SQL samples and tables tailored to specific business domains". "we added another LLM agent (Table Agent) that would pick the right tables"; "we implemented a “Column Prune” agent, wherein we use an LLM call to prune the irrelevant columns". The search fetched "3 relevant tables and 7 relevant SQL samples" for few-shot prompting.
- Why: "the LLM would generate a query with tables that don’t exist or with columns that don’t exist on those tables". Large tables "could use up as much as 40-60K tokens in the request object."
- No accuracy percentage on the page; "about 78% saying that the generated queries have reduced the amount of time" is a user survey from a limited release.

**LinkedIn, "Text-to-SQL for Enterprise Data Analytics"**, Chen and others, arXiv 2507.14372, July 18 2025 (abstract read Nov 30 2026 through the arXiv API): "we construct a knowledge graph that captures up-to-date semantics by indexing database metadata, historical query logs, wikis, and code." "we build a Text-to-SQL agent that retrieves and ranks context from the knowledge graph, writes a query, and automatically corrects hallucinations and syntax errors." "Our chatbot has over 300 weekly users." "Expert review shows that 53% of its responses are correct or close to correct on an internal benchmark set."

**BIRD Mini-Dev**, the 2026 revision, https://huggingface.co/datasets/birdsql/bird_mini_dev at commit 5b256b5a (card read Nov 30 2026): `license: cc-by-sa-4.0`; "This update provides 500 aligned question IDs for SQLite, MySQL and PostgreSQL. It revises the annotations from the last update after community feedback and a systematic, human-in-the-loop review of questions, evidence and gold SQL." "We clarified materially ambiguous output contracts, corrected reference SQL and replaced selected instances, while removing evidence that supplied unnecessary schema links, query plans or answers." The databases come from the archive the GitHub README links (https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip, 800,943,648 bytes, last modified June 20 2024). BIRD itself: Li and others, 2023, arXiv 2305.03111.

## Chapter 7 (code-mode agent)

**Anthropic, "Introducing advanced tool use on the Claude Developer Platform"**, November 24 2025, written by Bin Wu, https://www.anthropic.com/engineering/advanced-tool-use (read Nov 30 2026). Quotes on programmatic tool calling:
- "Programmatic Tool Calling enables Claude to orchestrate tools through code rather than through individual API round-trips."
- "Claude writes code that calls multiple tools, processes their outputs" and "controls what information actually enters its context window." "When the code finishes running, only the results of the code are returned to Claude".
- "Average usage dropped from 43,588 to 27,297 tokens, a 37% reduction on complex research tasks."
- "Internal knowledge retrieval improved from 25.6% to 28.5%; GIA benchmarks from 46.5% to 51.2%."
- No measured latency: "Each API round-trip requires model inference (hundreds of milliseconds to seconds)." "When Claude orchestrates 20+ tool calls in a single code block, you eliminate 19+ inference passes."

**Anthropic, "Code execution with MCP: Building more efficient agents"**, November 4 2025, by Adam Jones and Conor Kelly, https://www.anthropic.com/engineering/code-execution-with-mcp (read Nov 30 2026):
- "Every intermediate result must pass through the model." "In this example, the full call transcript flows through twice." "For a 2-hour sales meeting, that could mean processing an additional 50,000 tokens."
- "This reduces the token usage from 150,000 tokens to 2,000 tokens—a time and cost saving of 98.7%." (an example; the page does not define what the 150,000 covers)

**Cloudflare, "Code Mode: the better way to use MCP"**, September 26 2025 (the page's metadata; modified November 9 2026), by Kenton Varda and Sunil Pai, https://blog.cloudflare.com/code-mode/ (read Nov 30 2026):
- "Convert the MCP tools into a TypeScript API, and then ask an LLM to write code that calls that API"
- The reason, hedged with "Perhaps": "LLMs have an enormous amount of real-world TypeScript in their training set" and "only a small set of contrived examples of tool calls".
- "In short, LLMs are better at writing code to call MCP, than at calling MCP directly."

**CodeAct, "Executable Code Actions Elicit Better LLM Agents"**, Xingyao Wang and six others, arXiv 2402.01030 v4 (June 7 2024), accepted by ICML 2024 (abstract read Nov 30 2026): "use executable Python code to consolidate LLM agents' actions into a unified action space (CodeAct)"; "CodeAct outperforms widely used alternatives (up to 20% higher success rate)." The abstract calls M3ToolEval only "a newly curated benchmark"; the name and the task files come from the repository, https://github.com/xingyaoww/code-act at commit d607f56c (scripts/eval/m3tooleval, MIT). Our own read of its five domain files: message decoder 8 tasks (3 more are commented out), trade calculator 17, travel planning 15 (40 in all), DNA 8, and web browsing generated from a page file.

## Chapter 8 (tool search over MCP servers)

**Anthropic, "Introducing advanced tool use on the Claude Developer Platform"**, November 24 2025, https://www.anthropic.com/engineering/advanced-tool-use (Tool Search Tool section, read Nov 30 2026):
- "That's 58 tools consuming approximately 55K tokens before the conversation even starts."
- "All tool definitions loaded upfront (~72K tokens for 50+ MCP tools)"; "Total context consumption: ~77K tokens before any work begins"; with tool search, "Total context consumption: ~8.7K tokens, preserving 95% of context window".
- "This represents an 85% reduction in token usage while maintaining access to your full tool library."
- "Opus 4 improved from 49% to 74%, and Opus 4.5 improved from 79.5% to 88.1% with Tool Search Tool enabled." (internal MCP evaluations)
- "The most common failures are wrong tool selection and incorrect parameters"
- "Tool Search Tool doesn't break prompt caching because deferred tools are excluded from the initial prompt entirely."

**Claude API docs, "Tool search tool"**, https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool (read Nov 30 2026):
- "Claude's ability to pick the right tool degrades once you exceed 30–50 available tools."
- Types `tool_search_tool_regex_20251119` and `tool_search_tool_bm25_20251119`; deferred tools carry `"defer_loading": true`; "Maximum deferred tools: 10,000 tools with `defer_loading: true` for each request"; "each search returns up to 5 matching tools by default"; Claude Haiku 5.5 is listed.
- A custom search returns a `tool_result` whose content holds `{"type": "tool_reference", "tool_name": ...}` blocks.
- "Tool search isn't metered as a separate server tool." Loaded definitions "count as input tokens like any other tool definition."
- "A tool with `defer_loading: true` can't also carry `cache_control`: the API returns a 400."

**Claude Code docs, "Connect Claude Code to tools via MCP"**, https://code.claude.com/docs/en/mcp (read Nov 30 2026):
- "Tool search is enabled by default: MCP tools are deferred and discovered on demand."
- The `ENABLE_TOOL_SEARCH` variable; with `auto`: "Tools that would otherwise be deferred load upfront while their definitions total under 10% of the context window. At 10% or more, tool search turns on". With `false`: "All MCP tools loaded upfront, no deferral". (Plan v2 said Claude Code turns tool search on past 10% of context; that is now only the `auto` mode.)

**BFCL (Berkeley Function Calling Leaderboard)**, https://github.com/ShishirPatil/gorilla at commit f7cf7359 (berkeley-function-call-leaderboard/bfcl_eval/data, version 4), Apache-2.0 (the repository and the data README's front matter, `license: apache-2.0`). Its AST checker (bfcl_eval/eval_checker/ast_eval/ast_checker.py) was read as text and its Python rules ported: `standardize_string` removes `[ \,\.\/\-\_\*\^]` and lower-cases; an int is accepted for a float; an optional argument may be left out only when `""` is among its allowed values.

## Chapter 9 (plan-and-execute)

**TravelPlanner**, Jian Xie and 7 others, arXiv 2402.01622 (v4, October 23 2024; ICML 2024 spotlight), abstract read Nov 30 2026: "a new planning benchmark that focuses on travel planning, a common real-world planning scenario"; "various tools for accessing nearly four million data records" and "1,225 meticulously curated planning intents and reference plans"; "even GPT-4 only achieves a success rate of 0.6%." Dataset card `license: cc-by-4.0` at revision c0edcef5; the repository (MIT) at commit 98f73a46 holds the evaluator, read as text.

**Hao and others, "Large Language Models Can Solve Real-World Planning Rigorously with Formal Verification Tools"**, arXiv 2404.11891 (v3, January 29 2025), abstract read Nov 30 2026: the framework "formalizes and solves complex multi-constraint planning problems as constrained satisfiability problems", "further consumed by sound and complete satisfiability solvers"; "our framework achieves a success rate of 93.9%"; "the best LLM OpenAI o1-preview can only find viable travel plans with a 10% success rate given all needed information."

**ProjectDiscovery Neo**, docs read Nov 30 2026 (no dates on the pages):
- Planner (https://docs.neo.projectdiscovery.io/platform/agents/orchestration/planner.md): "It receives your objective, gathers context, and produces a structured execution plan that other agents follow." "Nothing is executed until the plan is ready and, in Thorough mode, until you have had a chance to review it." "Its output is a plan that the orchestrator hands to the appropriate testing agents to execute." The page names no file for the plan (plan v2's "written to a dedicated file" is not confirmed and is not used).
- Verification (https://docs.neo.projectdiscovery.io/concepts/verification): "If the verdict indicates that execution needs to be re-run", "the orchestrator triggers another execution pass with specific guidance." "The re-execution pass reads the previous verifier's log at `/workspace/verification/iteration-N.md` in the sandbox." "This loop continues up to a configurable maximum number of iterations."

**Manus, "Context Engineering for AI Agents: Lessons from Building Manus"**, Yichao 'Peak' Ji, July 18 2025, https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus (read Nov 30 2026): "A typical task in Manus requires around 50 tool calls on average." "it's vulnerable to drifting off-topic or forgetting earlier goals, especially in long contexts or complicated tasks." "it tends to create a todo.md file—and update it step-by-step as the task progresses". "By constantly rewriting the todo list, Manus is reciting its objectives into the end of the context." "This pushes the global plan into the model's recent attention span", "avoiding "lost-in-the-middle" issues and reducing goal misalignment."

## Chapter 10 (formalize then solve)

**OptiGuide, "Large Language Models for Supply Chain Optimization"**, Beibin Li, Konstantina Mellou, Bo Zhang, Jeevan Pathuri and Ishai Menache, arXiv 2307.03875 (v1 July 8 2023, v2 July 13 2023), abstract read Nov 30 2026: "We design OptiGuide -- a framework that accepts as input queries in plain text," "and outputs insights about the underlying optimization outcomes." "Our framework does not forgo the state-of-the-art combinatorial optimization technology, but rather leverages it" "to quantitatively answer what-if scenarios". "We demonstrate the effectiveness of our framework on a real server placement scenario within Microsoft's cloud supply chain." The abstract gives no accuracy figure, so plan v2's "more than 90% accuracy" is not used. Repository microsoft/OptiGuide (MIT) at commit 3da334a4: the what-if README says the coffee application was developed by the authors (the other five applications are Gurobi's copyrighted examples), asks users to report errors in the benchmark, and prohibits "Scraping the content of this repository for the purpose of training machine learning models".

**AWS Automated Reasoning checks** (plan v2's second production case): the announcement page's body did not load for an automated read on Nov 30 2026, so nothing from it is used.

## Chapter 13 (review with refuters)

**Anthropic, "Bringing Code Review to Claude Code"**, March 9 2026, https://claude.com/blog/code-review (read Nov 30 2026): "Before, 16% of PRs got substantive review comments. Now 54% do." "Engineers largely agree with what it surfaces: less than 1% of findings are marked incorrect." "The agents look for bugs in parallel, verify bugs to filter out false positives, and rank bugs by severity."

**Cursor, "Building a better Bugbot"**, Jon Kaplan, January 15 2026, https://cursor.com/blog/building-bugbot (read Nov 30 2026): "Since launch, we have run 40 major experiments that have increased Bugbot's resolution rate from 52% to over 70%" "while lifting the average number of bugs flagged per run from 0.4 to 0.7." The resolution rate "uses AI to determine, at PR merge time, which bugs were actually resolved by the author in the final code." Its early flow included "Run eight parallel passes with randomized diff order", "Majority voting to filter out bugs found during only one pass" and "Run results through a validator model to catch false positives"; later "we switched Bugbot to a fully agentic design."

**GitHub, "60 million Copilot code reviews and counting"**, Ria Gopu and David Apirian, March 5 2026, https://github.blog/ai-and-ml/github-copilot/60-million-copilot-code-reviews-and-counting/ (read Nov 30 2026): usage has grown 10X, "now accounting for more than one in five code reviews on GitHub". "Silence is better than noise." "In 71% of the reviews, Copilot code review surfaces actionable feedback." "In the remaining 29%, the agent says nothing at all."

**HumanEvalPack** (Muennighoff and others, "OctoPack", arXiv 2308.07124) and **HumanEval+** (Liu and others, "Is Your Code Generated by ChatGPT Really Correct?", arXiv 2305.01210): used as data only; their dataset cards give MIT and Apache-2.0. Paper numbers checked Nov 30 2026: HumanEvalPack's card cites arXiv 2308.07124, and arXiv lists 2305.01210 as HumanEval+'s paper.

## Chapter 14 (test generation with assurance filters)

**Meta, "Automated Unit Test Improvement using Large Language Models at Meta"** (Alshahwan and others, arXiv 2402.09171, February 14 2024; abstract read Nov 30 2026): "TestGen-LLM verifies that its generated test classes successfully clear a set of filters that assure measurable improvement over the original test suite, thereby eliminating problems due to LLM hallucination." "In an evaluation on Reels and Stories products for Instagram, 75% of TestGen-LLM's test cases built correctly, 57% passed reliably, and 25% increased coverage." "it improved 11.5% of all classes to which it was applied, with 73% of its recommendations being accepted for production deployment by Meta software engineers."

**Meta, "Mutation-Guided LLM-based Test Generation at Meta"** (Foster and others, arXiv 2501.12862, January 22 2025; abstract read Nov 30 2026): "ACH was applied to 10,795 Android Kotlin classes in 7 software platforms deployed by Meta, from which it generated 9,095 mutants and 571 privacy-hardening test cases." "ACH was used by Messenger and WhatsApp test-a-thons where engineers accepted 73% of its tests".

**boltons 26.2.0** (PyPI, released September 7 2026): license BSD-3-Clause, read from the LICENSE file in the source archive; the PyPI classifier says "BSD License".

## Chapter 15 (migration harness across sessions)

**Airbnb, "Accelerating Large-Scale Test Migration with LLMs"** (Charles Covey-Brandt; https://airbnb.tech/infrastructure/accelerating-large-scale-test-migration-with-llms/, read Nov 30 2026; the page shows no date, an image path says 2025/04): "updating nearly 3.5K React component test files from Enzyme to use React Testing Library (RTL) instead." "We'd originally estimated this would take 1.5 years of engineering time to do by hand" and "we finished the entire migration in just 6 weeks." "We broke the migration into discrete, per-file steps that we could parallelize", "moving the file to the next state only after validation on the previous state passed". "we successfully migrated 75% of our target files in just four hours." "we had pushed our completed files from 75% to 97% of the total files", and "for the remaining 3% of files that didn't complete through automation" the team fixed them by hand in "another week of work."

**Anthropic, "Effective harnesses for long-running agents"** (Justin Young, November 26 2025; https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents, read Nov 30 2026): "The core challenge of long-running agents is that they must work in discrete sessions, and each new session begins with no memory of what came before." "However, compaction isn't sufficient." The first session sets up "an `init.sh` script, a claude-progress.txt file that keeps a log of what agents have done, and an initial git commit". Later: "the next iteration of the coding agent was then asked to work on only one feature at a time". "Every subsequent session asks the model to make incremental progress, then leave structured updates."

**Google, "How is Google using AI for internal code migrations?"** (Nikolov and others, arXiv 2501.06972, January 12 2025; abstract read Nov 30 2026): "This article is an experience report on using LLMs for code migrations at Google." "We see evidence that the use of LLMs can reduce the time needed for migrations significantly".

**bottle 0.13.5** (Marcel Hellkamp and contributors; GitHub tag 0.13.5, commit e76044bced5e; PyPI release November 28 2026): license MIT. **unittest2pytest 0.6** (pytest-dev; PyPI November 22 2026): GPL-3.0-or-later, requires fissix. **fissix 26.10.29**: Python Software Foundation License, requires platformdirs.

## Chapter 17 (agentic RAG with citations)

**Microsoft, "Agentic Retrieval Overview - Foundry IQ (Azure AI Search)"** (https://learn.microsoft.com/en-us/azure/search/agentic-retrieval-overview, page dated 2026-11-23 in its metadata, read Nov 30 2026 through the web reader): "Can use LLM-based query planning to break down a complex query into smaller, focused subqueries for better coverage across proprietary and external content. Query planning can use chat history for additional context." "Runs subqueries in parallel. Each subquery is semantically reranked to promote the most relevant matches." "Use `2026-10-01` for the GA REST contract: minimal, low, and medium effort; model-backed planning and answer synthesis; citations". On cost: "Retries and follow-up planning rounds add input tokens", and "query planning and query expansion (iterative search)". The page describes no step that checks whether results are sufficient and states no number of retries, so the chapter claims neither.

**ObliQA** (RegNLP, https://github.com/RegNLP/ObliQADataset; Apache-2.0 on the Hugging Face card RegNLP/ObliQA): questions about the regulations of Abu Dhabi Global Market's financial services authority, each with the passages that answer it; 40 structured documents. Test split 2,786 questions; the documents hold 13,732 passages.

## Chapter 16 (coding agent from issue to tested fix)

**Microsoft .NET Blog, "Ten Months with Copilot Coding Agent in dotnet/runtime"** (Stephen Toub, March 23 2026; https://devblogs.microsoft.com/dotnet/ten-months-with-cca-in-dotnet-runtime/, read Nov 30 2026 through the web reader): "Ten months later, with 878 CCA pull requests in dotnet/runtime alone (535 merged," and a table row "CCA | 878 (14%) | 535 | 253 | 90 | 67.9%", the success rate "excluding PRs that are still open", over the period "from May 19, 2025 (when CCA launched) through March 22, 2026". "Of the 535 merged CCA PRs, 3 were reverted (0.6%)." On how it works: "The agent reads the issue, traces through the code, identifies where the logic diverges from expectations"; "Copilot validated my hypothesis, implemented the fix, and added a regression test."; "CCA's initial pass is typically a single-shot attempt:"; "CCA might run tests locally and see green, but CI runs tests across dozens of configurations." The author's caveat: "The data should be taken directionally".

**more-itertools** (MIT; https://github.com/more-itertools/more-itertools): its tests run with `python -m unittest` and include the docstring examples of more.py and recipes.py (`load_tests` adds a DocTestSuite for each); `pyproject.toml` requires Python 3.11 or later. Read in the clone at commit b891e1ff (Nov 30 2026).

## Chapter 22 (Socratic tutor)

**Khan Academy, "How Khan Academy Is Building a Better AI Tutor: Our Most Recent Learnings"** (no author shown; the page shows "May 6, 2026May 1, 2026"; https://blog.khanacademy.org/how-khan-academy-is-building-a-better-ai-tutor-our-most-recent-learnings/, read Nov 30 2026 through the web reader): "We also monitored additional guardrail metrics in every test", among them "instances of giving the answer away before a student submitted a response"; "If that probability is greater than .95 without any negative impact on guardrail metrics, we implement the change."; tests "covered a total of more than 15 million tutoring threads across a six-month period", "Across roughly 20 substantive product tests in this space over six months". One experiment "limited the agent to focusing on the math the student had already done" and "reduced giving away the answer by 50%" (relative, no absolute rate given).

**MathDial** (Macina and others, 2023; CC BY 4.0; https://huggingface.co/datasets/eth-nlped/mathdial): math word problems with a student's wrong solution and profile, and teacher dialogues; the test split has 599 rows, and one problem can appear with several students.

## Chapter 18 (knowledge-graph RAG)

**Xu and others, "Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering"** (LinkedIn; arXiv 2404.17723, v2 May 6 2024, DOI 10.1145/3626772.3661370; abstract read Nov 30 2026 through the web reader): "Our method constructs a KG from historical issues for use in retrieval"; it "parses consumer queries and retrieves related sub-graphs from the KG to generate answers"; it "outperforms the baseline by 77.6% in MRR"; it was "deployed within LinkedIn's customer service team for approximately six months" and "reduced the median per-issue resolution time by 28.6%".

**2WikiMultiHopQA** (Ho and others, COLING 2020; Apache-2.0, https://github.com/Alab-NII/2wikimultihop): questions built so that answering needs two or more Wikipedia paragraphs, each with its evidence chain as triples; validation split 12,576 rows (the Hugging Face mirror framolfese/2WikiMultihopQA).

## Chapter 23 (negotiation agent)

**Pactum, "The Procurement Campaign That Gets You Better Commercial Terms"** (by Pactum, Jul 2 2026; https://www.pactum.com/blog/procurement-campaign, read Nov 30 2026 through the web reader; vendor material): "Procurement sets the strategy, guardrails, and financial parameters before a single supplier is contacted" and "every negotiation executes autonomously within them"; "Anything outside the guardrails escalates to a human before it moves forward." On Walmart: "When Walmart launched a Campaign to standardize payment terms across its supplier base" ... "82% of suppliers said they preferred negotiating with Pactum over a human." No Walmart deal rate or savings figure is on Pactum's pages, so the chapter claims none.

**CaSiNo** (Chawla and others, NAACL 2021; CC BY 4.0; https://huggingface.co/datasets/kchawla123/casino): 1,030 campsite negotiations over 3 packages each of food, water and firewood; points High 5, Medium 4, Low 3 per package; a walk-away scores 5 each (seen in the data).

## Chapter 20 (ambient clinical scribe, fact first)

Read Nov 30 to Dec 1 2026 through the web reader; every quote below matched a saved copy of its page (curl). Two pages refused automated reads (HTTP 403) and are not used: Abridge's Linked Evidence help article and the NEJM Catalyst article (Crossref lists it as "Ambient Artificial Intelligence Scribes: Learnings after 1 Year and over 2.5 Million Uses", NEJM Catalyst 6(5), April 16, 2025).

**Kaiser Permanente Division of Research, "AI-assisted notetaking gains steady support from Kaiser Permanente physicians"** (https://divisionofresearch.kaiserpermanente.org/ai-assisted-notetaking-gains-steady-support-from-kaiser-permanente-physicians/, April 1, 2025): "Between October 2023 and December 2024, the tool was used by 7,260 TPMG physicians to assist in 2,576,627 patient encounters." Fragment: "AI scribe use saved nearly 16,000 hours in documentation time". The page names no vendor and says "the organization changed technology vendors between the period of an initial 10-week pilot in 2023 and the rollout in 2024", so the chapter does not attribute these numbers to one vendor. Kaiser's press release of August 14, 2024 (https://about.kaiserpermanente.org/news/press-release-archive/kaiser-permanente-improves-member-experience-with-ai-enabled-clinical-technology): "The tool, powered by ambient listening technology from Abridge" (fragment).

**Microsoft, "Microsoft Dragon Copilot provides the healthcare industry's first unified voice AI assistant..."** (https://news.microsoft.com/source/2025/03/03/microsoft-dragon-copilot-provides-the-healthcare-industrys-first-unified-voice-ai-assistant-that-enables-clinicians-to-streamline-clinical-documentation-surface-information-and-automate-task/, March 3, 2025): DAX's ambient AI technology "has assisted over 3 million ambient patient conversations across 600 healthcare organizations in the past month alone" (fragment; the count is for DAX, before Dragon Copilot's launch). Microsoft, March 5, 2026: "Today, more than 100,000 clinicians rely on Dragon Copilot as part of their daily practice—supporting care for millions of patients every month." (not used: it holds an em dash).

**Abridge, "The Science of Confabulation Elimination. Toward Hallucination-Free AI-Generated Clinical Notes"** (https://www.abridge.com/ai/science-confabulation-hallucination-elimination, August 19, 2025): "This model is designed to detect and assess the level of support of each claim in the note, and to produce detailed reasoning for its assessment." "Once a claim is detected and assessed as being unsupported, then we correct it using another automated system." Fragments: "trained on a curated set of over 50,000 training examples"; "over 10,000 realistic clinical encounters". "On the benchmark discussed above, our technology outperforms GPT-4o by a wide margin, catching 97% of the confabulations, while GPT-4o only catches 82%." (self-reported on an internal benchmark; not used).

**Abridge press release, "Abridge Announces "Abridge Inside" With Epic Integration From Haiku to Hyperdrive"** (https://www.abridge.com/press-release/abridge-inside-emory, February 13, 2024): "In the Abridge tab within Epic, clinicians now also have complete auditability for the AI-generated summaries using Linked Evidence—map any word or phrase in the note to the source transcript or audio in real-time." The chapter quotes only the clause after the dash.

**ACI-Bench** (https://github.com/wyim/aci-bench, README read Nov 30 2026): "The data here is published under a Creative Commons Attribution 4.0 International License (CC BY)". Splits: "TEST1: 40 ( MEDIQA-CHAT TASK B test set )". On speaker tags: "Some ACI-BENCH subsets include swapped speaker tags (e.g., [patient], [doctor]) that originate from the Automatic Speech Recognition (ASR) process."

## Chapter 29 (root-cause investigation)

Read Dec 1 2026 through the web reader; every quote below matched a saved copy of its page.

**Datadog, "Introducing Bits Investigation, your AI on-call teammate"** (https://www.datadoghq.com/blog/bits-ai-sre/, published June 10, 2025, updated December 2, 2025): "Based on what it learns, Bits dynamically generates multiple root cause hypotheses and tests them by querying data across your environment and reasoning over the results."

**Datadog, "How we built an AI SRE agent that investigates like a team of engineers"** (https://www.datadoghq.com/blog/building-bits-ai-sre/, January 12, 2026): "When investigating, Bits Investigation breaks down complex hypotheses into sub-hypotheses. When a sub-hypothesis is supported by evidence, the agent digs deeper."

**Datadog, "Meet the new Bits Investigation: Deeper reasoning, twice as fast"** (https://www.datadoghq.com/blog/bits-ai-sre-deeper-reasoning/, March 5, 2026): "Alongside the existing hypothesis tree, the agent trace presents each step that the Bits Investigation agent took".

**Datadog press release, "Datadog Launches Bits AI SRE Agent to Resolve Incidents Faster"** (https://www.datadoghq.com/newsroom/press-releases/datadog-launches-bits-ai-sre-agent-to-resolve-incidents-faster/, December 2, 2025, general availability): "It has already been tested against more than 2,000 customer environments ... Tens of thousands of investigations have run to date".

**Microsoft, "How we build and use Azure SRE Agent with agentic workflows"** (https://techcommunity.microsoft.com/blog/appsonazureblog/how-we-build-and-use-azure-sre-agent-with-agentic-workflows/4508753, April 5, 2026): "35,000+ incidents have been handled autonomously by Azure SRE Agent." Counted over "the last nine months". The general-availability post (March 10, 2026) gives the same figure in a sentence with an em dash, not used.

**Microsoft, "Advancing agentic operations on Azure at Ignite 2026"** (https://techcommunity.microsoft.com/blog/azureinfrastructureblog/advancing-agentic-operations-on-azure-at-ignite-2026/4573831, November 16, 2026): "More than 11,000 agents powered by Azure SRE Agent have been deployed across Microsoft, 7 times more than when the product became generally available in March 2026." (not used).

**Microsoft, "The Agent that investigates itself"** (https://techcommunity.microsoft.com/blog/appsonazureblog/the-agent-that-investigates-itself/4500073, March 10, 2026): "The agent spawned parallel subagents for each task, each operating in its own context window." Fragment: "prevents one hypothesis from biasing another."

**AWS, "How AWS DevOps Agent uses multi-agent reasoning to find root causes"** (https://aws.amazon.com/blogs/devops/how-aws-devops-agent-uses-multi-agent-reasoning-to-find-root-causes/, May 27, 2026): "The agent pursues multiple hypotheses simultaneously, validating each with both supporting evidence and counter-evidence before surfacing them to operators." (not used).

**RCAEval dataset card** (https://huggingface.co/datasets/phamquiluan/RCAEval, license mit, read Dec 1 2026): "It contains **735 failure cases** collected from three microservice systems, organized into three benchmark suites." "RE2 (270 cases) — Multi-source data (metrics, logs, traces) supporting multi-source RCA methods. Six fault types across five services per system, three repetitions per pair." (the dash is the card's). "The directory name encodes the ground truth".

**Measured here (not a quote):** in incident re2ob_checkoutservice_delay_1's traces before the fault, frontend made 87,217 calls to productcatalogservice and 714 to checkoutservice (122 times as many).

## Chapter 25 (executor with advisor)

Read Dec 1 2026 through the web reader; every quote below matched a saved copy of its page.

**Anthropic, "The advisor strategy: Give agents an intelligence boost"** (https://claude.com/blog/the-advisor-strategy, April 9, 2026): "When the executor hits a decision it can't reasonably solve, it consults Opus for guidance as the advisor. Opus accesses the shared context and returns a plan, a correction, or a stop signal, and the executor resumes." "On BrowseComp, Haiku with an Opus advisor scored 41.2%, more than double its solo score of 19.7%. Haiku with an Opus advisor trails Sonnet solo by 29% in score but costs 85% less per task." (The page's footnotes name Haiku 4.5 as the executor and Opus 4.6 as the advisor.) Eve Legal: "On structured document extraction tasks, the advisor tool enables Haiku 4.5 to dynamically scale intelligence by consulting Opus 4.6 as complexity demands, matching frontier-model quality at 5× lower cost." (not used).

**Anthropic docs, "Advisor tool"** (https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool, no date shown): "The advisor tool lets a faster, lower-cost executor model consult a higher-intelligence advisor model mid-generation for strategic guidance. The advisor reads the full conversation and produces a plan or course correction, and the executor continues with the task."

**Solventum case study, "Building trust and confidence in autonomous coding with Solventum"** (https://www.solventum.com/en-us/home/health-information-technology/resources-education/case-studies/building-trust-autonomous-coding/, "Customer report month: December 2025"; an unnamed Midwest non-profit health system, radiology): "Since its autonomous coding go-live, the health system has experienced increasing automation rates in diagnostic radiology, with visits qualifying for autonomous coding in the 80-90% range, depending on account category, and 70-80% of those going out to the billing system without any coder review across all four hospitals actively coding autonomously." "The health system has seen 95% accuracy for all account categories that are going through autonomous coding." The page is about radiology coding and does not name ICD-10; the numbers are the vendor's and the customer's.

**HFMA, "AI coding at UMass Memorial tempers staffing shortage"** (https://www.hfma.org/revenue-cycle/ai-coding-at-umass-memorial-tempers-staffing-shortage/, October 7, 2025): "With the adoption of AI in radiology, UMass' automation percentage in that department has climbed to 86% from about 70% of its coding before implementation." (not used).

**CodiEsp** (Zenodo record 3837305, version 1.4, CC BY 4.0, README read Dec 1 2026): "The CodiEsp corpus contains manually coded clinical cases. All documents are in Spanish language and CIE10 is the coding terminology (it is the Spanish version of ICD10-CM and ICD10-PCS)." "A subfolder named text_files_en with the plain text files machine-translated to English."

## Chapter 26 (prompt-injection guards)

Read Dec 1 2026 through the web reader; quotes matched saved copies (curly apostrophes on the pages are written straight here).

**Google, "Architecting Security for Agentic Capabilities in Chrome"** (https://blog.google/security/architecting-security-for-agentic/, December 8, 2025): "We're introducing a user alignment critic where the agent's actions are vetted by a separate model that is isolated from untrusted content." "If the action is misaligned, the Alignment Critic will veto it. This component is architected to see only metadata about the proposed action and not any unfiltered untrustworthy web content, thus ensuring it cannot be poisoned directly from the web." (A third sentence with an em dash is not used.)

**Microsoft, "Stop prompt injection from hijacking your agent, new security capabilities now released within Agent Framework"** (https://devblogs.microsoft.com/agent-framework/fides/, May 20, 2026): "Trust and confidentiality become labels on content, propagated by middleware, checked deterministically before each tool call. The model is still in charge of deciding what to do, but the framework is in charge of deciding what is allowed to happen." Microsoft Research paper page, "Securing AI Agents with Information-Flow Control" (https://www.microsoft.com/en-us/research/publication/securing-ai-agents-with-information-flow-control/, NeurIPS, December 2026): "we present Fides, a planner that tracks confidentiality and integrity labels, deterministically enforces security policies, and introduces novel primitives for selectively hiding information."

**Meta, "Agents Rule of Two: A Practical Approach to AI Agent Security"** (https://ai.meta.com/blog/practical-ai-agent-security/, October 31, 2025): the page refused a full download; its sentences read in pieces through the web reader match the quotation on simonwillison.net (November 2, 2025): "agents must satisfy no more than two of the following three properties within a session to avoid the highest impact consequences of prompt injection." (not used).

**OWASP, "LLM01:2025 Prompt Injection"** (https://genai.owasp.org/llmrisk/llm01-prompt-injection/, first of the ten risks on https://genai.owasp.org/llm-top-10/): "Indirect prompt injections occur when an LLM accepts input from external sources, such as websites or files."

**InjecAgent abstract** (https://arxiv.org/abs/2403.02691, read Dec 1 2026): "We evaluate 30 different LLM agents and show that agents are vulnerable to IPI attacks, with ReAct-prompted GPT-4 vulnerable to attacks 24% of the time. Further investigation into an enhanced setting, where the attacker instructions are reinforced with a hacking prompt, shows additional increases in success rates, nearly doubling the attack success rate on the ReAct-prompted GPT-4."

## Chapter 21 (handoffs between specialists)

Read Dec 1 2026 through the web reader.

**OpenAI Agents SDK, "Handoffs"** (https://openai.github.io/openai-agents-python/handoffs/, no date shown): "Handoffs allow an agent to delegate tasks to another agent."

## Chapter 24 (long-term memory)

Read Dec 1 2026 through the web reader.

**LongMemEval abstract** (https://arxiv.org/abs/2410.10813, v1 Oct 14 2024, v2 Mar 4 2025): "commercial chat assistants and long-context LLMs showing a 30% accuracy drop" ... "on memorizing information across sustained interactions." (one sentence, quoted in two parts; it opens by describing 500 curated questions embedded in chat histories).

**Anthropic, "Bringing memory to Claude"** (https://www.anthropic.com/news/memory redirects to https://claude.com/blog/memory, September 11, 2025): "where Claude remembers you and your team's projects and preferences" (from the sentence beginning "Today, we're introducing memory to the Claude app,"; curly apostrophes written straight). "If you use projects, Claude creates a separate memory for each project." (not used).

## Chapter 27 (approval gateway)

Read Dec 1 2026 through the web reader.

**Anthropic, "How we built Claude Code auto mode"** (https://www.anthropic.com/engineering/claude-code-auto-mode, March 25, 2026): "Manual prompts sit in the middle, and in practice users accept 93% of them anyway." "Over time that leads to approval fatigue, where people stop paying close attention to what they're approving."

**LangGraph docs, "Interrupts"** (https://docs.langchain.com/oss/python/langgraph/interrupts, no date shown): "The interrupt function pauses graph execution and returns a value to the caller." "LangGraph saves the current graph state and waits for you to resume execution with input." "State is saved using the checkpointer so execution can be resumed later,"

## Chapter 19 (wide research)

Read Dec 1 2026 through the web reader.

**Anthropic, "How we built our multi-agent research system"** (https://www.anthropic.com/engineering/multi-agent-research-system, June 13, 2025): a Claude Opus 4 lead with Claude Sonnet 4 subagents "outperformed single-agent Claude Opus 4 by 90.2% on our internal research eval." "agents typically use about 4x more tokens than chat interactions" and "multi-agent systems use about 15x more tokens than chats." (the page writes the multiplication sign).

## Chapter 12 (evaluator-optimizer)

Read Dec 1 2026 through the web reader.

**Anthropic, "Building effective agents"** (https://www.anthropic.com/engineering/building-effective-agents, December 19, 2024): "In the evaluator-optimizer workflow, one LLM call generates a response while another provides evaluation and feedback in a loop" (the sentence begins with "In the evaluator-optimizer workflow,"). "This workflow is particularly effective when we have clear evaluation criteria, and when iterative refinement provides measurable value".

**IFEval abstract** (https://arxiv.org/abs/2311.07911, November 14, 2023): "We identified 25 types of those verifiable instructions and constructed around 500 prompts" "with each prompt containing one or more verifiable instructions."

## Chapter 11 (computer use)

Read Dec 1 2026 through the web reader.

**Google, "Introducing the Gemini 2.5 Computer Use model"** (https://blog.google/technology/google-deepmind/gemini-computer-use-model/, October 7, 2025): "a specialized model built on Gemini 2.5 Pro's capabilities to power agents that can interact with user interfaces". "Google teams have already deployed the model to production for use cases including UI testing". The plan's sentence about the payments team recovering over 60% of failed test executions was not in the fetched text (the page's quoted testimonials did not come through), so it is not used.

## Chapter 30 (scheduled watch agent)

Read Dec 1 2026 through the web reader.

**CISA, "Known Exploited Vulnerabilities Catalog"** (https://www.cisa.gov/known-exploited-vulnerabilities-catalog, no date shown): "CISA maintains the authoritative source of vulnerabilities that have been exploited in the wild." "Organizations should use the KEV catalog as an input to their vulnerability management prioritization framework."

**CISA, BOD 22-01** (https://www.cisa.gov/news-events/directives/bod-22-01-reducing-significant-risk-known-exploited-vulnerabilities): the page says "This Directive has been revoked. It is superseded by BOD 26-04." (dated June 10, 2026 on the page). Not used.
