# Strata

Run large language models on your own machine, on big GPUs and small ones. Strata is written in [Nexa](https://github.com/Bobism-2009/Nexa-Lang), with a C/Vulkan compute layer.

The name comes from how it keeps a conversation's memory (the KV cache): in **strata**, not as one block in VRAM.

| tier | what | where |
|---|---|---|
| hot | the most recent tokens (512 by default), f16 | RAM, mirrored on the GPU |
| cold | older tokens, re-quantized to q8_0 (about half the bytes) | RAM |
| disk | a saved session's pages, mapped from its `.skv` file | disk; the OS pages them in on demand |

The GPU holds a copy of the active context, at f16, or at q8_0 when VRAM is tight. Chat history itself lives in RAM and on disk, so a long conversation does not cost VRAM, and a saved session resumes immediately without recomputing its context.

## Features

- **Ollama's models as they are.** Strata accepts an Ollama model name (`qwen2.5-coder:7b`) and reads the GGUF from Ollama's own store, or takes a `.gguf` path.
- **Any Vulkan GPU** (NVIDIA, AMD, Intel; discrete or integrated). Vulkan loads at run time, so the same binary falls back to the CPU on machines without it.
- **Full offload where others split.** Strata allocates only what it uses, so a 7B Q4_K_M model fits entirely on a 6 GB card. On the same card at the same context, Ollama keeps 16% of the model on the CPU.
- **Low-VRAM cards:** as many layers as fit go on the GPU and the rest run on the CPU. `--gpu-kv auto` stores the GPU copy of the context at q8_0 when f16 would push layers off the card.
- **Models bigger than VRAM, with GPU-speed prompts:** the layers that don't fit still run on the GPU for prompts. Their weights sit in pinned RAM and are copied in by the GPU's copy engine, each matrix while the one before it is computed. Generation, where PCIe would be slower than reading RAM, runs them on the CPU from that same copy, so RAM holds them once. A 14B model (8.4 GB) on a 6 GB card processes prompts about 5× faster than with those layers on the CPU, and about twice as fast as Ollama. `--stream off` turns it off.
- **Stays inside the VRAM it's given:** Windows lowers a program's VRAM budget as it allocates, depending on what else is running. After loading, Strata checks the driver's budget again and gives back the output head or layers if it's over, rather than letting Windows move part of the model to system RAM, which made every token several times slower and could lose the device.
- **Long contexts without giving up layers:** when the whole context would still push layers (or the output head) off the GPU, Strata keeps only the newest part of it in VRAM and the older pages in RAM, copied in as each step needs them. Every layer stays on the GPU, chats shorter than the window run at full speed, and only long ones pay for the copies. On the 6 GB test card at `--ctx 32768`, that keeps the newest 23k tokens and the output head in VRAM instead of moving the head to the CPU.
- **Sessions:** `strata chat <model> --session work` saves the conversation and its KV cache after every answer and maps them back in on the next run.
- **Long chats keep their start:** when the context fills, Strata drops whole pages from the middle. The first exchange, including the system prompt, always stays.
- **Small RAM footprint when the model is on the GPU:** the GGUF file is mapped, not read, and once its weights are copied to VRAM its pages leave Strata's working set (the OS keeps them as file cache). The 7B model fully on the GPU uses about 300 MB of RAM instead of 4.5 GB. `STRATA_TRIM=0` turns it off.
- **CPU path:** AVX2/FMA kernels for every common GGUF quant (Q4_0…Q8_0, Q2_K…Q6_K, F16, BF16), with a thread pool. Q4_K weights of the layers on the CPU are repacked at load, 8 rows interleaved, which speeds up prompts by about 1.4–2×.

Supported architectures: LLaMA 2/3, Mistral, Qwen 2/2.5 (including DeepSeek-R1 distills), and Qwen 3. Chat formats are detected from the model: ChatML, Llama 3, Llama 2, Mistral, Phi-3.

## Usage

```
strata run qwen2.5-coder:7b "Write a C function that reverses a string."
strata chat qwen2.5-coder:7b --session work      # resumable conversation
strata bench qwen2.5-coder:7b                     # prompt and generation speed
strata info qwen2.5-coder:7b --ctx 32768          # what it is, how it would load here
strata list                                       # Ollama's models and your sessions
strata serve                                      # web chat and HTTP API, see below
strata sessions rm work
```

Common options:

| option | meaning |
|---|---|
| `-n N` | tokens to generate (default: until the model stops) |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed` | sampling (0.8 / 40 / 0.9 / 0 / 1.1) |
| `-c N` | context length (4096; 16384 for `serve` and `chat` with tools on, since their descriptions alone take about 2200 tokens and older context lives in RAM) |
| `--system TEXT` | system prompt |
| `--template chatml\|llama3\|llama2\|mistral\|phi3\|raw`, `--raw` | chat format |
| `-ngl N` | GPU layers (-1 all that fit, 0 CPU only); `--cpu` |
| `--gpu-kv auto\|f16\|q8_0` | precision of the context copy in VRAM |
| `--stream on\|off` | layers that don't fit in VRAM: copied in for prompts (`on`), or CPU only |
| `--gpu-ctx auto\|all\|N` | context kept in VRAM: `auto` keeps only the newest part there when all of it doesn't fit beside the model, `all` never splits it, `N` keeps the newest N tokens |
| `--kv-hot`, `--kv-cold`, `--hot-window` | the RAM tiers (f16 / q8_0 / 512) |
| `--vram-reserve MB` | VRAM left for the desktop (256) |
| `--tools LIST` | built-in tools for `chat` and `serve`: `calc`, `time`, `files`, `web`, `code`; `default` (calc, time, files), `all`, `none` |
| `--tools-dir DIRS` | folders the file and code tools may use (the current folder) |
| `-v` | speed and memory after each answer |

In `chat`, use `/stats` for context and memory per tier, `/history`, `/reset`, `/system TEXT`, `"""` to start and end multi-line input, and `/bye`.

## Chat in your browser

`strata serve` also serves a chat page. Start the server and open **http://127.0.0.1:11435/**:

```
strata serve
```

- Pick any model Ollama has downloaded. The first message loads it, and the next turns reuse the conversation's KV cache, so only the new message is computed.
- Replies stream in and are rendered as markdown: code blocks with a copy button, lists, tables. A reasoning model's `<think>` section folds into a collapsed "Thought process".
- Stop a reply (Esc), regenerate the last one, or edit an earlier message and resend from there.
- Settings: system prompt, temperature, maximum reply length.
- Models can use Strata's [built-in tools](#built-in-tools). Each tool step appears above the answer as a line you can open to see what went in and what came back.
- Chats are saved in the browser (local storage), not on disk, and nothing leaves the computer unless the web tool is on. Each reply shows its speed and how many prompt tokens were actually computed.

The page is one file, [web/index.html](web/index.html), with no external scripts or fonts. It is embedded in the binary; after changing it, run `python tools/build_web.py` and rebuild. LaTeX math is shown as written, not typeset.

## Built-in tools

Strata can run tools itself while a model answers. The model calls one, Strata runs it and hands back the result, and the model goes on, up to 8 times per answer. The terminal chat and the browser chat use them automatically.

The tools cover what small models get wrong on their own: arithmetic, counting letters, unit conversions, dates, and anything they would have to remember or can't know (today's weather, recent events). With them, a 7B model answers like a much larger one. On 12 such questions, asked 4 times each, qwen2.5-coder:7b got 27 of 48 right without tools and 48 of 48 with them.

Two things are done before the model starts, because small models tend to get them wrong:

- A web address, file or folder named in your message (`https://...`, `README.md`, `src/main.py`, `src/`, `D:/Projects/app`) is fetched, read or listed. Otherwise they often answer about it from memory or say they cannot open files. A path outside `--tools-dir` is not opened until you allow it (see below).
- A message that is a math expression is calculated exactly as typed. Otherwise they can drop brackets when copying it.

This happens in the browser chat and the API.

| tool | what it does | on by default |
|---|---|---|
| `calculate` | exact arithmetic: `+ - * / % ^`, `n!`, sqrt, log, trig, min/max, pi, e | yes |
| `convert_units` | length, weight, volume (cups, gallons), area, speed, time, data, energy, pressure, power, angle, temperature; mixed amounts such as `5 ft 10 in` | yes |
| `get_time` | the local date, time, weekday and time zone | yes |
| `date_calc` | the weekday of a date, a date plus days, weeks, months or years, the days between two dates; knows holidays such as Christmas | yes |
| `count_text` | characters, letters, words and lines; how often a letter or word appears and where; a word spelled out letter by letter | yes |
| `list_files`, `read_file` | list a folder and read text files, read-only, inside the shared folder | yes |
| `write_file`, `edit_file`, `make_folder` | create a text file (or replace or add to one when asked), replace one exact piece of a file's text, or make a folder; inside the shared folder | no: `--tools all` or `--tools ...,write` |
| `fetch_url` | fetch a web page over http or https and return its text | no: `--tools all` or `--tools ...,web` |
| `web_search` | the top web results with links and snippets (DuckDuckGo; Bing when DuckDuckGo refuses) | with web |
| `wikipedia` | a Wikipedia article, stored in parts like a long page | with web |
| `weather` | current weather and a 3-day forecast for a place, in °C and °F (Open-Meteo) | with web |
| `read_part`, `search_page` | read one part of a long page or file, or find the parts that mention some words (see below) | with files or web |
| `run_code` | run Python or a shell script (PowerShell on Windows, sh elsewhere) and return what it prints; stopped after 30 s | no: `--tools all` or `--tools ...,code` |

```
strata chat qwen2.5-coder:7b                          # calc, time, text, files in the current folder
strata chat qwen2.5-coder:7b --tools all --tools-dir D:\notes
strata serve --tools calc,time,web                    # for the browser chat and the API
```

```
>>> What is 48271 * 9177 - 3^7?
  > calculate {"expression":"48271 * 9177 - 3^7"}
    442980780
The result is **442,980,780**.
```

### Long pages and files

A whole web page or source file rarely fits in a small context. Strata keeps it whole anyway. It tokenizes the text once with the model's own tokenizer and cuts it into parts of about a fifth of `--ctx` (819 tokens at 4096). Cuts fall at line breaks, or else where a word starts. The parts are saved as token ids in a binary file in the temp folder:

```
"STPG"  u32 version  u32 parts  u32 tokens  u32 bounds[parts + 1]  u32 ids[tokens]
```

The model gets part 1 and a one-line outline of every part, under a page id such as `p1`. Then it can:

- call `search_page("p1", "license")` to find the parts that mention something, with a snippet from each;
- call `read_part("p1", 10)` to get part 10, read straight from the stored tokens. Nothing is fetched, read from disk or tokenized again.

The same page fetched again, unchanged, keeps its id.

```
Q: Fetch https://github.com/Cantileverworks/strata and search it for the license.
  tool fetch_url    {"url": "https://github.com/Cantileverworks/strata"}   page p1, 11 parts
  tool search_page  {"page": "p1", "words": "License"}
  tool read_part    {"page": "p1", "part": 10}
A: ... the Cantilever License 1.0 ...                                   2410 prompt tokens of 4096
```

A part's attention cache can't be reused at a different place in the conversation, because each token attends to everything before it. So only the parts the model reads go through it, never the whole page. Once the conversation fills two thirds of the context, further tool calls are refused, so the results already in and the answer still fit.

What each tool may reach:

- **Files.** The file tools read only inside `--tools-dir`, which is the current folder by default. Links are followed before the check, so a link can't lead outside the folder. `list_files` and `read_file` never write or delete anything.
- **Writing.** `write_file`, `edit_file` and `make_folder` are off unless you turn them on (`write`). They write only inside `--tools-dir`: no `..`, nothing outside it by absolute path or link, nothing in `.git`, and at most 2 MB per file. They never delete files. An existing file is replaced only when the model asks for `overwrite`. Whatever a write or an edit replaces is first copied to `strata_backups` in the temp folder, and the result tells the model (and you) where. In the terminal chat each write or edit is shown and runs only after you answer y. In `serve`, turning `write` on is the permission, so point `--tools-dir` at a folder you are happy for the model to change.
- **Asked to write, it writes.** When a message asks to create, change or save a file (not "how do I..."), the reply begins with a `write_file`, `edit_file` or `make_folder` call, so a small model writes the file instead of pasting code into the chat. A short yes ("Yes please.") to a reply that offered to create or save a file counts too. "Replace X with..." makes it write the whole file fresh: X is not read first, so the model does not copy the old contents back.
- **New files are written as code, not as JSON.** Small models write a third less code, and sometimes far less, inside a JSON string than in a code block. So when a message names one new file ("Write snake.py, a snake game"), the reply begins as that file's code block, streams like any answer, and the finished block is saved with `write_file`. Edits, folders, and requests that name no file still get a forced call.
- **The first chat starts at once.** The tools' instructions are about 2,300 tokens; `serve` computes them right after loading, so the first message in the browser only computes what is new (a 1.5 s answer instead of 10 s).
- **It knows where it is.** With the file, write or code tools on, the model is told it runs on your computer, the full path of its current folder (the first `--tools-dir`, where relative paths and `run_code` start), and the names at the top of that folder, so "what folder are you in?" gets a real answer.
- **It asks before going outside.** A call for a file or folder outside `--tools-dir` is refused, and the model is told why. In the browser chat a box then asks you: *Don't allow*, *Allow reading*, or *Allow reading and writing* that folder. If you allow it, the answer is made again with access, and in that chat relative paths start in that folder ("create a readme in there" writes there), while other chats keep Strata's own folder. In the terminal chat you answer y or N on the spot. An allowed folder lasts until Strata stops. Only Strata's own chat page can allow a folder (`POST /api/strata/allow`), only a folder a call was just refused for, and never a whole drive. Other programs see the request as `"ask": {"folder", "write"}` on the tool step.
- **Web services.** `web_search`, `wikipedia` and `weather` send the search words, topic or place to DuckDuckGo or Bing, Wikipedia and Open-Meteo. None of them needs an account or a key. Nothing else from the conversation is sent.
- **Web.** `fetch_url` refuses `localhost`, `127.x`, `10.x`, `192.168.x`, `172.16–31.x` and `169.254.x` addresses, so a model can't reach your router or local services. The check is on the address as written; redirects are followed.
- **Code.** `run_code` can do anything you can, so it is off unless you turn it on. In the terminal chat it shows the code and asks before running it. In `serve`, turning it on is the permission. It runs in the shared folder and is killed after 30 seconds, along with anything it started.
- **Mixing tools.** A model that can both fetch pages and read your files could be talked into sending a file's contents to a web address by a page it reads. That is why `web` is off by default. Turn on both only for folders and sites you trust.

## Using it from other languages: the HTTP API

`strata serve` runs an HTTP server on `127.0.0.1:11435` that speaks both Ollama's API and OpenAI's. Code, libraries and apps written for either one can use Strata by changing the address. Since the API is plain HTTP and JSON, any language works: Python, JavaScript, C#, Go, Rust, curl, and so on.

```
strata serve                       # loads a model on the first request that names one
strata serve qwen2.5-coder:7b      # loads it now
strata serve -p 8080 -c 8192       # another port, a longer context
```

| endpoint | protocol |
|---|---|
| `POST /api/generate`, `POST /api/chat` | Ollama; streamed as NDJSON by default, `"stream": false` for one reply |
| `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version` | Ollama |
| `POST /v1/chat/completions`, `POST /v1/completions` | OpenAI; `"stream": true` streams server-sent events |
| `GET /v1/models` | OpenAI |

curl:

```
curl http://127.0.0.1:11435/api/chat -d '{"model":"qwen2.5-coder:7b","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

Python, with the `openai` package (the API key is required by the package but ignored by Strata):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="strata")
r = client.chat.completions.create(model="qwen2.5-coder:7b",
                                   messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)
```

Python, with no packages:

```python
import json, urllib.request
req = urllib.request.Request("http://127.0.0.1:11435/api/chat", data=json.dumps({
    "model": "qwen2.5-coder:7b", "stream": False,
    "messages": [{"role": "user", "content": "Hello"}]}).encode())
print(json.load(urllib.request.urlopen(req))["message"]["content"])
```

JavaScript (Node 18+ or a browser), streaming:

```js
const res = await fetch("http://127.0.0.1:11435/api/chat", {
  method: "POST",
  body: JSON.stringify({ model: "qwen2.5-coder:7b", messages: [{ role: "user", content: "Hello" }] }),
});
const reader = res.body.getReader(), dec = new TextDecoder();
let buf = "";
for (;;) {
  const { done, value } = await reader.read();
  if (done) break;
  buf += dec.decode(value, { stream: true });
  let i;
  while ((i = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, i); buf = buf.slice(i + 1);
    if (line) process.stdout.write(JSON.parse(line).message?.content ?? "");
  }
}
```

Requests accept the usual options: `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed`, `num_predict` / `max_tokens`, `stop`, and `system`. Between requests, the server keeps the conversation's KV cache. When the next request starts with the same tokens, as a chat's next turn does, only the new part is computed. Asking for another model unloads the current one first.

### JSON replies

Ask for `"format": "json"` (Ollama) or `"response_format": {"type": "json_object"}` (OpenAI) and the reply is always one valid JSON object. While it is written, every token that would break the JSON is ruled out before sampling, so the model can't add prose, a code fence, or a missing brace. Blank lines and runaway indentation are ruled out too. The check costs a few percent of generation speed (47 vs 48–50 tokens/s for the 7B).

A JSON schema can be given instead: Ollama's `"format": {...schema...}` or OpenAI's `{"type": "json_schema", "json_schema": {"schema": {...}}}`. The reply then matches the schema, because the same token check follows it:

| Enforced | Not enforced |
|---|---|
| `type`, including lists like `["string", "null"]` | string `pattern`, `format`, `minLength` / `maxLength` |
| `properties`: only these keys, each at most once, in any order | `minimum` / `maximum` |
| `required` keys are all present before the object closes | unions of two objects |
| `enum`, `const` | |
| `items`, `minItems` / `maxItems` | |
| `anyOf` / `oneOf` of one type and `null` (how optional fields are written) | |
| local `$ref` (`$defs`, `definitions`), recursive schemas included | |

Extra keys are refused unless `additionalProperties` allows them. Pydantic's `Model.model_json_schema()` output works as is.

The model is also shown the schema in the system prompt, since it writes better values when it knows what the keys mean. Even if the model is told to write something else, the reply still matches the schema.

```python
r = client.chat.completions.create(model="qwen2.5-coder:7b", response_format={"type": "json_object"},
        messages=[{"role": "user", "content": "Three fruits and their colors, as JSON."}])
data = json.loads(r.choices[0].message.content)
```

### Tools (function calling)

Pass `tools` to `/api/chat` or `/v1/chat/completions` in either API's format. Calls come back the way each API returns them: `message.tool_calls` with `arguments` as an object (Ollama), or `choices[0].message.tool_calls` with ids, arguments as a JSON string, and `finish_reason: "tool_calls"` (OpenAI). Streamed replies carry the calls in a chunk of their own, and the call text is never streamed as content. Send the results back as `role: "tool"` messages.

```python
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
msgs = [{"role": "user", "content": "What's the weather in Paris?"}]
r = client.chat.completions.create(model="qwen2.5-coder:7b", messages=msgs, tools=tools)
call = r.choices[0].message.tool_calls[0]                  # get_weather, {"city": "Paris"}
msgs += [r.choices[0].message, {"role": "tool", "tool_call_id": call.id, "content": '{"temp_c": 18}'}]
print(client.chat.completions.create(model="qwen2.5-coder:7b", messages=msgs, tools=tools).choices[0].message.content)
```

- **Prompt format.** Tools are described in the system prompt in Qwen 2.5's wording, with `<tool_call>` tags. Hermes-style models are trained on the same format, and others follow it when told to. `"tool_choice": "none"` leaves the tools out.
- **Checking the call.** A call written in `<tool_call>` tags is checked as it is generated, like format json: it must be `{"name": <one of the tools>, "arguments": {...}}`. With a single tool, the arguments must also follow its `parameters` schema.
- **Other shapes.** Some models write a bare JSON object instead, or wrap it in a code fence or a tag of their own, as Qwen 2.5 Coder does. Strata reads any JSON object that names one of the given tools as a call.
- **Strata's own tools.** Add `"strata_tools": true` to use the [built-in tools](#built-in-tools) the server has on, or a list of names such as `["calculate", "get_time"]`. Strata runs those calls itself, and the reply arrives as if the model had known the answer. The steps are listed in a `strata_tools` field (`[{"name", "arguments", "result"}]`), and when streaming, each one arrives as it happens, in `message.strata_tool` (Ollama) or `delta.strata_tool` (OpenAI). Your own `tools` work alongside them, and calls to those still come back to you.

Notes:

- The server listens on 127.0.0.1 only, so other machines can't reach it.
- Browser pages from other sites are refused unless allowed with `--origins https://example.com,...`. Local pages and non-browser clients are always allowed.
- It runs one model and one request at a time; other requests wait their turn.
- Not supported yet: embeddings and images. Pulling and deleting models stays with Ollama. The context length comes from `-c`, not from a request's `num_ctx`.

## Performance

Measured on a GTX 1660 SUPER (6 GB) with an i7-7700 and 32 GB of RAM, using qwen2.5-coder:7b Q4_K_M, a 4096-token context, and greedy sampling. The comparison is Ollama 0.35 with flash attention and a q8_0 KV cache, which places 84% of the model on the GPU.

| | Ollama | Strata |
|---|---|---|
| 11-token prompt: generation | 24.2 tok/s | **48.6 tok/s** |
| ~500-token prompt: prompt processing | 137.7 tok/s | **414 tok/s** |
| ~500-token prompt: generation | 25.7 tok/s | **45.4 tok/s** |
| 2.9k-token prompt: prompt processing | 137.5 tok/s | **234 tok/s** |
| 2.9k-token prompt: generation | 21.4 tok/s | **32–35 tok/s** |
| CPU only (`num_gpu 0` / `--cpu`): ~500-token prompt, generation | 18.1 / 4.52 tok/s | **21.3** / 4.52 tok/s |

Ollama's ~500-token figures are for a 489-token prompt; Strata's are from `strata bench` at 512 tokens.

On the CPU alone (4 threads, which is fastest on this 4-core i7), Strata processes prompts about 18% faster than Ollama, and the two generate at the same speed. Both read weights at about 21 GB/s, close to the RAM's limit. The CPU figures are for a 487-token prompt, measured alternately with Ollama.

### A model bigger than VRAM

qwen2.5-coder 14B Q4_K_M (an 8.4 GB file) on the same 6 GB card, 4096-token context, 487-token prompt, measured alternately with Ollama. Both keep about 29 of 48 layers in VRAM.

| | Ollama | Strata |
|---|---|---|
| prompt processing | 46–58 tok/s | **117–122 tok/s** |
| generation | **4.6 tok/s** | 4.1 tok/s |

Without streaming, Strata's prompt speed here is 24 tok/s. Generation is about 10% behind Ollama's for this split: most of each token is the CPU's 19 layers and output head, read at about 19 GB/s, and the second streaming buffer costs Strata one GPU layer. In a split model both programs run the GPU at low clocks (the driver sees it idle for most of each token), so this machine's other GPU users make these numbers vary by 10–20% from run to run.

On correctness, Strata's greedy output matches Ollama's token for token on short prompts. On long prompts the two diverge only at near-ties between top candidates, around 0.01–0.1 apart in logits. Both paths quantize activations to 8 bits for the matrix products (per 256 values on the CPU, per 32 on the GPU), so they can differ slightly from each other too.

## Building

You need [NexaC](https://github.com/Bobism-2009/Nexa-Lang) 0.1.18 or later, with clang.

```
NexaC build .            # builds strata.exe from nexapkg.json
```

The SPIR-V shaders come pre-built in `src/native/vk_shaders.inc`. To change a shader, install the Vulkan SDK (for `glslc`) and run `python tools/build_shaders.py`.

Tests:

```
cd tests/native
clang -O2 -w test_kernels.c -o test_kernels && ./test_kernels    # CPU kernels vs scalar reference
clang -O2 -w test_gpu.c -o test_gpu && ./test_gpu                # every GPU op vs the CPU
clang -O2 -w test_json.c -o test_json && ./test_json             # the JSON checker behind format json and tool calls
cd .. && NexaC tools_test.nxa -o tools_test && ./tools_test && cd native   # the built-in tools, without a model
clang -O2 -w bench_gpu.c -o bench_gpu && ./bench_gpu [attn|mm]   # mat-vec bandwidth / attention / int8 vs float matmul
clang -O2 -w bench_kernels.c -o bench_kernels && ./bench_kernels [threads] [x]   # CPU matmuls; x: Q4_K vs repacked
cd .. && NexaC gen_test.nxa -o gen_test                         # end-to-end, greedy
gen_test <model.gguf> <prompt|@file> <n> [batch] [top]           # STRATA_NGL, STRATA_GPU_KV env
```

## Layout

| file | contents |
|---|---|
| `src/strata.nxa` | the CLI: run, chat and sessions, bench, info, list, serve |
| `src/tools.nxa` | the built-in tools: calculator, clock, files, web, code |
| `src/api.nxa` | HTTP helpers for `serve`: replies, chunked streaming, origin checks |
| `web/index.html` | the browser chat that `serve` returns at `/` (embedded via `tools/build_web.py` into `src/native/web_ui.inc`) |
| `src/model.nxa` | the transformer forward pass, CPU and GPU, GPU planning and offload |
| `src/kvcache.nxa` | the tiered, paged KV cache: compaction, context shift, session save/load |
| `src/tokenizer.nxa` | byte-level BPE (GPT-2, Llama 3 and Qwen 2 pre-tokenizers), streaming detokenizer |
| `src/gguf.nxa` | GGUF reader (memory-mapped) |
| `src/sampler.nxa` | temperature, top-k, top-p, min-p, repetition penalty |
| `src/chat.nxa` | chat formats |
| `src/registry.nxa` | Ollama model names to GGUF files |
| `src/native/strata_native.c` | CPU kernels (AVX2), thread pool, memory mapping, KV pages |
| `src/native/strata_vk.c` | the Vulkan runtime: device, buffers, weight repacking, recording, dispatch |
| `shaders/` | compute shaders: mat-vec, int8 and float tiled matmul, activation quantization, RMSNorm, RoPE, KV store (f16/q8_0), flash-decoding and prompt attention |

## How the GPU path works

- At load, weights are uploaded once and repacked to 4-byte-aligned blocks. The CPU computes the embedding row and a RoPE table in double precision.
- Each batch of tokens is recorded as a few command buffers of about 40 ms each. That size comes from measured timing: it keeps the desktop responsive, and longer single submissions were seen to hang the GPU under Windows.
- Generation uses mat-vec kernels in which each warp computes 2–4 rows at once, so the activations are loaded once for all of them. For Q4_K and Q6_K, the activations are first quantized to int8 per 32 values (shared by the matrices that read the same input), and the weights stay integers: 4 values per dot-product instruction instead of 4 conversions to float. That made generation on the 7B model 37% faster (35.5 to 48.6 tok/s), and it matters most when the GPU runs at low clocks.
- Batches of 2–16 tokens (short prompts, a short reply in a chat, checking drafted tokens) use the same int8 mat-vec kernels with 4 or 8 tokens per warp: each weight is decoded once and multiplied by every token. Eight tokens now take 50 ms instead of 310–380 ms on the 7B model, and four take 27 ms, little more than one (21 ms).
- **Drafted tokens (prompt lookup):** while a reply is written, Strata guesses the next 3 tokens from the conversation: the last time the newest 3 (or 2) tokens appeared, what followed them. The model checks all of them in one pass (4 tokens cost about what 1 does) and keeps each guess it would have drawn anyway, so the reply is exactly the one plain decoding gives, at any temperature. Replies that copy text from the chat (editing code, rewriting a file, quoting a page) come out much faster: rewriting a 2.5 KB Python file with one change ran at 80 instead of 43 tok/s, new code at 56 instead of 49, and prose is unchanged. `STRATA_SPEC=0` turns it off.
- Prompts use a tiled matmul with 128×128 tiles. Where the GPU has hardware 8-bit dot products (`VK_KHR_shader_integer_dot_product`, e.g. NVIDIA since Pascal, recent AMD and Intel), activations are first quantized to int8 per 32 values. Weights are unpacked to int8 in shared memory, and each thread multiplies 8 rows × 8 tokens with 4-way dot products. On a GTX 1660 SUPER that is 1.7–2.6× faster than the float kernel, which remains the fallback.
- Attention for generation follows the flash-decoding pattern. A workgroup handles one KV head and every query head that shares it (GQA), so each K/V row is read once. When the context is long and there are few queries, it is split across workgroups and the partial results are merged.
- Attention for prompt batches uses a tiled kernel: 64 query rows and 32 positions per step, scores and outputs computed like small matrix products from shared memory, and an online softmax.
- When only recent context fits in VRAM, each layer keeps its newest pages in a ring of VRAM slots, and pages that leave the window are copied (GPU to RAM, by DMA) into a pinned system-memory pool. Before a layer's attention, its older pages are copied back into one bounce area shared by all layers, so the attention kernels still read everything from VRAM through the page table. The cost is PCIe bandwidth: with 2,000 tokens of a 7B model's context in RAM, generation went from 27.9 to 23.6 tok/s on the test machine, and prompt speed did not change. Output is the same token for token, including across context shifts and rewinds.
- When layers don't fit, prompt batches still run them on the GPU. Each one's matrices are stored once in pinned RAM in the GPU layout, about 3 GB for the 14B model above. Matrices are copied (about 10.8 GB/s over PCIe 3.0 x16) into two VRAM buffers in turn, each sized for the largest matrix. The copies run on a transfer queue (the copy engines): each one waits only for the matmul that last read its buffer, and each matmul waits for its own copy, with a semaphore per dependency. So the next matrix arrives while the current one computes, and prompts on the 14B model above went from 77 to 118 tok/s. Without a transfer queue, one buffer is used and each layer is its own submit. Their context lives in a pinned pool too: before a layer's attention, its pages are copied into a VRAM area shared by those layers, and the pages the batch wrote are copied back. The CPU fills in the K/V of tokens it generated before the next prompt batch. Streamed layers aren't repacked for the CPU: where the layout allows (Q4_K, Q5_K, F16, F32), generation reads the pinned copy, which costs about 3% against the repacked layout and saves holding the weights twice. The output matches a run with every layer in VRAM token for token.
- The CPU cache remains the source of truth. Each batch's new K/V rows are read back (about 114 KB per token for this model) and written into the CPU tiers. That is what makes sessions, compaction and context shift work no matter where the model runs.

## Limitations

- Linux and macOS have code paths, but only Windows has been tested.
- There is no CUDA or Metal backend; Vulkan covers NVIDIA and AMD.
- There are no multimodal models yet.
- With partial offload the output head stays on the CPU. On cards where it doesn't fit, that costs about 20 ms per token.
- Only Q4_K is repacked for the CPU, and only for layers that are not streamed. Q6_K and the other types use the original layout.
- Environment switches for comparison and debugging: `STRATA_INT8=0` (float prompt matmuls), `STRATA_ATTN_PF=0` (the old attention kernel for prompts), `STRATA_NO_REPACK=1` (no CPU repacking), `STRATA_STREAM_MIN=N` (the smallest batch that streams; 4), `STRATA_STREAM_OVERLAP=0` or `STRATA_XFER=0` (no transfer queue), `STRATA_MVQ=0` (float mat-vec), `STRATA_BUDGET_CHECK=0` (keep everything planned even past the driver's budget), and `STRATA_VK_DEBUG=2` (GPU time per kernel).

## License

Strata is released under the [Cantilever License 1.0](LICENSE), copyright Cantileverworks.

- You may use it for anything, including commercial products and services.
- If you distribute a modified Strata, or run a modified Strata as a network service, you must publish your changes to Strata's own files under the same license.
- Your own code that uses Strata, and the models and outputs you run through it, are not covered and can stay under your own terms.

The Vulkan headers in `src/native/third_party/` keep their own licenses.
