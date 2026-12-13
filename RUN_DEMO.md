# Run the live demo

For the presentation, the demo ran on a rented Vast GPU instance. The web server, Llama 3.2 3B Instruct, MiniLM embeddings, archive and retrieval all run on the GPU machine. The server listens only on that machine's loopback address, so the presenter's laptop reaches it through SSH port forwarding and opens it in a local browser (step 3). The same steps work on a local NVIDIA machine, where you open the address directly. The published evaluation ran on MIT SuperCloud V100s; its timings and saved answers are cluster results.

## 1. Set up on the GPU machine while online

Get the project onto the GPU machine (clone the repository or extract the ZIP), open a terminal in the directory containing `local_demo.py`, and use Python 3.11 or 3.12. The CUDA path runs the original 3B weights in float16. Choose an NVIDIA GPU with more memory than the saved bounded pilot's peak of about 6.6 GB; a 6 GB card such as the RTX 4050 is too small. Leave disk space for about 6.5 GB of model files plus PyTorch, dependencies and download overhead.

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install CUDA-enabled PyTorch for the machine's NVIDIA driver. For a driver compatible with the CUDA 12.8 build, use the following command. Other supported builds are listed in the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[demo]"
python -c "import torch; print(torch.cuda.get_device_name(0))"
python local_demo.py --prepare
```

The GPU check should print the actual GPU name. Preparation downloads the pinned generator, tokenizer and encoder into the Hugging Face cache. Complete setup under the same user account that will launch the demo. The included 579-message storage-unit conversation needs no separate dataset download.

## 2. Rehearse from local files and save the actual result

Except with `--prepare`, the launcher turns on Hugging Face offline mode, so it loads models only from files already on disk. A remote instance stays online; on a local machine you can also disconnect from the network to confirm nothing is downloaded. Open a fresh terminal in the project directory, activate the same environment, and run

```bash
python local_demo.py --check
```

The check loads the real models from disk, builds a fresh archive, verifies the gold correction has fully left the cache, and generates the same question with retrieval off and on. It writes **demo-rehearsal.json** with the GPU name, precision, answers, source text, cache occupancy, displaced tokens and timings. Exit code zero means the structural checks passed. Read the generated answer to judge correctness. The expected new storage unit is **334**. Record what each run actually says, including a miss or an unexpected correct guess.

If startup reports missing files, rerun `--prepare` while online, then rerun the check. If CUDA is unavailable, verify the GPU name from step 1. If memory runs out, close other GPU processes or use a GPU with more memory. Model loading and processing the scripted history happen before the audience asks its question.

## 3. Launch and present

On the GPU machine:

```bash
python local_demo.py
```

Leave the server running. On a remote instance, start it inside `tmux` or `screen` so it survives an SSH disconnect.

**Remote GPU (Vast).** On the laptop, open an SSH connection that forwards port 7860, using the SSH host and port Vast lists for the instance:

```bash
ssh -p <ssh-port> root@<ssh-host> -L 7860:127.0.0.1:7860
```

Keep that SSH session open and open **http://127.0.0.1:7860** in the laptop's browser. The server stays bound to the instance's loopback address, so it is reachable only through the tunnel. Do not change it to listen on a public address.

**Local GPU.** Open **http://127.0.0.1:7860** on the same machine.

To use another port, launch with `--port 7861` and forward and open that port instead.

1. Click **Load storage-unit conversation** before the audience gathers. The status confirms the correction was fully evicted and the cache holds 2,048 tokens.
2. Click **Send** on the prefilled question. The app streams the generated answer. Click a numbered source in **Answer evidence** to read the archived message supplied for this answer.
3. Click **Compare last question**. Both answers start from the same pre-question cache. The comparison shows the exact question above both answers. In **Retrieval on**, click **#306** if it appears to read the correction, then compare the two first-token timings. Displaced history includes question overhead. Subtract the off value from the on value to isolate the extra displacement on this question.
4. Click **Back to conversation** to continue the live chat and take a fresh question from the audience. Click **Reset session** to clear the archive, cache, visible chat and replay. Reload the scripted conversation to start again.

**Keep with the results:** the JSON rehearsal report, a screenshot of the browser comparison and the machine's RAM. Label these with the GPU instance that produced them. Keep the 16-bit V100 dataset results under their own hardware label. A useful presenter line is “Both answers began with the same 2,048-token cache. Here is the archived message the model received during this answer.”

## Project and test details

The scripted history is the generated test conversation `ctl-013` from the controlled dataset whose SHA-256 starts with `86910b72`. The question is `ctl-013-q0`. Only dialogue messages are fed as history. The gold answer and source ID are used by the rehearsal for verification. The demo uses the production hybrid retriever, the frozen 0.5 gate, a 256-token evidence budget and greedy decoding up to 128 answer tokens. The model weights are shared across browser tabs. Each tab gets its own session. The UI supports comparing the most recent question.

For development on a CPU, `python local_demo.py --tiny` exercises the browser using the repository's tiny random model. `python local_demo.py --tiny --check` writes **demo-tiny-check.json**. Its answers and timings are for testing the wiring. Use the default launcher and the real GPU report for the presentation.

For the full test suite, install `python -m pip install -r requirements.txt` inside the environment and run `python -m pytest tests -q`. The archived [evaluation results](docs/RESULTS.md) and [benchmark reproduction instructions](docs/EVALUATION.md) are included. Running the live demo requires only its setup and rehearsal above.
