# Firearms History RAG

A Streamlit app for asking historical questions and opening the cited PDF pages.

## 1. Start the server

From the project root on DGX, with the server environment, models and search index already prepared:

```bash
source .venv/bin/activate
cd server
sbatch answer.slurm
sbatch judge.slurm
sbatch retrieval.slurm
squeue -u "$USER"
```

Wait for all three jobs to start on the same compute node.

## 2. Open the SSH tunnel

Run this on your computer if the DGX SSH host is the node running the jobs:

```bash
ssh -N -L 8000:127.0.0.1:8000 YOUR_USER@dgx.uvt.tuke.sk
```

Keep the tunnel open. If you connect through a separate login node, tunnel to the compute node that runs `retrieval`.

## 3. Start the client

In another terminal, open the local project folder. Use Python 3.11 or newer with your local virtual environment active:

```bash
python -m pip install -r client/requirements.txt
python -m streamlit run client/app.py
```

Open the URL printed by Streamlit. Set **Server API URL** to `http://127.0.0.1:8000` and click **Check connection**.
