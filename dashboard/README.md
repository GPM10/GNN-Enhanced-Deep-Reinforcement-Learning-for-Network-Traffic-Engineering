# Cloud-Edge Orchestration Lab

This static dashboard replays real allocation decisions from the V2 cloud-edge
environment and compares Random, Greedy, and Centralized PPO policies.

Regenerate its data after training a policy:

```powershell
.venv\Scripts\python.exe -m cloud_edge_marl.export_dashboard --requests 100 --seed 0
```

Run it locally from the repository root:

```powershell
.venv\Scripts\python.exe -m http.server 8765 --directory dashboard\dist
```

Then open `http://127.0.0.1:8765/`.
