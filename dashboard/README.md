# CSCG results dashboard

Read-only page over `results/*/` (CUDA pilot, expanded sweep), served on `127.0.0.1:8787` of the workstation's WSL. Standard-library Python, no build step.

    dashboard/install.sh                                      # install or update, as a low-priority systemd user service
    ssh -N -L 8787:127.0.0.1:8787 luis                        # on the MacBook, then open http://localhost:8787
    journalctl --user -u cscg-dashboard                       # logs
    python3 -m unittest discover -s dashboard/tests           # tests

- **Existing dashboard**: files in `~/mercury/existing-dashboard/` (with `index.html` at the top) are served unmodified in their own tab. No restart needed.
- **Updates**: result files are rescanned every 10 s, or less often when a scan takes over 1 s; the page polls every 5 s. New environments, seeds, results folders and sweep tags are picked up automatically.
- **Sources**: `eval_strict/` (unsmoothed, the default) and `eval/` (legacy smoothed) are never combined. `eval_unsmoothed/` (superseded protocol v2) is not shown.
- **Invalid checkpoints** are counted and marked, never averaged. Means cover valid runs only, so at 1,000 transitions they cover fewer rooms.
- **Completion estimate**: remaining work over the pace of finished batches, with the scheduler's cost proxy `n (M + 8)^2`.
- **Cache**: `~/.cache/cscg-dashboard/results.sqlite`; safe to delete. Nothing is ever written under `results/`.
