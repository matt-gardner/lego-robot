# Helper 05e6eddd: what runs beside the training loop

Scripted answers to failed plays, tasks for the loop, made lessons, and the checks on all of them. The planner itself is in `src/so101` and `scripts`; this folder holds what calls it. The scripts expect to lie in `/tmp/audit` and read and write `/mnt/data/lego-planner-takeover` (`other-commands`, `loop`, `work`, `results`).

`set_up_tools.sh` sets up everything in a new container: the Python environment, the tools in `/tmp/audit` (those here always win over older ones there) and the checkouts of `checkouts.list` under `/workspace`. `pushed.py` tells whether everything that runs is as pushed (run it before anything that goes on for hours); `pushed.py --copy helpers/05e6eddd` brings changes here. `needed.py` finds what the tools in use need. Studies made once are not here.

| What | Start |
| --- | --- |
| Ends everything of a job at a time | `until.sh HH:MM:SS COMMAND...` |
| Loop worker: failed plays after the lift become corrections | `loop_worker.py --processes 4` (finding and checking: `loop_one.py`; format: `loop/FORMAT.txt`) |
| Ordinary tasks | `run.sh place_tasks.py NUMBER [COUNT] [LEAST_PIECES]` |
| Tasks with a far piece or goal | `far_list.sh`, `near_list.sh`, then `look_all.sh`, `drag_work.py --do`, `far_tasks.py` |
| Lessons at the goal, aside of it | `aim.sh OUT` |
| Publish a made set | `work_close.py`, `loads.py`, `mass_publish.py --do`, `overlap.py` |
| Checks on what is published | `rider_down.py`, `drag_after.py`, `others_list.py`, `swept.py`, `second.sh` |
| Counts | `rounds.py`, `letting_go.py` + `aim_share.py`, `near_miss.py` + `miss_why.py`, `stock.py` |
| Matt's plays from the page | `matt_wait.sh`, `matt_play.sh`, `matt_rest_train.sh`, `matt_done.py` |

`barred_piles.py` names the piles that are never taught, from nine lists and two JSON files. `never.txt` and `far-test-piles.txt` here are two of the lists; the others are in the data folder. A missing list is an error.
