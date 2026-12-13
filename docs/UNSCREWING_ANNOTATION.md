# Mark unscrewing demonstrations

Run this from `door-opening-backup`:

```bash
.venv-physics/bin/python -m door_opening_backup.annotate_unscrewing serve \
  ../team-blue/data/11Dec/screw_opening_1797003257572153249
```

Open <http://127.0.0.1:8773>. If the server is already running, refresh the
browser page to load the simpler panel. Restart the server with the same command
for the updated “Remove turn” action. Your saved annotations are reused.

## Only three things to mark

1. **Nut clearly visible in this frame** — tick this on useful clear views.
   No box or keypoint is needed. Untick it to remove that selection.
2. **Anticlockwise starts here** — click on the first frame where the socket is
   attached and turning the nut anticlockwise.
3. **Anticlockwise stops here** — click on the last attached turning frame,
   before the socket detaches or the wrist starts resetting.

After Start, the Start button turns grey and the panel shows the saved start
frame and “Stop is still pending”. Navigate forward and mark Stop. The frames
between the two endpoints are automatically labelled as attached turning.
Then move beyond that stop and mark the next start. Turn numbers are automatic,
independently within each episode. Pending starts survive navigation and reloads.
A stop before its start is disabled.

Anticlockwise is viewed from the tool/socket toward the nut. Rotating the image
for viewing does not change this convention. Detached wrist resets do not need
labels in this simplified workflow; leave them outside the marked intervals.

Use the timeline, arrow keys, Previous/Next, ±10 or a frame number to navigate.
RGB/depth, image rotation and zoom are tucked under **View options**.

## Correct a mistake

Open **Marked frames / fix a mistake**. Use **Remove turn** to cancel a wrong
start or remove a wrong start/stop pair, then mark the correct boundaries again.
Clear nut selections, notes and unrelated older labels are retained.
Click a clear-nut frame in that list to return to it and untick its checkbox.

Older annotations still load. Extra phase/reset labels remain stored even though
this simpler panel no longer asks you to enter them. Conflicting old phase/event
labels are not silently overwritten as new turning intervals.

## Save and export

Changes save immediately to:

```text
output/unscrewing-review/screw_opening_1797003257572153249/annotations.json
```

Wait for **Saved** before closing. Run the same command to resume. The original
recording remains unchanged.

Click **Export dataset** when ready. Each export creates a timestamped folder
containing reviewed RGB/depth NPZ frames, labels, `cycles.json`, selected clear
nut frames, and recorded robot trajectory/motion readbacks. Incomplete boundaries
are reported in `cycles.json`; finish pending stops for a complete evaluation set.

The clear-nut checkbox selects examples for later detection work. This tool
does not itself train a detector or prove the nut moved from robot rotation alone.
Recorded contact timing has the recording's frame resolution.
