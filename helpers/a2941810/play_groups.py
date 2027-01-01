"""The groups of the loop's plays (coordinator, Jan 1 08:30Z), one rule for drawing, curve and counts. By the measured distances, not by a list's name:
'piece'  the told piece stands 28 cm or more from the robot (the goal may be far too);
'far'    only the goal is far, 27 cm or more;
else     the command: 'place' is the ordinary range."""


def group_of(row):
    if row.get('group') == 'far piece' or (row.get('piece_mm') or 0) >= 280:
        return 'piece'
    return 'far' if row.get('group') == 'far goal' or (row.get('goal_mm') or 0) >= 270 else row['command']
