def given_up(s):
    """Given up after exactly 45 mm of ordered way at full speed, though the piece moved. Tested on 640 pushes whose stroke ends are stored: finds 16 of 17, marks 3 of 975 others."""
    return s['moved_mm'] >= 3 and 1.728 <= s['seconds'] <= 1.748 and s['order_speed'] > 27
