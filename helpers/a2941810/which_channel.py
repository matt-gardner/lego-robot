"""Which numbers of a recording are the trainer's answers? No pictures: the rows of the data set itself. CPU."""
import json, os, sys
import numpy as np
import lie_probe as l
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
C = os.environ['CODES'] + '/code-closing/src/so101'
