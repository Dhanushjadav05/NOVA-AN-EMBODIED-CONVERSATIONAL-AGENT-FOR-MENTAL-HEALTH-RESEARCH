import mmap
import re

with open(r'c:\Users\dhanu\AVATAR\dashboard\public\unity\Build\unity.data', 'r+b') as f:
    mm = mmap.mmap(f.fileno(), 0)
    for s in [b'mouthSmileLeft', b'mouthSmileRight', b'mouthFrownLeft', b'mouthFrownRight']:
        matches = [m.start() for m in re.finditer(re.escape(s), mm)]
        print(s.decode(), 'matches at:', matches)
        for m in matches:
            print('  Context:', mm[m-10:m+len(s)+10])
    mm.close()
